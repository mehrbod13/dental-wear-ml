# src/detect_attachments.py

"""
Automatic attachment detection on one scan (T1, T2 or T1_aligned).

1. Seeds: a quadric is fitted to an annulus around every buccal working point; points
   clearly above that fit become seeds, grouped with DBSCAN.
2. Region growing: per seed cluster, the base surface is fitted to a thin ring just
   outside the region and the region grows to the vertices above it. The cleaned region
   gives every gated statistic.
3. Saved mask: the attachment down to its rim (the junction with the tooth), with a base
   surface re-fitted on the band of tooth surface right outside that rim.

T1_aligned is T1 moved into the T2 frame by align.py; its label and height files index
T1_aligned.stl. Volumes are computed by measure_volume.py.

Input : data/<sample>/<scan>.stl   (T1_aligned: data/processed/<sample>/T1_aligned.stl)
Output: data/processed/<sample>/
          <scan>_segmented.ply           attachments in red
          <scan>_attachment_labels.npy   int32 per vertex, -1 = background
          <scan>_attachment_height.npy   float32 height in mm, NaN elsewhere
          <scan>_attachments.csv         one row per attachment

Usage:
    python src/detect_attachments.py --sample 1
    python src/detect_attachments.py --sample 2 --scan T2 --show none
    python src/detect_attachments.py --sample 1 --show-ids
"""

import argparse
import csv

import numpy as np
import open3d as o3d
from scipy.ndimage import binary_fill_holes, gaussian_filter, median_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

from config import DATA_DIR, PROCESSED_DIR

# ---- Lengths in mm --------------------------------------------------------------------
VOXEL = 0.3               # working point spacing; one value for fine and coarse scans

# Stage 1: annulus fit around every candidate point
ANN_IN = 2.0              # inside this the attachment wall would bias the fit
ANN_OUT = 3.5             # outside this too much tooth curvature enters
ANN_NORMAL_DOT = 0.65     # ring points must have a similar normal
ANN_MIN_POINTS = 60
ANN_MIN_SECTORS = 5       # of 8, so the fit never extrapolates across a missing side
ANN_MAX_RMS = 0.15        # larger residual = the ring crosses an edge
SEED_HEIGHT = 0.5         # height above the fitted surface from which a point is a seed
BORDER_MARGIN = 1.0       # skip points this close to the open mesh border
BUCCAL_DOT = 0.35         # only outward (buccal) normals are evaluated
DBSCAN_EPS = 0.7
DBSCAN_MIN_SAMPLES = 5
SEED_MIN_AREA = 0.5       # smaller seed clusters are noise
MIN_SEED_AREA = 2.3       # clusters this big are trusted, smaller ones only fill slots
EXPECTED_COUNT = 14
MIN_SEPARATION = 5.5      # closer centres are duplicates

# Stage 2: ring fit and region growing on the native vertices
PATCH_RADIUS = 6.0
SEED_RADIUS = 0.25        # initial region = vertices this close to a seed point
RING_IN = 0.4             # base-surface ring, distance from the region
RING_OUT = 1.6
RING_NORMAL_DOT = 0.8     # keeps the steep wall out of the ring
EDGE_HEIGHT = 0.25        # a vertex joins the region when it is this far above the base
EDGE_REL = 0.3            # cleanup: also this fraction of the region's h95
GROW_STEP = 1.0
MAX_EXTENT = 3.0          # the region stays this close to the cluster centre
REFINE_ITERS = 4
MIN_REGION_VERTICES = 20

# Saved mask: attachment down to the rim
FOOT_MIN = 0.05           # lowest height above the base that still counts as attachment
# wall = normal tilted this much against the base normal (deg)
FOOT_TILT = 18.0
FOOT_WIDTH = 0.3          # the mask stays this close to the cleaned region
TILT_SMOOTH = 3           # mesh rings the tilt field is smoothed over
OUTLINE_CELL = 0.05       # tangent-plane raster of the outline
OUTLINE_SIGMA = 0.2       # Gaussian blur of the outline (level set)
POLAR_BINS = 72           # 5 degree bins of the polar outline filter
POLAR_WINDOW = 5          # median window (bins) that removes protrusions
GUARD_H = 0.15            # stage-1 field below this = tooth, when the surface is flat

# Plane-stabilised base of the saved mask
BASE_BAND_IN = 0.10      # band of tooth surface just outside the rim
BASE_BAND_OUT = 0.60
BASE_BAND_SCALES = (1.0, 2.0, 3.0)
BASE_BAND_TILT = 20.0    # keeps wall and composite flash out of the band
BASE_MIN_POINTS = 30
BASE_MIN_SECTORS = 5
BASE_SLOPE_MAX = 0.15    # mm/mm bound on the plane correction
BASE_MAX_RMS = 0.15      # reject plane corrections with a larger band residual
BASE_ITERS = 3
RIM_BELOW = 0.5           # mask vertices further below the base are a foreign surface
MASK_MAJORITY_ROUNDS = 2  # mesh majority filter over the saved mask
MASK_CORE_COVER = 0.95    # fallback to the cleaned region below this core coverage

# Acceptance gates
MIN_AREA = 2.0
MAX_AREA = 25.0
MIN_TOP_H = 0.5
MAX_TOP_H = 2.5           # above this the base surface was mis-fitted
MAX_N_OCC = 0.65          # |n . occlusal|: attachments sit on near-vertical surfaces
# qc_flag = "check" above this (warning, not a rejection)
QC_MAX_RING_RMS = 0.10
QC_MAX_AREA = 16.0

LEADER_LENGTH = 6.0       # --show-ids

SCANS = ("T1", "T2", "T1_aligned")
GRAY = [0.72, 0.72, 0.72]
RED = [1.0, 0.0, 0.0]


# ---- mesh helpers ---------------------------------------------------------------------

def scan_path(sample, scan):
    if scan == "T1_aligned":
        return PROCESSED_DIR / sample / "T1_aligned.stl"
    return DATA_DIR / sample / f"{scan}.stl"


# The single mesh loader of the project: the label and height files index its vertex order.
def load_mesh(path):
    mesh = o3d.io.read_triangle_mesh(str(path))
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.compute_vertex_normals()
    return mesh


def colored(mesh, colors):
    m = o3d.geometry.TriangleMesh(mesh)
    m.vertex_colors = o3d.utility.Vector3dVector(colors)
    return m


def edges_of(faces):
    return np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])


def vertex_areas(points, faces):
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    face_area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return np.bincount(faces.ravel(), weights=np.repeat(face_area / 3, 3),
                       minlength=len(points))


def border_vertices(faces, n):
    e = np.sort(edges_of(faces), axis=1)
    keys = e[:, 0].astype(np.int64) * n + e[:, 1]
    uniq, counts = np.unique(keys, return_counts=True)
    single = uniq[counts == 1]
    mask = np.zeros(n, dtype=bool)
    mask[single // n] = True
    mask[single % n] = True
    return mask


def vertex_components(idx, edges, n):
    local = np.full(n, -1, dtype=np.int64)
    local[idx] = np.arange(len(idx))
    sel = (local[edges[:, 0]] >= 0) & (local[edges[:, 1]] >= 0)
    e = local[edges[sel]]
    m = len(idx)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(m, m))
    return connected_components(g, directed=False)[1]


def largest_component(idx, edges, areas, n):
    lab = vertex_components(idx, edges, n)
    size = np.bincount(lab, weights=areas[idx])
    return lab == int(size.argmax())


def component_containing(idx, seed_idx, edges, n):
    if len(idx) == 0:
        return np.zeros(0, dtype=bool)
    lab = vertex_components(idx, edges, n)
    score = np.bincount(lab, weights=np.isin(idx, seed_idx).astype(float))
    return lab == int(score.argmax())


# ---- arch geometry --------------------------------------------------------------------

def arch_geometry(points):
    centre = points.mean(axis=0)
    cov = (points - centre).T @ (points - centre) / len(points)
    _, vecs = np.linalg.eigh(cov)
    return vecs[:, 0], np.median(points, axis=0)


def radial_directions(points, occlusal, mid):
    v = points - mid
    v = v - np.outer(v @ occlusal, occlusal)
    radius = np.linalg.norm(v, axis=1)
    return v / (radius[:, None] + 1e-9), radius


def flat_dot(normals, radial, occlusal):
    flat = normals - np.outer(normals @ occlusal, occlusal)
    return np.einsum("ij,ij->i", flat, radial)


def tangent_frame(n):
    helper = np.array([1.0, 0, 0]) if abs(
        n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, helper)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def design_matrix(u, v):
    return np.stack([u * u, u * v, v * v, u, v, np.ones_like(u)], axis=1)


# Quadric fit with symmetric outlier trimming; trimming only the high side would bias the
# base downwards.
def fit_quadric_robust(u, v, w, passes=3, k=3.0, floor=0.06):
    A = design_matrix(u, v)
    keep = np.ones(len(u), dtype=bool)
    for _ in range(passes):
        if keep.sum() < 12:
            return None
        coef = np.linalg.lstsq(A[keep], w[keep], rcond=None)[0]
        res = w - A @ coef
        med = np.median(res[keep])
        sigma = 1.4826 * np.median(np.abs(res[keep] - med))
        keep = np.abs(res) < max(k * sigma, floor)
        if keep.sum() < 12 or keep.mean() < 0.5:
            return None
    return coef, float(np.sqrt(np.mean(res[keep] ** 2)))


def arch_order(centres, occlusal, reverse=False):
    n = len(centres)
    if n < 3:
        return np.arange(n)[::-1] if reverse else np.arange(n)
    e1, e2 = tangent_frame(occlusal)
    X = centres - centres.mean(axis=0)
    p = np.stack([X @ e1, X @ e2], axis=1)
    ang = np.arctan2(p[:, 1], p[:, 0])
    order = np.argsort(ang)
    s = ang[order]
    gaps = np.diff(np.r_[s, s[0] + 2 * np.pi])
    order = np.roll(order, -((int(gaps.argmax()) + 1) % n))
    lat2 = np.linalg.eigh(p.T @ p)[1][:, 1]
    lat = lat2[0] * e1 + lat2[1] * e2
    if lat[np.abs(lat).argmax()] < 0:
        lat = -lat
    if centres[order[0]] @ lat > centres[order[-1]] @ lat:
        order = order[::-1]
    return order[::-1] if reverse else order


# ---- stage 1 --------------------------------------------------------------------------

# Height of every working point above a quadric fitted to the annulus around it.
# Returns (h, ok, base normal); ok marks the accepted fits.
def annulus_height(pts, nrm, query_idx):
    tree = cKDTree(pts)
    neigh = tree.query_ball_point(pts[query_idx], r=ANN_OUT)
    h = np.zeros(len(pts))
    ok = np.zeros(len(pts), dtype=bool)
    bn = nrm.copy()
    for i, idx in zip(query_idx, neigh):
        idx = np.asarray(idx, dtype=np.int64)
        if len(idx) < ANN_MIN_POINTS:
            continue
        n = nrm[i]
        rel = pts[idx] - pts[i]
        dist = np.linalg.norm(rel, axis=1)
        sel = (dist >= ANN_IN) & (nrm[idx] @ n >= ANN_NORMAL_DOT)
        if sel.sum() < ANN_MIN_POINTS:
            continue
        e1, e2 = tangent_frame(n)
        rel = rel[sel]
        u, v, w = rel @ e1, rel @ e2, rel @ n
        sectors = ((np.arctan2(v, u) + np.pi) / (np.pi / 4)).astype(int) % 8
        if len(np.unique(sectors)) < ANN_MIN_SECTORS:
            continue
        fit = fit_quadric_robust(u, v, w)
        if fit is None or fit[1] > ANN_MAX_RMS:
            continue
        coef = fit[0]
        h[i] = -coef[5]
        b = n - coef[3] * e1 - coef[4] * e2
        bn[i] = b / np.linalg.norm(b)
        ok[i] = True
    return h, ok, bn


# Stage-1 height on the native vertices (4 nearest working points), NaN where no nearby
# working point has an accepted fit.
def stage1_on_vertices(points, dpts, h, ok):
    d, i = cKDTree(dpts).query(points, k=4)
    wgt = (1.0 / (d + 1e-6)) * ok[i]
    s = wgt.sum(axis=1)
    return np.where(s > 0, (wgt * h[i]).sum(axis=1) / np.maximum(s, 1e-9), np.nan)


# ---- stage 2 --------------------------------------------------------------------------

# Grows the region above a repeatedly re-fitted ring base. Returns the region, the whole
# patch with its heights above the last fit, and the quadric of that fit.
#
# The refit can walk away from the tooth: the grown region pushes the ring outward, the
# new base can sink, and more of the surrounding tooth then looks elevated. When that
# feedback takes a clean initial ring (rms within QC) past the QC limit, the candidate is
# rebuilt from the initial ring with a fixed base. A bad initial ring is left alone: using
# it would only replace one poor base with another and can under-segment the attachment.
def refine_cluster(points, normals, vtree, centre, n_ref, seed_pts):
    patch = np.asarray(vtree.query_ball_point(
        centre, r=PATCH_RADIUS), dtype=np.int64)
    if len(patch) < 100:
        return None
    P, N = points[patch], normals[patch]
    e1, e2 = tangent_frame(n_ref)
    rel = P - centre
    u, v, w = rel @ e1, rel @ e2, rel @ n_ref
    A = design_matrix(u, v)
    near_c = np.linalg.norm(rel, axis=1) <= MAX_EXTENT
    normal_ok = N @ n_ref >= RING_NORMAL_DOT
    region = (cKDTree(seed_pts).query(P)[0] <= SEED_RADIUS) & near_c
    if not region.any():
        return None

    def fit_ring(reg):
        d = cKDTree(P[reg]).query(P)[0]
        ring = (d >= RING_IN) & (d <= RING_OUT) & normal_ok
        if ring.sum() < 50:
            return None
        fit = fit_quadric_robust(u[ring], v[ring], w[ring])
        if fit is None:
            return None
        return d, w - A @ fit[0], fit[1], fit[0]

    res = fit_ring(region)
    if res is None:
        return None
    init = res
    for _ in range(REFINE_ITERS):
        d, h = res[0], res[1]
        new = (d <= GROW_STEP) & near_c & (h >= EDGE_HEIGHT)
        if not new.any():
            break
        done = np.array_equal(new, region)
        region = new
        if done:
            break
        res = fit_ring(region)
        if res is None:
            break
    final = fit_ring(region)
    if final is None:
        return None
    _, h, rms, coef = final

    if init[2] <= QC_MAX_RING_RMS < rms:
        print(f"  [base fallback] ring rms {init[2]:.3f} -> {rms:.3f} "
              f"at {np.round(centre, 1)}; using the initial fit")
        d, h, rms, coef = init
        region = (cKDTree(seed_pts).query(P)[0] <= SEED_RADIUS) & near_c
        for _ in range(2 * REFINE_ITERS):
            d = cKDTree(P[region]).query(P)[0]
            new = (d <= GROW_STEP) & near_c & (h >= EDGE_HEIGHT)
            if not new.any():
                break
            done = np.array_equal(new, region)
            region = new
            if done:
                break

    return dict(idx=patch[region], h=h[region], rms=rms,
                patch=patch, patch_h=h, coef=coef, centre=centre)


# ---- saved mask -----------------------------------------------------------------------

# Sparse edge-length graph over the patch vertices, plus the local index of every vertex.
def patch_graph(points, edges, patch):
    loc = np.full(len(points), -1, dtype=np.int64)
    loc[patch] = np.arange(len(patch))
    both = (loc[edges[:, 0]] >= 0) & (loc[edges[:, 1]] >= 0)
    e = loc[edges[both]]
    w = np.linalg.norm(points[edges[both][:, 0]] -
                       points[edges[both][:, 1]], axis=1)
    m = len(patch)
    return coo_matrix((w, (e[:, 0], e[:, 1])), shape=(m, m)).tocsr(), loc


def smooth_field(adj, f, iters):
    deg = np.asarray(adj.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    for _ in range(iters):
        f = 0.5 * f + 0.5 * (adj @ f) / deg
    return f


# Footprint of a selection in the tangent plane: triangles rasterised, holes filled,
# blurred and cut at 0.5. Returns a boolean over the patch vertices.
def smooth_outline(uv, sel, tri):
    t = tri[sel[tri].all(axis=1)]
    if not len(t) or OUTLINE_SIGMA <= 0:
        return sel.copy()
    A, B, C = uv[t[:, 0]], uv[t[:, 1]], uv[t[:, 2]]
    longest = np.linalg.norm(np.stack([A - B, B - C, C - A]), axis=2).max()
    n = max(int(np.ceil(longest / OUTLINE_CELL)), 1)
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = (i + j) <= n
    b1 = (i[keep] / n)[None, :, None]
    b2 = (j[keep] / n)[None, :, None]
    pts = (b1 * A[:, None, :] + b2 * B[:, None, :]
           + (1 - b1 - b2) * C[:, None, :]).reshape(-1, 2)
    lo = np.floor((pts.min(axis=0) - 3 * OUTLINE_SIGMA) /
                  OUTLINE_CELL).astype(int)
    shape = np.ceil((pts.max(axis=0) + 3 * OUTLINE_SIGMA) /
                    OUTLINE_CELL).astype(int) - lo + 1
    grid = np.zeros(shape, dtype=np.float32)
    g = np.floor(pts / OUTLINE_CELL).astype(int) - lo
    grid[g[:, 0], g[:, 1]] = 1.0
    grid = binary_fill_holes(grid > 0)
    grid = gaussian_filter(grid.astype(np.float32),
                           OUTLINE_SIGMA / OUTLINE_CELL) > 0.5
    idx = np.floor(uv / OUTLINE_CELL).astype(int) - lo
    inside = np.zeros(len(uv), dtype=bool)
    ok = np.all((idx >= 0) & (idx < shape), axis=1)
    inside[ok] = grid[idx[ok, 0], idx[ok, 1]]
    return inside


# Protrusion filter: the attachment footprint is star-shaped about its centroid, so its
# outline radius per angular bin can be median filtered; lobes narrower than the window
# disappear.
def polar_outline(uv, sel):
    if POLAR_WINDOW <= 1 or sel.sum() < 8:
        return sel
    d = uv - uv[sel].mean(axis=0)
    r = np.linalg.norm(d, axis=1)
    b = ((np.arctan2(d[:, 1], d[:, 0]) + np.pi) /
         (2 * np.pi) * POLAR_BINS).astype(int)
    b %= POLAR_BINS
    rho = np.zeros(POLAR_BINS)
    np.maximum.at(rho, b[sel], r[sel])
    empty = rho == 0
    if empty.all():
        return sel
    idx = np.arange(POLAR_BINS)
    rho[empty] = np.interp(idx[empty], idx[~empty],
                           rho[~empty], period=POLAR_BINS)
    rho = median_filter(rho, size=POLAR_WINDOW, mode="wrap")
    return sel & (r <= rho[b] + 0.05)


# Plane a + b u + c v through the band residuals, MAD-trimmed, slope bounded.
def fit_plane_robust(band_u, band_v, band_r, passes=3, k=3.0, floor=0.05):
    if len(band_r) < 12:
        return None
    Au = np.stack([np.ones_like(band_u), band_u, band_v], axis=1)
    keep = np.ones(len(band_r), dtype=bool)
    abc = np.zeros(3)
    for _ in range(passes):
        if keep.sum() < 12:
            return None
        abc = np.linalg.lstsq(Au[keep], band_r[keep], rcond=None)[0]
        res = band_r - Au @ abc
        med = np.median(res[keep])
        sigma = 1.4826 * np.median(np.abs(res[keep] - med))
        keep = np.abs(res - med) < max(k * sigma, floor)
    if keep.sum() < 12:
        return None
    if abs(abc[1]) > BASE_SLOPE_MAX or abs(abc[2]) > BASE_SLOPE_MAX:
        abc[1] = np.clip(abc[1], -BASE_SLOPE_MAX, BASE_SLOPE_MAX)
        abc[2] = np.clip(abc[2], -BASE_SLOPE_MAX, BASE_SLOPE_MAX)
        abc[0] = np.median(band_r[keep] - abc[1] *
                           band_u[keep] - abc[2] * band_v[keep])
    rms = float(np.sqrt(np.mean((band_r - Au @ abc)[keep] ** 2)))
    return abc, rms, int(keep.sum())


# Unweighted adjacency of the patch; the graph itself is weighted by edge length.
def binary_adjacency(adj):
    B = (adj > 0).astype(np.float64)
    deg = np.asarray(B.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    return B, deg


# A vertex stays in the mask when more than half of its mesh neighbours are in it; this
# removes single-vertex spurs and thin needles that the tangent-plane outline cannot see.
def majority_filter(sel, binary, rounds):
    B, deg = binary
    sel = sel.copy()
    for _ in range(rounds):
        sel = (B @ sel.astype(np.float64)) > 0.5 * deg
    return sel


# Attachment down to its rim, on a base anchored on the tooth around that rim.
#
# The ring fit of stage 2 is extrapolated under the attachment, so its heights are only
# good to ~0.1 mm near the junction - too coarse to place the rim, and its curvature
# changes with the voxel grid the scan happens to land on. The footprint is therefore
# taken from orientation (the wall is tilted against the base normal, the tooth is not),
# the outline is regularised in the tangent plane, and the base is re-anchored on the band
# of tooth surface just outside the rim with a slope-bounded plane. The stage-1 field
# guards against a biased ring fit: where it says "tooth" and the surface is flat, the
# vertex is dropped.
#
# Returns (vertex indices, heights above the anchored base, stage-2 quadric, band rms).
def saved_mask(points, normals, faces, edges, core, patch, patch_h, h1, coef, centre,
               n_ref, foot_width=FOOT_WIDTH):
    adj, loc = patch_graph(points, edges, patch)
    e1, e2 = tangent_frame(n_ref)
    rel = points[patch] - centre
    u, v, w = rel @ e1, rel @ e2, rel @ n_ref
    uv = np.stack([u, v], axis=1)
    fu = 2 * coef[0] * u + coef[1] * v + coef[3]
    fv = coef[1] * u + 2 * coef[2] * v + coef[4]
    nb = n_ref - fu[:, None] * e1 - fv[:, None] * e2
    nb /= np.linalg.norm(nb, axis=1, keepdims=True)
    # Sign-aware: a flipped or interior face must not pass as aligned.
    tilt = np.degrees(np.arccos(np.clip(
        np.einsum("ij,ij->i", normals[patch], nb), 0.0, 1.0)))
    tilt = smooth_field(adj, tilt, TILT_SMOOTH)

    near = cKDTree(points[core]).query(points[patch])[0] <= foot_width
    tooth = (~np.isnan(h1)) & (h1 < GUARD_H) & (tilt < FOOT_TILT)
    tri = loc[faces[(loc[faces[:, 0]] >= 0) & (loc[faces[:, 1]] >= 0)
                    & (loc[faces[:, 2]] >= 0)]]
    sector = ((np.arctan2(v, u) + np.pi) / (np.pi / 4)).astype(int) % 8

    def selection(h):
        body = near & (h >= EDGE_HEIGHT) & ~tooth
        foot = near & ~body & (tilt >= FOOT_TILT) & (h >= FOOT_MIN) & ~tooth
        return polar_outline(uv, smooth_outline(uv, body | foot, tri))

    def base_fit(inside):
        if not inside.any():
            return None
        # Distances in the tangent plane, restricted to the same surface layer as the base.
        d_rim = cKDTree(uv[inside]).query(uv)[0]
        for scale in BASE_BAND_SCALES:
            band = (d_rim >= BASE_BAND_IN) & (d_rim <= BASE_BAND_OUT * scale) & (
                tilt <= BASE_BAND_TILT) & (np.abs(patch_h) <= RIM_BELOW)
            band &= ~((~np.isnan(h1)) & (h1 >= GUARD_H))
            if band.sum() < BASE_MIN_POINTS or len(
                    np.unique(sector[band])) < BASE_MIN_SECTORS:
                continue
            fit = fit_plane_robust(u[band], v[band], patch_h[band])
            if fit is not None and fit[1] <= BASE_MAX_RMS:
                return fit
        return None

    core_loc = np.isin(patch, core)
    abc, rms = np.zeros(3), np.nan
    h = patch_h.copy()
    for _ in range(BASE_ITERS):
        fit = base_fit(selection(h))
        if fit is None:
            break
        abc, rms = fit[0], fit[1]
        h = patch_h - (abc[0] + abc[1] * u + abc[2] * v)
    # The level-set blur may grow past the foot allowance; near caps the saved mask.
    sel = selection(h) & near & (h >= -RIM_BELOW)
    sel = majority_filter(sel, binary_adjacency(adj), MASK_MAJORITY_ROUNDS)
    idx = np.where(sel)[0]
    keep = idx[component_containing(patch[idx], core, edges, len(points))]
    cover = np.isin(core, patch[keep]).mean()
    if cover + 1e-9 < MASK_CORE_COVER:
        # The anchored base lost part of the attachment; do not extend a mask that
        # no longer contains the cleaned region. Keep the cleaned region and flag it.
        print(f"  [mask fallback] core coverage {cover:.2f} < {MASK_CORE_COVER} "
              f"at {np.round(centre, 1)}; keeping the cleaned region")
        return patch[core_loc], patch_h[core_loc], coef, np.nan
    return patch[keep], h[keep], coef, rms


# ---- candidate ------------------------------------------------------------------------

# Stage 2 plus cleanup and the saved mask. Returns (candidate, "") or (None, reason).
def grow_candidate(mem, dpts, bn, ctx, foot_width):
    points, normals, vtree, areas, edges, occ, faces, h1 = ctx
    centre = dpts[mem].mean(axis=0)
    n_ref = bn[mem].mean(axis=0)
    n_ref /= np.linalg.norm(n_ref)
    res = refine_cluster(points, normals, vtree, centre, n_ref, dpts[mem])
    if res is None:
        return None, "refinement failed (no clean ring)"
    idx, hh = res["idx"], res["h"]
    n_before = len(idx)
    cut = hh >= max(EDGE_HEIGHT, EDGE_REL * float(np.percentile(hh, 95)))
    idx, hh = idx[cut], hh[cut]
    if len(idx) < MIN_REGION_VERTICES:
        return None, "region vanished after cleanup"
    comp = largest_component(idx, edges, areas, len(points))
    idx, hh = idx[comp], hh[comp]
    if len(idx) < MIN_REGION_VERTICES:
        return None, "region too small after cleanup"
    area = float(areas[idx].sum())
    h95 = float(np.percentile(hh, 95))
    if foot_width > 0:
        mask_idx, mask_h, _, rim_rms = saved_mask(
            points, normals, faces, edges, idx, res["patch"], res["patch_h"],
            h1[res["patch"]], res["coef"], res["centre"], n_ref, foot_width)
    else:
        mask_idx, mask_h, rim_rms = idx, hh, np.nan
    cand = dict(
        idx=idx, cen=points[idx].mean(axis=0), area=area, h95=h95,
        h_top=float(hh[hh >= 0.8 * h95].mean()), rms=res["rms"],
        trim=100.0 * (1 - len(idx) / n_before), n_ref=n_ref,
        n_occ=abs(float(n_ref @ occ)), rim_rms=rim_rms,
        mask_idx=mask_idx, mask_h=mask_h,
        h95_saved=float(np.percentile(mask_h, 95)),
        qc="check" if (res["rms"] > QC_MAX_RING_RMS or area > QC_MAX_AREA
                       or (foot_width > 0 and not np.isfinite(rim_rms))) else "ok")
    return cand, ""


def gate_reasons(c, kept, taken):
    reasons = []
    if taken[c["idx"]].mean() > 0.3:
        reasons.append("duplicate of a kept attachment")
    if kept:
        dmin = np.linalg.norm(np.array([k["cen"] for k in kept]) - c["cen"],
                              axis=1).min()
        if dmin < MIN_SEPARATION:
            reasons.append(
                f"{dmin:.1f} mm from a kept attachment (< {MIN_SEPARATION})")
    if not (MIN_AREA <= c["area"] <= MAX_AREA):
        reasons.append(f"area {c['area']:.1f} outside {MIN_AREA}-{MAX_AREA}")
    if not (MIN_TOP_H <= c["h95"] <= MAX_TOP_H):
        reasons.append(f"h95 {c['h95']:.2f} outside {MIN_TOP_H}-{MAX_TOP_H}")
    if c["n_occ"] > MAX_N_OCC:
        reasons.append(
            f"normal along the occlusal axis (n.occ {c['n_occ']:.2f} > {MAX_N_OCC})")
    return reasons


def describe(c):
    return (f"area={c['area']:5.2f} mm2 h95={c['h95']:.2f} h_top={c['h_top']:.2f} "
            f"ring_rms={c['rms']:.3f} rim_rms={c['rim_rms']:.3f} trim={c['trim']:.0f}% "
            f"n_occ={c['n_occ']:.2f} n_saved={len(c['mask_idx'])}")


def evaluate_cluster(seed_area, mem, dpts, bn, h, ctx, kept, taken, foot_width):
    centre = dpts[mem].mean(axis=0)
    tag = (f"seed_area={seed_area:5.2f} h_seed_max={h[mem].max():.2f} "
           f"at {np.round(centre, 1)}")
    c, why = grow_candidate(mem, dpts, bn, ctx, foot_width)
    if c is None:
        return tag, None, [why]
    c["tag"] = tag
    return tag, c, gate_reasons(c, kept, taken)


# ---- viewer --------------------------------------------------------------------------

def draw_ids(seg, rows):
    cen = np.array([[r["cx"], r["cy"], r["cz"]] for r in rows])
    nrm = np.array([[r["nx"], r["ny"], r["nz"]] for r in rows])
    tips = cen + LEADER_LENGTH * nrm
    m = len(rows)
    lines = [[i, m + i]
             for i in range(m)] + [[m + i, m + i + 1] for i in range(m - 1)]
    colors = [[0, 0, 0]] * m + [[f, 0, 1 - f]
                                for f in np.linspace(0, 1, m - 1)]
    ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.vstack([cen, tips])),
                              o3d.utility.Vector2iVector(lines))
    ls.colors = o3d.utility.Vector3dVector(colors)
    title = "attachment ids (blue -> red = id order)"
    try:
        gui = o3d.visualization.gui
        app = gui.Application.instance
        app.initialize()
        vis = o3d.visualization.O3DVisualizer(title, 1280, 800)
        vis.show_settings = False
        vis.add_geometry("mesh", seg)
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "unlitLine"
        mat.line_width = 3.0
        vis.add_geometry("order", ls, mat)
        for i, p in enumerate(tips):
            vis.add_3d_label(p.astype(np.float32), str(i))
        vis.reset_camera_to_default()
        app.add_window(vis)
        app.run()
    except (AttributeError, TypeError) as e:
        print(
            f"[!] Text labels not available in this Open3D ({e}); showing lines only")
        o3d.visualization.draw_geometries([seg, ls], window_name=title,
                                          width=1024, height=768)


# ---- run ------------------------------------------------------------------------------

# Detect on one scan and save the outputs; returns the output directory.
def run(sample, scan="T1", reverse=False, show="seg", show_ids=False,
        expected_count=EXPECTED_COUNT, foot_width=FOOT_WIDTH):
    if scan == "T1_aligned" and not scan_path(sample, scan).exists():
        raise SystemExit(
            f"Missing file: {scan_path(sample, scan)} (run align.py first)")

    mesh = load_mesh(scan_path(sample, scan))
    points = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    normals = np.asarray(mesh.vertex_normals).copy()
    n = len(points)
    print(f"Vertices: {n}")

    # 1. Uniform working point set
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.normals = o3d.utility.Vector3dVector(normals)
    ds = pcd.voxel_down_sample(VOXEL)
    dpts = np.asarray(ds.points)
    dnrm = np.asarray(ds.normals)
    dnrm = dnrm / (np.linalg.norm(dnrm, axis=1, keepdims=True) + 1e-12)
    print(f"Working points: {len(dpts)} (voxel {VOXEL} mm)")

    # 2. Orient normals outward (outermost 15 % of the arch must face away from the centre)
    occ, mid = arch_geometry(dpts)
    radial, radius = radial_directions(dpts, occ, mid)
    outer = radius >= np.percentile(radius, 85)
    frac = float((flat_dot(dnrm[outer], radial[outer], occ) > 0).mean())
    flip = frac < 0.5
    print(f"Outward-facing fraction on the outer arch: {frac:.2f} -> "
          f"{'flipping' if flip else 'keeping'} normals")
    if flip:
        dnrm, normals = -dnrm, -normals
        mesh.vertex_normals = o3d.utility.Vector3dVector(normals)

    wtree = cKDTree(dpts)
    areas = vertex_areas(points, faces)
    wp_area = np.bincount(wtree.query(
        points)[1], weights=areas, minlength=len(dpts))
    mesh_edges = edges_of(faces)

    # 3. Which working points are evaluated
    border = border_vertices(faces, n)
    far = (cKDTree(points[border]).query(dpts)[0] > BORDER_MARGIN) if border.any() \
        else np.ones(len(dpts), dtype=bool)
    query_idx = np.where(far & (flat_dot(dnrm, radial, occ) >= BUCCAL_DOT))[0]
    print(f"Evaluated (buccal, away from border): {len(query_idx)} points")

    # 4. Stage 1
    print(f"Stage 1: annulus fits ({ANN_IN}-{ANN_OUT} mm) ... takes a while")
    h, ok, bn = annulus_height(dpts, dnrm, query_idx)
    print(f"Fits accepted: {ok.sum()} of {len(query_idx)} "
          f"({100 * ok.sum() / max(len(query_idx), 1):.0f} %)")
    h1 = stage1_on_vertices(points, dpts, h, ok)

    seeds = np.where(ok & (h >= SEED_HEIGHT))[0]
    print(f"Seed points (h >= {SEED_HEIGHT} mm): {len(seeds)}")

    # 5. Cluster seeds
    lab_seed = np.full(len(dpts), -1, dtype=np.int32)
    if len(seeds) >= DBSCAN_MIN_SAMPLES:
        eps = max(DBSCAN_EPS, 2.2 * VOXEL)
        lab_seed[seeds] = DBSCAN(eps=eps, min_samples=DBSCAN_MIN_SAMPLES,
                                 ).fit_predict(dpts[seeds])
        print(f"DBSCAN eps = {eps:.2f} mm")
    else:
        print("[!] Too few seeds; lower SEED_HEIGHT or raise ANN_MAX_RMS")

    clusters = []
    for c in sorted(set(lab_seed) - {-1}):
        mem = np.where(lab_seed == c)[0]
        area = float(wp_area[mem].sum())
        if area >= SEED_MIN_AREA:
            clusters.append((area, mem))
    clusters.sort(key=lambda t: -t[0])
    strong = [t for t in clusters if t[0] >= MIN_SEED_AREA]
    weak = [t for t in clusters if t[0] < MIN_SEED_AREA]
    print(f"\nSeed clusters: {len(clusters)} "
          f"({len(strong)} with seed area >= {MIN_SEED_AREA}, {len(weak)} smaller)")

    # 6. Stage 2. Strong clusters first (largest seed area first; this order only decides
    #    which of two overlapping candidates survives). Final ids are assigned afterwards.
    ctx = (points, normals, cKDTree(points), areas, mesh_edges, occ, faces, h1)
    taken = np.zeros(n, dtype=bool)
    kept = []
    for seed_area, mem in strong:
        tag, c, reasons = evaluate_cluster(seed_area, mem, dpts, bn, h, ctx,
                                           kept, taken, foot_width)
        if reasons:
            print(
                f"  [skip] {tag} | {describe(c) if c else ''} | {'; '.join(reasons)}")
            continue
        taken[c["idx"]] = True
        kept.append(c)

    # Smaller clusters only fill free slots, best (cleanest) ring first
    slots = max(expected_count - len(kept), 0)
    if weak and slots == 0:
        print(f"  {len(weak)} smaller seed clusters ignored "
              f"(no free slot, expected count {expected_count})")
    elif weak:
        print(f"  {slots} free slot(s): checking {len(weak)} smaller seed clusters "
              f"(ring_rms <= QC_MAX_RING_RMS required)")
        pool = []
        for seed_area, mem in weak:
            tag, c, reasons = evaluate_cluster(seed_area, mem, dpts, bn, h, ctx,
                                               kept, taken, foot_width)
            if c is not None and c["rms"] > QC_MAX_RING_RMS:
                reasons.append(f"ring_rms {c['rms']:.3f} > {QC_MAX_RING_RMS}")
            if reasons:
                print(
                    f"  [skip] {tag} | {describe(c) if c else ''} | {'; '.join(reasons)}")
            else:
                pool.append(c)
        pool.sort(key=lambda c: c["rms"])
        for c in pool:
            reasons = gate_reasons(c, kept, taken) if len(kept) < expected_count \
                else ["no free slot"]
            if reasons:
                print(
                    f"  [skip] {c['tag']} | {describe(c)} | {'; '.join(reasons)}")
                continue
            taken[c["idx"]] = True
            kept.append(c)

    # 7. Number along the arch
    labels_out = np.full(n, -1, dtype=np.int32)
    height_out = np.full(n, np.nan, dtype=np.float32)
    rows = []
    order = arch_order(np.array([k["cen"]
                       for k in kept]), occ, reverse) if kept else []
    print("\nAttachments in arch order (#0 = first):")
    for new_id, j in enumerate(order):
        k = kept[j]
        labels_out[k["mask_idx"]] = new_id
        height_out[k["mask_idx"]] = k["mask_h"]
        rows.append(dict(id=new_id, cx=k["cen"][0], cy=k["cen"][1], cz=k["cen"][2],
                         area_mm2=k["area"], h95_mm=k["h95"], h_top_mm=k["h_top"],
                         n_vertices=len(k["mask_idx"]), h95_saved_mm=k["h95_saved"],
                         ring_rms_mm=k["rms"], rim_rms_mm=k["rim_rms"],
                         nx=k["n_ref"][0], ny=k["n_ref"][1], nz=k["n_ref"][2],
                         qc_flag=k["qc"]))
        print(f"  [KEEP #{new_id}{' QC=check' if k['qc'] == 'check' else ''}] "
              f"{k['tag']} | {describe(k)}")
    attach = labels_out >= 0
    n_check = sum(row["qc_flag"] == "check" for row in rows)
    print(f"\nAttachments kept: {len(rows)} (expected {expected_count}), "
          f"flagged 'check': {n_check}")
    if expected_count and len(rows) != expected_count:
        print(f"[!] Count differs from {expected_count}: a missed or false detection "
              f"shifts the ids after it. Check the [skip] lines and the viewer.")

    # 8. Save
    out_dir = PROCESSED_DIR / sample
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = np.tile(GRAY, (n, 1))
    colors[attach] = RED
    seg = colored(mesh, colors)
    o3d.io.write_triangle_mesh(str(out_dir / f"{scan}_segmented.ply"), seg)
    np.save(out_dir / f"{scan}_attachment_labels.npy", labels_out)
    np.save(out_dir / f"{scan}_attachment_height.npy", height_out)
    csv_path = out_dir / f"{scan}_attachments.csv"
    if rows:
        with open(csv_path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    elif csv_path.exists():
        csv_path.unlink()          # no stale CSV next to all-background label files
        print(f"[!] No attachments kept: removed stale {csv_path.name}")
    print(f"Saved to {out_dir}")

    # 9. View
    if show_ids and rows:
        draw_ids(seg, rows)
    elif show != "none":
        o3d.visualization.draw_geometries([seg], window_name="attachments (red)",
                                          width=1024, height=768)
    return out_dir


def main(args):
    opts = vars(args).copy()
    run(opts.pop("sample"), opts.pop("scan"), **opts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Detect attachments on one scan automatically.")
    ap.add_argument("--sample", required=True,
                    help="Sample folder name, e.g. 2")
    ap.add_argument("--scan", choices=SCANS, default="T1",
                    help="which scan to process (T1_aligned needs align.py first)")
    ap.add_argument("--reverse", action="store_true",
                    help="number the attachments from the other end of the arch")
    ap.add_argument("--show", choices=["seg", "none"], default="seg")
    ap.add_argument("--show-ids", action="store_true",
                    help="open the viewer with every id drawn on a leader line "
                         "(overrides --show)")
    ap.add_argument("--expected-count", type=int, default=EXPECTED_COUNT,
                    help="attachments per scan; 0 = never accept smaller seed clusters")
    ap.add_argument("--foot-width", type=float, default=FOOT_WIDTH,
                    help="how far (mm) from the cleaned region the saved mask reaches; "
                         "0 disables the saved mask and keeps the cleaned region")
    main(ap.parse_args())
