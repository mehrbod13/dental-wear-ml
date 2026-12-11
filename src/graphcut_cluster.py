# src/graphcut_cluster.py

"""
Graph-cut re-segmentation of detected attachments (research candidate C3).

For every attachment of one scan, the saved mask of detect_attachments.py seeds a
binary min-cut over the mesh vertices around it (attachment = foreground, tooth =
background). The energy has

  - a data term from the height above the tooth, reconstructed so that it matches
    the detector's saved heights exactly inside the mask,
  - a boundary term from normal discontinuity and edge length,
  - hard core/outer seeds from the current mask, and
  - an optional hard geodesic star-convexity prior (arcs along the dijkstra path
    to the attachment centre cost infinity).

The cut replaces the blur + 0.5 level-set + polar median + majority chain inside
saved_mask(); the saved mask itself stays the seed and the source of the ids.
Outputs are written to data/processed/<sample>/graphcut/ with the same file names
as the detector, so measure_volume.py --source graphcut can read them unchanged.

Input : data/processed/<sample>/<scan>_attachments.csv and the mesh of the scan
Output: data/processed/<sample>/graphcut/
          <scan>_segmented.ply           attachments in red
          <scan>_attachment_labels.npy   int32 per vertex, -1 = background
          <scan>_attachment_height.npy   float32 height in mm, NaN elsewhere
          <scan>_attachments.csv         one row per attachment, ids unchanged

Usage:
    python src/graphcut_cluster.py --sample 2 --scan T2 --show none
    python src/graphcut_cluster.py --sample 1 --scan T1
"""

import argparse
import csv

import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, dijkstra, maximum_flow
from scipy.spatial import cKDTree

from config import PROCESSED_DIR
from detect_attachments import (
    FOOT_MIN, FOOT_TILT, GRAY, MASK_CORE_COVER, RED, SCANS, SEED_HEIGHT,
    TILT_SMOOTH, colored, component_containing, design_matrix, edges_of,
    fit_quadric_robust, load_mesh, patch_graph, refine_cluster, scan_path,
    smooth_field, tangent_frame, vertex_areas,
)

# ---- Constants (lengths in mm) ---------------------------------------------------------

STAR_PRIOR_ON = True      # hard geodesic star-convexity; toggle here for a sweep
BAND_MM = 2.0             # cut search band around the current mask
OUTER_MARGIN_MM = 0.5     # hard background farther than this from the mask
CORE_H_FRAC = 0.8         # hard foreground: mask vertices this high above the base
DEAD_LO = 0.08            # height where the unary leaves the tooth side
DEAD_HI = 0.30            # height where the unary reaches the attachment side
WALL_MARGIN_MM = 0.5      # the wall/foot boost only applies this close to the mask
W_DATA = 1.0              # unary weight
NORMAL_W = 6.0            # pairwise normal-discontinuity sharpness
FLOW_SCALE = 1000         # integer quantisation of scipy capacities
INF_SAFE = 2 ** 30        # scipy maximum_flow silently fails at capacities >= 2**31
RECON_MAX_RMS = 0.05      # abandon the cut above this height-reconstruction residual
QC_RECON_RMS = 0.02       # qc_flag = "check" above this reconstruction residual
AREA_LO_FRAC = 0.5        # reject cuts smaller than this fraction of the mask area
AREA_HI_FRAC = 1.6        # reject cuts larger than this fraction of the mask area
GRAPH_DIR = "graphcut"    # output subdirectory
ROW_KEYS = ("id", "cx", "cy", "cz", "area_mm2", "h95_mm", "h_top_mm", "n_vertices",
            "h95_saved_mm", "ring_rms_mm", "rim_rms_mm", "nx", "ny", "nz", "qc_flag")


def band_vertices(points, mask):
    """Vertices within BAND_MM of the mask (euclidean), plus a mask membership test."""
    dist = cKDTree(points[mask]).query(points)[0]
    band = np.where(dist <= BAND_MM)[0]
    in_mask = np.isin(band, mask)
    return band, dist[band], in_mask


def stage_base(points, normals, edges, tree, band, in_mask, row, height):
    """Height surface anchored on the detector's saved heights, or (None, why).

    The detector's saved heights are relative to a base fitted once inside detection.
    Re-fitting that base here would shift every height; instead a quadric is fitted to
    patch_h - saved_h over the mask, so the cut works on the same height field and only
    the outline changes. Outside the mask the quadric extrapolates the anchoring.
    """
    centre = np.array([float(row["cx"]), float(row["cy"]), float(row["cz"])])
    n_ref = np.array([float(row["nx"]), float(row["ny"]), float(row["nz"])])
    n_ref /= np.linalg.norm(n_ref)
    h_band = height[band]
    seeds = band[in_mask][h_band[in_mask] >= SEED_HEIGHT]
    if len(seeds) < 12:
        seeds = band[in_mask]
    res = refine_cluster(points, normals, tree, centre, n_ref, points[seeds])
    if res is None:
        return None, "stage-2 refinement failed"

    e1, e2 = tangent_frame(n_ref)
    rel = points[band] - centre
    u, v, w = rel @ e1, rel @ e2, rel @ n_ref
    coef = res["coef"]
    patch_h = w - design_matrix(u, v) @ coef

    fu = 2 * coef[0] * u + coef[1] * v + coef[3]
    fv = coef[1] * u + 2 * coef[2] * v + coef[4]
    nb = n_ref - fu[:, None] * e1 - fv[:, None] * e2
    nb /= np.linalg.norm(nb, axis=1, keepdims=True)
    nbrm = normals[band]
    # n_ref is the outward detector normal; align the vertex normals with it once.
    if np.einsum("ij,j->i", nbrm[in_mask], n_ref).mean() < 0:
        nbrm = -nbrm
    tilt = np.degrees(np.arccos(np.clip(
        np.einsum("ij,ij->i", nbrm, nb), 0.0, 1.0)))
    adj, _ = patch_graph(points, edges, band)
    tilt = smooth_field(adj, tilt, TILT_SMOOTH)

    target = patch_h[in_mask] - h_band[in_mask]
    fit = fit_quadric_robust(u[in_mask], v[in_mask], target)
    if fit is None:
        return None, "height reconstruction failed"
    if fit[1] > RECON_MAX_RMS:
        return None, f"height reconstruction rms {fit[1]:.3f} > {RECON_MAX_RMS}"
    h = patch_h - design_matrix(u, v) @ fit[0]
    return dict(u=u, v=v, h=h, tilt=tilt, adj=adj, recon_rms=fit[1],
                centre=centre), ""


def cut_attachment(points, normals, edges, areas, labels, mask, row, band, band_dist,
                   in_mask, base):
    """Min-cut one attachment; returns (result dict, "") or (None, why)."""
    k = int(row["id"])
    m = len(band)
    h, tilt = base["h"], base["tilt"]
    h95_saved = float(row["h95_saved_mm"])

    loc = np.full(len(points), -1, dtype=np.int64)
    loc[band] = np.arange(m)
    root_global = mask[np.argmin(np.linalg.norm(points[mask] - base["centre"], axis=1))]
    root = int(loc[root_global])

    core = in_mask & (h >= CORE_H_FRAC * h95_saved)
    core[root] = True
    if not core.any():
        return None, "empty core"
    other = (labels[band] >= 0) & (labels[band] != k)
    bg = (band_dist > OUTER_MARGIN_MM) | other
    bg |= (~in_mask) & (labels[band] < 0) & (h <= DEAD_LO) & (tilt < FOOT_TILT)
    bg &= ~core
    kind = np.zeros(m, dtype=np.int8)
    kind[core] = 1
    kind[bg] = -1

    both = (loc[edges[:, 0]] >= 0) & (loc[edges[:, 1]] >= 0)
    e = loc[edges[both]]
    length = np.linalg.norm(points[edges[both][:, 0]] - points[edges[both][:, 1]],
                            axis=1)
    dot = np.einsum("ij,ij->i", normals[edges[both][:, 0]], normals[edges[both][:, 1]])
    pair_w = length * np.exp(-NORMAL_W * (1.0 - np.clip(dot, -1.0, 1.0)))

    pred = np.full(m, -1, dtype=np.int64)
    if STAR_PRIOR_ON:
        dist, pred = dijkstra(base["adj"], indices=root, directed=False,
                              return_predecessors=True)
        pred = np.asarray(pred, dtype=np.int64)

    fg, flow_value = solve_cut(m, e[:, 0], e[:, 1], pair_w,
                               unary(h, tilt, band_dist), kind, pred)
    if not fg.any():
        return None, "empty cut"
    if flow_value == 0:
        return None, "zero-flow cut"

    fg_global = band[fg]
    comp = component_containing(fg_global, band[core], edges, len(points))
    final_local = np.where(fg)[0][comp]
    final = band[final_local]
    if len(final) == 0:
        return None, "cut lost the core"
    cover = np.isin(band[core], final).mean()
    if cover + 1e-9 < MASK_CORE_COVER:
        return None, f"core coverage {cover:.2f} < {MASK_CORE_COVER}"
    area_base = float(areas[mask].sum())
    area_new = float(areas[final].sum())
    if not (AREA_LO_FRAC * area_base <= area_new <= AREA_HI_FRAC * area_base):
        return None, f"area {area_new:.1f} outside {AREA_LO_FRAC}-{AREA_HI_FRAC} x mask"

    fg_children = np.ones(m, dtype=bool)
    valid = pred >= 0
    fg_children[valid] = fg[pred[valid]]
    star_frac = float(fg_children[final_local].mean())

    mask_h = h[final_local].astype(np.float32)
    h95 = float(np.percentile(mask_h.astype(np.float64), 95))
    qc = "check" if (row["qc_flag"] == "check"
                     or base["recon_rms"] > QC_RECON_RMS) else "ok"
    new_row = dict(
        id=k, cx=points[final, 0].mean(), cy=points[final, 1].mean(),
        cz=points[final, 2].mean(), area_mm2=area_new, h95_mm=h95,
        h_top_mm=float(np.mean(mask_h[mask_h >= 0.8 * h95])),
        n_vertices=len(final), h95_saved_mm=h95,
        ring_rms_mm=float(row["ring_rms_mm"]),
        rim_rms_mm=float(row["rim_rms_mm"]),
        nx=float(row["nx"]), ny=float(row["ny"]), nz=float(row["nz"]), qc_flag=qc)
    result = dict(final=final, mask_h=mask_h, row=new_row, star=star_frac,
                  n_before=len(mask), area_before=area_base)
    return result, ""


def unary(h, tilt, band_dist):
    """Foreground probability per band vertex from height plus the near-rim wall/foot."""
    t = np.clip((h - DEAD_LO) / (DEAD_HI - DEAD_LO), 0.0, 1.0)
    # the saved mask stops where the foot fillet is still tilted; recover that thin
    # wedge, but only at the rim - farther out a tilted, rising flank is tooth.
    wall = (h >= FOOT_MIN) & (tilt >= FOOT_TILT) & (band_dist <= WALL_MARGIN_MM)
    return np.maximum(t, wall)


def solve_cut(m, pair_i, pair_j, pair_w, t, kind, pred):
    """Integer min-cut; returns (foreground over band vertices, flow value)."""
    q = np.maximum(1, np.round(FLOW_SCALE * pair_w)).astype(np.int64)
    tq = np.round(FLOW_SCALE * W_DATA * t).astype(np.int64)
    oq = np.round(FLOW_SCALE * W_DATA * (1.0 - t)).astype(np.int64)
    finite_total = int(2 * q.sum() + tq.sum() + oq.sum())
    if finite_total + 1 >= INF_SAFE:
        factor = (INF_SAFE - 1) / (finite_total + 1)
        q = np.maximum(1, np.floor(q * factor)).astype(np.int64)
        tq = np.floor(tq * factor).astype(np.int64)
        oq = np.floor(oq * factor).astype(np.int64)
        finite_total = int(2 * q.sum() + tq.sum() + oq.sum())
    inf = finite_total + 1

    s, sink = m, m + 1
    cap_s = np.where(kind == 1, inf, tq).astype(np.int64)
    cap_t = np.where(kind == -1, inf, oq).astype(np.int64)
    rows = [pair_i, pair_j, np.full(m, s), np.arange(m)]
    cols = [pair_j, pair_i, np.arange(m), np.full(m, sink)]
    data = [q, q, cap_s, cap_t]
    if STAR_PRIOR_ON:
        valid = pred >= 0
        rows.append(np.where(valid)[0])
        cols.append(pred[valid])
        data.append(np.full(int(valid.sum()), inf, dtype=np.int64))
    rows, cols, data = (np.concatenate(rows), np.concatenate(cols),
                        np.concatenate(data))
    keep = data > 0
    cap = coo_matrix((data[keep], (rows[keep], cols[keep])),
                     shape=(m + 2, m + 2)).tocsr()
    res = maximum_flow(cap, s, sink)
    resid = (cap - res.flow).tocsr()
    resid.data[resid.data <= 0] = 0
    resid.eliminate_zeros()
    reach = breadth_first_order(resid, s, directed=True, return_predecessors=False)
    fg = np.zeros(m + 2, dtype=bool)
    fg[reach] = True
    return fg[:m], int(res.flow_value)


def run(sample, scan="T1", show="none"):
    """Re-segment every detected attachment of one scan; returns the output CSV."""
    in_dir = PROCESSED_DIR / sample
    out_dir = in_dir / GRAPH_DIR
    csv_out = out_dir / f"{scan}_attachments.csv"
    csv_out.unlink(missing_ok=True)
    det_csv = in_dir / f"{scan}_attachments.csv"
    if not det_csv.exists():
        print(f"[!] {scan}: no detection CSV -> skipped "
              f"(run detect_attachments.py first)")
        for suffix in ("_attachment_labels.npy", "_attachment_height.npy",
                       "_segmented.ply"):
            (out_dir / f"{scan}{suffix}").unlink(missing_ok=True)
        return None

    mesh_path = scan_path(sample, scan)
    if not mesh_path.exists():
        raise SystemExit(f"Missing file: {mesh_path} (run the detector first)")
    mesh = load_mesh(mesh_path)
    points = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    normals = np.asarray(mesh.vertex_normals).copy()
    n = len(points)
    labels = np.load(in_dir / f"{scan}_attachment_labels.npy")
    base_height = np.load(in_dir / f"{scan}_attachment_height.npy")
    if len(labels) != n or len(base_height) != n:
        raise SystemExit(f"{scan}: labels/heights do not match the mesh vertex "
                         f"count ({n}); rerun detect_attachments.py")
    with open(det_csv, newline="") as f:
        det_rows = list(csv.DictReader(f))
    print(f"[{scan}] mesh {n} vertices, {len(det_rows)} detected attachments")

    tree = cKDTree(points)
    areas = vertex_areas(points, faces)
    mesh_edges = edges_of(faces)
    labels_out = np.full(n, -1, dtype=np.int32)
    height_out = np.full(n, np.nan, dtype=np.float32)
    rows, fallbacks = [], 0

    for row in det_rows:
        k = int(row["id"])
        mask = np.where(labels == k)[0]
        result, why = None, "empty detection mask"
        if len(mask):
            band, band_dist, in_mask = band_vertices(points, mask)
            base, why = stage_base(points, normals, mesh_edges, tree, band,
                                   in_mask, row, base_height)
            if base is not None:
                result, why = cut_attachment(points, normals, mesh_edges, areas,
                                             labels, mask, row, band, band_dist,
                                             in_mask, base)
        if result is None:
            fallbacks += 1
            fallback_row = dict(row)
            fallback_row["qc_flag"] = "check"
            labels_out[mask] = k
            height_out[mask] = base_height[mask]
            rows.append(fallback_row)
            print(f"  [!] #{k}: {why}; keeping the detection mask")
            continue
        labels_out[result["final"]] = k
        height_out[result["final"]] = result["mask_h"]
        rows.append(result["row"])
        print(f"  [#{k}] cut n={result['n_before']}->{len(result['final'])} "
              f"area {result['area_before']:.1f}->{result['row']['area_mm2']:.1f} "
              f"star={result['star']:.2f} rim_rms={result['row']['rim_rms_mm']:.3f}")

    if not rows:
        for suffix in ("_attachment_labels.npy", "_attachment_height.npy",
                       "_attachments.csv", "_segmented.ply"):
            (out_dir / f"{scan}{suffix}").unlink(missing_ok=True)
        print(f"[!] {scan}: nothing kept; removed stale {GRAPH_DIR}/ outputs")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    colors = np.tile(GRAY, (n, 1))
    colors[labels_out >= 0] = RED
    seg = colored(mesh, colors)
    o3d.io.write_triangle_mesh(str(out_dir / f"{scan}_segmented.ply"), seg)
    np.save(out_dir / f"{scan}_attachment_labels.npy", labels_out)
    np.save(out_dir / f"{scan}_attachment_height.npy", height_out)
    with open(csv_out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(ROW_KEYS))
        wr.writeheader()
        wr.writerows(rows)
    print(f"Attachments: {len(rows)} (fallbacks: {fallbacks})")
    print(f"Saved to {out_dir}")

    if show != "none":
        o3d.visualization.draw_geometries([seg], window_name="graphcut (red)",
                                          width=1024, height=768)
    return csv_out


def main(args):
    run(args.sample, args.scan, args.show)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Graph-cut re-segmentation of detected attachments.")
    ap.add_argument("--sample", required=True, help="Sample folder name, e.g. 2")
    ap.add_argument("--scan", choices=SCANS, default="T1",
                    help="which scan to process (detect_attachments.py must have run)")
    ap.add_argument("--show", choices=["seg", "none"], default="seg")
    main(ap.parse_args())
