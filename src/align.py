# src/align.py

"""
Rigid alignment of T1 onto T2 (T2 fixed): hand-picked point pairs, then robust
point-to-plane ICP.

Output: data/processed/<sample>/T1_to_T2.npy, T1_aligned.stl

Usage:
    python src/align.py --sample 1
    python src/align.py --sample 1 --check --show heatmap
"""

import argparse

import numpy as np
import open3d as o3d

from config import DATA_DIR, PROCESSED_DIR
from detect_attachments import GRAY, load_mesh

# All lengths in millimetres
MIN_PAIRS = 4
SAMPLE_POINTS = 100_000
NORMAL_RADIUS = 0.75
STAGES = ((3.0, 1.0), (1.0, 0.3), (0.3, 0.1))  # (max correspondence, Tukey cut-off)
PICK_RMSE_WARN = 1.0
FITNESS_WARN = 0.5
COLLINEAR_RATIO = 0.05
OVERLAP_MM = 1.0
HEATMAP_MAX = 0.3
SEED = 0
VIEW_FRONT = (0.0, 0.0, 1.0)  # buccal view, +y (gingiva) up
VIEW_UP = (0.0, 1.0, 0.0)
PICK_MARKER_RADIUS = 0.7
PICK_MARKER_COLOR = (0.1, 0.9, 0.2)
PICK_FOV = 60.0  # vertical field of view of the pick window, degrees


# Returns the path where the saved 4x4 transform for a sample is stored.
def transform_path(sample):
    return PROCESSED_DIR / str(sample) / "T1_to_T2.npy"


# Returns the path of the aligned T1 mesh for a sample.
def aligned_path(sample):
    return PROCESSED_DIR / str(sample) / "T1_aligned.stl"


# Loads the T1 and T2 meshes for a sample from data/<sample>/.
def load_scans(sample):
    d = DATA_DIR / str(sample)
    return load_mesh(d / "T1.stl"), load_mesh(d / "T2.stl")


# Loads the saved 4x4 transform for a sample; raises if align.py was not run.
def load_transform(sample):
    p = transform_path(sample)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found; run align.py first")
    return np.load(p)


# Applies a 4x4 homogeneous transform to an (N, 3) array of points.
def apply_transform(points, T):
    return np.asarray(points) @ T[:3, :3].T + T[:3, 3]


_GUI_READY = False


# Returns the global Open3D gui.Application, initializing it exactly once.
def gui_application():
    global _GUI_READY
    app = o3d.visualization.gui.Application.instance
    if not _GUI_READY:
        app.initialize()
        _GUI_READY = True
    return app


# Maps pixel (x, y) to a mesh vertex via raycast; returns the nearest vertex or None.
def picked_vertex(camera, raycast, faces, points, x, y, size):
    inv = np.linalg.inv(np.asarray(camera.get_view_matrix(), dtype=float))
    half_h = np.tan(np.radians(PICK_FOV / 2))
    half_w = half_h * size[0] / size[1]
    nx, ny = 2.0 * x / size[0] - 1.0, 1.0 - 2.0 * y / size[1]
    d = inv[:3, :3] @ np.array([nx * half_w, ny * half_h, -1.0])
    d /= np.linalg.norm(d)
    o = inv[:3, 3]
    rays = o3d.core.Tensor(np.array([[*o, *d]], dtype=np.float32))
    ans = raycast.cast_rays(rays)
    t = float(ans["t_hit"].numpy()[0])
    if not np.isfinite(t):
        return None
    hit = o + t * d
    tri = faces[int(ans["primitive_ids"].numpy()[0])]
    return int(tri[np.argmin(np.linalg.norm(points[tri] - hit, axis=1))])


# Sets up world-fixed key/fill/rim lights so the surface is not washed out.
def scene_lights(fs):
    fs.enable_indirect_light(True)
    fs.set_indirect_light_intensity(10000.0)
    white = np.array([1.0, 1.0, 1.0], np.float32)
    fs.add_directional_light(
        "key", white, np.array([-0.4, -0.6, -0.8], np.float32), 90000.0, False)
    fs.add_directional_light(
        "fill", white, np.array([0.8, -0.1, -0.6], np.float32), 25000.0, False)
    fs.add_directional_light(
        "rim", white, np.array([0.0, 0.8, -0.4], np.float32), 15000.0, False)


# Frames the camera on the given meshes from the front view.
def fit_camera(scene_widget, geoms):
    pts = np.vstack([np.asarray(g.vertices) for g in geoms])
    bounds = o3d.geometry.AxisAlignedBoundingBox(pts.min(0), pts.max(0))
    centre = (bounds.min_bound + bounds.max_bound) / 2
    eye = centre + np.asarray(VIEW_FRONT, dtype=float) * (
        np.linalg.norm(bounds.max_bound - bounds.min_bound) /
        2 / np.tan(np.radians(PICK_FOV / 2)))
    scene_widget.setup_camera(PICK_FOV, bounds, centre.astype(np.float32))
    scene_widget.look_at(centre.astype(np.float32), eye.astype(np.float32),
                         np.asarray(VIEW_UP, dtype=np.float32))


# Shows the given meshes in an Open3D window; Q/Enter/close finishes.
def gui_show(geoms, title):
    gui = o3d.visualization.gui
    rendering = o3d.visualization.rendering
    app = gui_application()
    w = app.create_window(title, 1024, 768)
    sw = gui.SceneWidget()
    sw.scene = rendering.Open3DScene(w.renderer)
    sw.scene.set_background(np.array([0.85, 0.85, 0.85, 1.0], np.float32))
    mat = rendering.MaterialRecord()
    mat.shader = "defaultLit"
    mat.base_color = [1.0, 1.0, 1.0, 1.0]
    mat.base_roughness = 0.9
    for i, g in enumerate(geoms):
        sw.scene.add_geometry(f"mesh_{i}", g, mat,
                              add_downsampled_copy_for_fast_rendering=False)
    scene_lights(sw.scene.scene)
    fit_camera(sw, geoms)
    w.add_child(sw)

    def on_key(event):
        if event.type == gui.KeyEvent.Type.DOWN and \
                event.key in (gui.KeyName.ENTER, gui.KeyName.Q):
            w.close()
            return gui.Widget.EventCallbackResult.HANDLED
        return gui.Widget.EventCallbackResult.IGNORED

    sw.set_on_key(on_key)
    w.set_on_key(on_key)
    app.run()


# Interactive vertex picker: Shift+click add, Shift+right-click remove, Q/Enter finish.
# Returns the picked vertices in click order as an (N, 3) float array.
def pick_points(mesh, title, n_required=None, min_pairs=MIN_PAIRS):
    gui = o3d.visualization.gui
    rendering = o3d.visualization.rendering
    points = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    need = n_required or min_pairs

    raycast = o3d.t.geometry.RaycastingScene()
    raycast.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    sphere = o3d.geometry.TriangleMesh.create_sphere(
        PICK_MARKER_RADIUS, resolution=16)
    sphere.compute_vertex_normals()

    scan_mat = rendering.MaterialRecord()
    scan_mat.shader = "defaultLit"
    scan_mat.base_color = [*GRAY, 1.0]
    scan_mat.base_roughness = 0.9
    marker_mat = rendering.MaterialRecord()
    marker_mat.shader = "defaultLit"
    marker_mat.base_color = [*PICK_MARKER_COLOR, 1.0]
    marker_mat.base_roughness = 0.4

    app = gui_application()
    while True:
        picks = []
        press = []
        print(f"\n[{title}]")
        print("  Shift + left click: pick a point")
        print("  Shift + right click: remove the last point")
        print("  Q or Enter: finish")

        w = app.create_window(title, 1024, 768)
        scene_widget = gui.SceneWidget()
        scene_widget.scene = rendering.Open3DScene(w.renderer)
        scene_widget.scene.set_background(
            np.array([0.85, 0.85, 0.85, 1.0], dtype=np.float32))
        scene_widget.scene.add_geometry(
            "scan", mesh, scan_mat,
            add_downsampled_copy_for_fast_rendering=False)
        scene_lights(scene_widget.scene.scene)
        fit_camera(scene_widget, [mesh])
        w.add_child(scene_widget)

        def add(i):
            if i in picks:
                print(f"  vertex {i} is already picked")
                return
            picks.append(i)
            m = o3d.geometry.TriangleMesh(sphere)
            m.translate(points[i])
            scene_widget.scene.add_geometry(
                f"marker_{i}", m, marker_mat,
                add_downsampled_copy_for_fast_rendering=False)
            print(f"  pick {len(picks)}: vertex {i}")
            scene_widget.force_redraw()

        def remove_last():
            if not picks:
                print("  nothing to remove")
                return
            i = picks.pop()
            scene_widget.scene.remove_geometry(f"marker_{i}")
            print(f"  removed vertex {i} ({len(picks)} left)")
            scene_widget.force_redraw()

        def on_mouse(event):
            shift = event.is_modifier_down(gui.KeyModifier.SHIFT)
            if event.type == gui.MouseEvent.Type.BUTTON_DOWN and shift:
                if event.is_button_down(gui.MouseButton.LEFT):
                    press.append((event.x, event.y))
                elif event.is_button_down(gui.MouseButton.RIGHT):
                    remove_last()
                return gui.Widget.EventCallbackResult.HANDLED
            if event.type == gui.MouseEvent.Type.BUTTON_UP and press:
                x0, y0 = press.pop()
                # <= 4 px movement is treated as a click, not a drag
                if abs(event.x - x0) + abs(event.y - y0) <= 4:
                    f = scene_widget.frame
                    i = picked_vertex(scene_widget.scene.camera, raycast, faces,
                                      points, event.x, event.y,
                                      (f.width, f.height))
                    if i is not None:
                        add(i)
                return gui.Widget.EventCallbackResult.HANDLED
            return gui.Widget.EventCallbackResult.IGNORED

        def on_key(event):
            if event.type == gui.KeyEvent.Type.DOWN and \
                    event.key in (gui.KeyName.ENTER, gui.KeyName.Q):
                w.close()
                return gui.Widget.EventCallbackResult.HANDLED
            return gui.Widget.EventCallbackResult.IGNORED

        scene_widget.set_on_mouse(on_mouse)
        scene_widget.set_on_key(on_key)
        w.set_on_key(on_key)
        app.run()

        if (len(picks) == n_required) if n_required else (len(picks) >= min_pairs):
            return points[picks].astype(float)
        print(f"{len(picks)} points picked, need {'exactly ' if n_required else '>= '}"
              f"{need}; pick again")


# Least-squares rigid 4x4 transform mapping src[i] -> dst[i] (Kabsch).
def kabsch(src, dst):
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    sc, dc = src.mean(axis=0), dst.mean(axis=0)
    s = np.linalg.svd(src - sc, compute_uv=False)
    if s[1] < COLLINEAR_RATIO * s[0]:
        raise ValueError("picked points are nearly collinear")
    U, _, Vt = np.linalg.svd((src - sc).T @ (dst - dc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, dc - R @ sc
    return T


# Computes Kabsch on the picked pairs and returns (T, rmse in mm).
def initial_transform(p1, p2):
    T = kabsch(p1, p2)
    res = np.linalg.norm(apply_transform(p1, T) - p2, axis=1)
    rmse = float(np.sqrt(np.mean(res ** 2)))
    if rmse > PICK_RMSE_WARN:
        print(f"[!] pick rmse {rmse:.2f} mm, worst pick #{res.argmax() + 1}")
    return T, rmse


# Coarse-to-fine robust point-to-plane ICP; returns (T, fitness, inlier_rmse).
def refine_icp(src_mesh, dst_mesh, T_init, stages=STAGES, seed=SEED):
    reg = o3d.pipelines.registration
    if hasattr(o3d.utility, "random"):
        o3d.utility.random.seed(seed)
    src = src_mesh.sample_points_uniformly(SAMPLE_POINTS)
    dst = dst_mesh.sample_points_uniformly(SAMPLE_POINTS)
    dst.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=NORMAL_RADIUS,
                                                              max_nn=30))
    criteria = reg.ICPConvergenceCriteria(1e-6, 1e-6, 100)
    T = np.asarray(T_init, float)
    for max_dist, k in stages:
        est = reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k))
        r = reg.registration_icp(src, dst, max_dist, T, est, criteria)
        T = np.asarray(r.transformation)
    if r.fitness < FITNESS_WARN:
        print(f"[!] low ICP fitness {r.fitness:.2f}; check the picks")
    return T, float(r.fitness), float(r.inlier_rmse)


# Unsigned distance (mm) of each aligned T1 vertex to the T2 surface.
def distance_map(t1, t2, T):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(t2))
    q = o3d.core.Tensor(apply_transform(t1.vertices, T).astype(np.float32))
    return scene.compute_distance(q).numpy()


# Rotation and distance statistics on shared geometry (< OVERLAP_MM).
def alignment_quality(T, dist):
    shared = dist[dist < OVERLAP_MM]
    angle = np.degrees(
        np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
    q = dict(rotation_deg=float(angle),
             shared_pct=100 * len(shared) / len(dist))
    if len(shared):
        q.update(median_mm=float(np.median(shared)),
                 p90_mm=float(np.percentile(shared, 90)),
                 below_010_pct=float(100 * np.mean(shared < 0.10)))
    return q


# Formats an alignment-quality dict for printing; warns when alignment failed.
def format_quality(q):
    if "median_mm" not in q:
        return "[!] no shared geometry: alignment failed"
    return (f"rot {q['rotation_deg']:.1f} deg | overlap {q['shared_pct']:.1f} % | "
            f"dist median {q['median_mm']:.3f} p90 {q['p90_mm']:.3f} mm | "
            f"<0.1 mm {q['below_010_pct']:.1f} %")


# Shows aligned T1 over T2 either as an overlay or as a distance heatmap.
def show(t1, t2, T, dist, mode):
    a = o3d.geometry.TriangleMesh(t1)
    a.transform(T)
    if mode == "heatmap":
        x = np.clip(dist / HEATMAP_MAX, 0, 1)[:, None]
        a.vertex_colors = o3d.utility.Vector3dVector(
            (1 - x) * [0.1, 0.3, 1.0] + x * [1.0, 0.1, 0.1])
        gui_show([a], f"T1 -> T2 distance (red >= {HEATMAP_MAX} mm)")
    else:
        b = o3d.geometry.TriangleMesh(t2)
        a.paint_uniform_color([1.0, 0.706, 0.0])
        b.paint_uniform_color([0.0, 0.651, 0.929])
        gui_show([a, b], "T1 (orange) / T2 (blue)")


# Aligns one sample and saves the result; returns (T, quality dict).
def align_sample(sample, force=True, show_mode="overlay"):
    sample = str(sample)
    t1, t2 = load_scans(sample)
    if not force and transform_path(sample).exists():
        T = load_transform(sample)
        pick_rmse = None
    else:
        p1 = pick_points(t1, "T1: pick points WITHOUT attachments")
        p2 = pick_points(t2, "T2: same points, same order", n_required=len(p1))
        T0, pick_rmse = initial_transform(p1, p2)
        T, _, _ = refine_icp(t1, t2, T0)
        transform_path(sample).parent.mkdir(parents=True, exist_ok=True)
        np.save(transform_path(sample), T)
        moved = o3d.geometry.TriangleMesh(t1)
        moved.transform(T)
        moved.compute_triangle_normals()
        o3d.io.write_triangle_mesh(str(aligned_path(sample)), moved)

    dist = distance_map(t1, t2, T)
    q = alignment_quality(T, dist)
    q["pick_rmse_mm"] = pick_rmse
    prefix = f"[{sample}] " + \
        (f"picks {pick_rmse:.2f} mm | " if pick_rmse else "")
    print(prefix + format_quality(q))
    if show_mode:
        show(t1, t2, T, dist, show_mode)
    return T, q


def main():
    ap = argparse.ArgumentParser(description="Align T1 to T2.")
    ap.add_argument("--sample", required=True)
    ap.add_argument("--check", action="store_true",
                    help="report the saved alignment instead of aligning")
    ap.add_argument(
        "--show", choices=["overlay", "heatmap", "none"], default="overlay")
    args = ap.parse_args()
    if args.check:
        load_transform(args.sample)  # fail early instead of starting to pick
    align_sample(args.sample, force=not args.check,
                 show_mode=None if args.show == "none" else args.show)


if __name__ == "__main__":
    main()