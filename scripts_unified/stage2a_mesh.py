"""Stage 2A: Poisson surface mesh (method of scripts/Andy_Scripts/Phase_2A_Poisson/mesh_local.ipynb / mesh_colab.ipynb).

Steps: load points -> crop to the subject -> statistical outlier removal -> normals (sparse:
estimated and flipped toward the cameras that saw each point; dense: taken from fused.ply) ->
Screened Poisson -> trim low-density vertices, crop to the cloud's box, clean, drop small pieces.

Input : SfM folder (sparse_best/), and for source "dense" the dense folder (fused.ply)
Output: <out_dir>/mesh.ply, mesh.obj, summary.json (counts, settings, input hashes, versions)
Runs on CPU. Optional plotly previews (show_previews) display in the notebook only.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- previews (plotly)

def _sample(n, limit):
    return np.random.default_rng(0).choice(n, size=min(n, limit), replace=False)


def _rgb(colors):
    return [f"rgb({r},{g},{b})" for r, g, b in (np.clip(colors, 0, 1) * 255).astype(int)]


def _points(cloud, limit, name, color=None):
    import plotly.graph_objects as go
    idx = _sample(len(cloud.points), limit)
    p = np.asarray(cloud.points)[idx]
    if color is None:
        color = _rgb(np.asarray(cloud.colors)[idx]) if cloud.has_colors() else "gray"
    return go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers", name=name,
                        marker=dict(size=1.5, color=color))


def _show(traces, title):
    import plotly.graph_objects as go
    fig = go.Figure(traces)
    fig.update_layout(title=title, height=750, scene_aspectmode="data",
                      margin=dict(l=0, r=0, t=40, b=0))
    fig.show()


def show_cloud(cloud, title, removed=None, limit=80_000):
    traces = [_points(cloud, limit, "kept")]
    if removed is not None and len(removed.points):
        traces.append(_points(removed, limit // 4, "removed", color="red"))
    _show(traces, title)


def show_normals(cloud, title, limit=3_000):
    import plotly.graph_objects as go
    idx = _sample(len(cloud.points), limit)
    p = np.asarray(cloud.points)[idx]
    n = np.asarray(cloud.normals)[idx]
    length = 0.02 * cloud.get_axis_aligned_bounding_box().get_max_extent()
    seg = np.full((len(p) * 3, 3), np.nan)
    seg[0::3], seg[1::3] = p, p + length * n
    lines = go.Scatter3d(x=seg[:, 0], y=seg[:, 1], z=seg[:, 2], mode="lines",
                         name="normals", line=dict(color="blue", width=2))
    _show([_points(cloud, 40_000, "points"), lines], title)


def show_mesh(m, title, max_triangles=200_000):
    import plotly.graph_objects as go
    if len(m.triangles) > max_triangles:
        m = m.simplify_quadric_decimation(max_triangles)
        title += " (preview simplified)"
    v, t = np.asarray(m.vertices), np.asarray(m.triangles)
    colors = _rgb(np.asarray(m.vertex_colors)) if m.has_vertex_colors() else None
    _show([go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=t[:, 0], j=t[:, 1], k=t[:, 2],
                     vertexcolor=colors)], title)


# --------------------------------------------------------------------------- steps

def load_points(sparse_best, source, fused=None):
    """Returns (rec, images, camera centres, point cloud, per-point camera direction or None)."""
    import open3d as o3d
    import pycolmap
    rec = pycolmap.Reconstruction(str(sparse_best))
    images = list(rec.images.values())
    cams = np.array([im.projection_center() for im in images])
    toward = None
    if source == "sparse":
        pts = list(rec.points3D.values())
        xyz = np.array([p.xyz for p in pts])
        center_of = {i: im.projection_center() for i, im in rec.images.items()}
        toward = np.empty_like(xyz)
        for k, p in enumerate(pts):
            v = np.array([center_of[e.image_id] for e in p.track.elements]) - p.xyz
            toward[k] = (v / np.linalg.norm(v, axis=1, keepdims=True)).sum(axis=0)
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
        pcd.colors = o3d.utility.Vector3dVector(np.array([p.color for p in pts]) / 255.0)
    elif source == "dense":
        pcd = o3d.io.read_point_cloud(str(fused))
        if len(pcd.points) == 0:
            raise RuntimeError(f"Could not read {fused}")
        if not pcd.has_normals():
            raise RuntimeError("fused.ply has no normals")
    else:
        raise ValueError(source)
    print("registered frames:", rec.num_reg_images(), "| points:", len(pcd.points),
          "| colors:", pcd.has_colors())
    return rec, images, cams, pcd, toward


def crop_to_subject(pcd, toward, images, cams, roi_scale):
    """Subject centre = point closest to all camera viewing axes (suits an inward orbit)."""
    d = np.array([im.viewing_direction() for im in images])
    Q = np.eye(3) - d[:, :, None] * d[:, None, :]
    center = np.linalg.solve(Q.sum(axis=0), np.einsum("nij,nj->i", Q, cams))
    radius = roi_scale * np.median(np.linalg.norm(cams - center, axis=1))
    keep = np.flatnonzero(np.linalg.norm(np.asarray(pcd.points) - center, axis=1) <= radius)
    pcd = pcd.select_by_index(keep)
    if toward is not None:
        toward = toward[keep]
    print(f"ROI radius {radius:.2f} | kept {len(keep)}")
    return pcd, toward


def remove_outliers(pcd, toward, voxel, nb_neighbors, std_ratio):
    if voxel > 0:
        if toward is not None:
            raise ValueError("voxel downsampling would misalign the sparse view directions; "
                             "keep voxel = 0 for source 'sparse'")
        pcd = pcd.voxel_down_sample(voxel)
    n_before = len(pcd.points)
    clean, kept = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    if toward is not None:
        toward = toward[kept]
    removed = pcd.select_by_index(kept, invert=True)
    removed.paint_uniform_color([1.0, 0.0, 0.0])
    print(f"outlier removal: {n_before} -> {len(clean.points)}")
    return clean, toward, removed, n_before


def orient_normals(pcd, toward, normal_knn):
    import open3d as o3d
    if toward is None:
        print("using the normals stored in fused.ply")
        return pcd
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=normal_knn))
    n = np.array(pcd.normals)
    flip = np.einsum("ij,ij->i", n, toward) < 0
    n[flip] *= -1
    pcd.normals = o3d.utility.Vector3dVector(n)
    print("normals flipped toward their cameras:", int(flip.sum()))
    return pcd


def poisson(pcd, depth):
    import open3d as o3d
    t = time.time()
    raw, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    densities = np.asarray(densities)
    side = 1.1 * pcd.get_axis_aligned_bounding_box().get_max_extent()   # 1.1 = default scale
    print(f"depth {depth}: {time.time() - t:.1f} s | finest cell ~{side / 2**depth:.3f} units "
          f"| raw {len(raw.vertices)} vertices, {len(raw.triangles)} triangles")
    return raw, densities


def trim(raw, densities, pcd, density_quantile, min_cluster_frac):
    import open3d as o3d
    mesh = o3d.geometry.TriangleMesh(raw)                 # copy, so raw stays intact
    mesh.remove_vertices_by_mask(densities < np.quantile(densities, density_quantile))
    mesh = mesh.crop(pcd.get_axis_aligned_bounding_box())
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    labels, counts, _ = mesh.cluster_connected_triangles()
    labels, counts = np.asarray(labels), np.asarray(counts)
    mesh.remove_triangles_by_mask(counts[labels] < min_cluster_frac * counts.max())
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    print(f"trimmed: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")
    return mesh


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


# --------------------------------------------------------------------------- stage

def run(ctx):
    """Pipeline entry point. ctx comes from run_control.execute."""
    import open3d as o3d
    import pycolmap
    s = ctx["settings"]
    source = s["source"]
    p = s[source]
    previews = s.get("show_previews", False)
    out = Path(ctx["out_dir"])
    sparse_best = Path(ctx["inputs"]["sfm"]) / "sparse_best"
    fused = Path(ctx["inputs"]["dense"]) / "fused.ply" if source == "dense" else None
    print("open3d", o3d.__version__, "| pycolmap", pycolmap.__version__, "| source", source)

    rec, images, cams, pcd, toward = load_points(sparse_best, source, fused)
    n_loaded = len(pcd.points)
    pcd, toward = crop_to_subject(pcd, toward, images, cams, p["roi_scale"])
    n_cropped = len(pcd.points)
    if previews:
        show_cloud(pcd, "cropped")
    pcd, toward, removed, _ = remove_outliers(pcd, toward, p["voxel"], p["nb_neighbors"],
                                              p["std_ratio"])
    n_clean = len(pcd.points)
    if previews:
        show_cloud(pcd, "red = removed", removed=removed)
    pcd = orient_normals(pcd, toward, p["normal_knn"])
    if previews:
        show_normals(pcd, "normals")
    raw, densities = poisson(pcd, p["depth"])
    mesh = trim(raw, densities, pcd, p["density_quantile"], p["min_cluster_frac"])
    if len(mesh.triangles) == 0:
        raise RuntimeError("the trimmed mesh is empty (try a lower density_quantile)")

    for name in ("mesh.ply", "mesh.obj"):
        if not o3d.io.write_triangle_mesh(str(out / name), mesh):
            raise RuntimeError(f"failed to write {name}")

    layout = ctx["layout"]
    inputs = [sparse_best / "images.bin", sparse_best / "points3D.bin"] + ([fused] if fused else [])
    _, pieces, _ = mesh.cluster_connected_triangles()
    summary = {
        "video": ctx["video"], "source": source,
        "inputs_sha256_16": {layout.rel(f): _sha(f) for f in inputs},
        "versions": {"open3d": o3d.__version__, "pycolmap": pycolmap.__version__},
        "settings": {"roi_scale": p["roi_scale"], "voxel": p["voxel"],
                     "nb_neighbors": p["nb_neighbors"], "std_ratio": p["std_ratio"],
                     "normal_knn": p["normal_knn"], "depth": p["depth"],
                     "density_quantile": p["density_quantile"],
                     "min_cluster_frac": p["min_cluster_frac"]},
        "points": {"loaded": n_loaded, "cropped": n_cropped, "after_outliers": n_clean},
        "mesh": {"vertices": len(mesh.vertices), "triangles": len(mesh.triangles),
                 "connected_pieces": len(pieces),
                 "closed_edges": mesh.is_edge_manifold(allow_boundary_edges=False),
                 "watertight": mesh.is_watertight()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["mesh"]))
    if previews:
        show_mesh(mesh, f"{source} depth {p['depth']}")
    return {"points": summary["points"], "mesh": summary["mesh"]}


def validate_output(out_dir, settings=None):
    out_dir = Path(out_dir)
    return [f"{n} is missing" for n in ("mesh.ply", "mesh.obj", "summary.json")
            if not (out_dir / n).is_file()]
