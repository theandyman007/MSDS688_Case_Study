"""Read-only views of pipeline results for visualize.ipynb.

Built from scripts/Andy_Scripts/visualization.ipynb (camera path, cameras), Phase_2B_gsplat/view_local.ipynb
(training curves, held-out metrics, photo vs splat, interactive splat view) and
Phase_2A_Poisson/inspect_stage1.py (sparse points with camera positions; shown with plotly here
instead of an open3d desktop window).

Inputs : data_unified/ (including results copied back from Colab). Never runs a stage and never
         changes pipeline outputs. Only writes when saving is turned on, and then only to
         data_unified/[_quick_test/]<video>/report/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import paths
from paths import STAGES, read_record

MODES = {"real": False, "quick test": True}


# --------------------------------------------------------------------------- discovery

def discover(root, include_quick=True, videos="all"):
    """Every run folder with outputs: list of dicts (mode, video, run, stages{stage: folder})."""
    runs = []
    for mode, quick in MODES.items():
        if quick and not include_quick:
            continue
        layout = paths.Layout(root, {"mesh": {"source": "sparse"}}, quick)
        if not layout.data_dir.is_dir():
            continue
        for vdir in sorted(p for p in layout.data_dir.iterdir()
                           if p.is_dir() and not p.name.startswith("_")):
            if videos != "all" and vdir.name not in ([videos] if isinstance(videos, str) else videos):
                continue
            groups = [("(default)", vdir)]
            if (vdir / paths.RUNS_DIRNAME).is_dir():
                groups += [(r.name, r) for r in sorted((vdir / paths.RUNS_DIRNAME).iterdir())
                           if r.is_dir()]
            for run, base in groups:
                stages = {s: base / s for s in STAGES if (base / s).is_dir()}
                if stages:
                    runs.append(dict(mode=mode, quick=quick, video=vdir.name, run=run,
                                     stages=stages, layout=layout, video_dir=vdir))
    return runs


def title(r, stage):
    tag = "QUICK TEST | " if r["quick"] else ""
    return f"{tag}{r['video']} | run {r['run']} | {stage}"


def status_note(folder):
    rec = read_record(folder)
    if not rec:
        return "no settings.json (not made by the unified pipeline, or interrupted at the start)"
    if rec.get("status") != "complete":
        return f"incomplete (status {rec.get('status')!r}); shown only if its files exist"
    return None


def input_folder(r, stage_folder, name):
    """The folder a stage actually read `name` from (from its settings.json), e.g. its SfM."""
    rec = read_record(stage_folder) or {}
    info = rec.get("inputs", {}).get(name)
    return r["layout"].from_rel(info["path"]) if info else None


def report_dir(r):
    d = r["video_dir"] / "report"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save_fig(fig, r, name, save):
    if not save:
        return
    out = report_dir(r) / f"{r['run'].strip('()')}_{name}"
    if hasattr(fig, "write_html"):             # plotly
        fig.write_html(str(out) + ".html", include_plotlyjs="cdn")
    else:                                      # matplotlib
        fig.savefig(str(out) + ".png", dpi=120, bbox_inches="tight")


# --------------------------------------------------------------------------- frames

def show_frames(r, n_thumbs=12, save=False):
    import matplotlib.pyplot as plt
    from PIL import Image
    d = r["stages"]["frames"]
    rows = list(csv.DictReader(open(d / "frames_log.csv"))) if (d / "frames_log.csv").is_file() else []
    files = sorted(d.glob("frame_*.jpg"))
    print(f"{title(r, 'frames')}: {len(files)} frames")
    if not files:
        return
    pick = [files[i] for i in np.linspace(0, len(files) - 1, min(n_thumbs, len(files))).astype(int)]
    cols = 6
    fig, axes = plt.subplots(int(np.ceil(len(pick) / cols)), cols,
                             figsize=(16, 2.6 * np.ceil(len(pick) / cols)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, f in zip(axes.flat, pick):
        ax.imshow(Image.open(f))
        ax.set_title(f.name, fontsize=8)
    fig.suptitle(title(r, "frames: evenly spaced samples"))
    plt.tight_layout()
    _save_fig(fig, r, "frames_thumbnails", save)
    plt.show()
    if rows:
        fig, ax = plt.subplots(figsize=(14, 3))
        ax.plot([int(x["source_frame"]) for x in rows], [float(x["sharpness"]) for x in rows], ".-")
        ax.set_xlabel("source video frame")
        ax.set_ylabel("sharpness (Laplacian variance)")
        ax.set_title(title(r, "sharpness of the kept frame in each window"))
        plt.tight_layout()
        _save_fig(fig, r, "frames_sharpness", save)
        plt.show()


# --------------------------------------------------------------------------- SfM

def sfm_metrics(d):
    p = Path(d) / "metrics.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def show_sfm(r, point_limit=80_000, save=False):
    import matplotlib.pyplot as plt
    import pandas as pd
    import pycolmap
    d = r["stages"]["sfm"]
    m = sfm_metrics(d)
    if not (d / "sparse_best").is_dir():
        print(f"{title(r, 'sfm')}: no sparse_best/ (skipped)")
        return
    print(f"{title(r, 'sfm')}: registered {m.get('registered')} / {m.get('total')} images | "
          f"{m.get('points3D')} points | mean reprojection error "
          f"{m.get('mean_reproj_px', float('nan')):.3f} px | models {m.get('n_models')} | "
          f"pycolmap CUDA {m.get('has_cuda')}")
    if m.get("unregistered"):
        print("  unregistered:", m["unregistered"])
    rec = pycolmap.Reconstruction(str(d / "sparse_best"))
    for c in rec.cameras.values():
        print("  camera:", c)
    if not (d / "camera_path.csv").is_file():
        print("  no camera_path.csv")
        return
    df = pd.read_csv(d / "camera_path.csv")
    C = df[["x", "y", "z"]].to_numpy()
    P = np.array([p.xyz for p in rec.points3D.values()])
    if len(C) > 1:
        step = np.linalg.norm(np.diff(C, axis=0), axis=1)
        print(f"  camera path: {len(C)} cameras | median step {np.median(step):.4g} | "
              f"max/median {step.max() / np.median(step):.1f} | largest steps after index "
              f"{np.argsort(step)[-5:][::-1].tolist()}")
    lo, hi = np.percentile(P, 1, axis=0), np.percentile(P, 99, axis=0)
    Pc = P[np.all((P >= lo) & (P <= hi), axis=1)]
    fig = plt.figure(figsize=(14, 12))
    for i, (el, az, t) in enumerate([(20, 45, "Perspective"), (90, -90, "Top-down"),
                                     (0, 0, "Side X"), (0, 90, "Side Y")], 1):
        ax = fig.add_subplot(2, 2, i, projection="3d")
        ax.scatter(*Pc[::5].T, s=0.3, c="gray", alpha=0.5)
        ax.plot(*C.T, "r.-", ms=2, lw=1)
        ax.scatter(*C[0], c="green", s=40, label="start")
        ax.scatter(*C[-1], c="blue", s=40, label="end")
        ax.set_box_aspect(np.ptp(np.vstack([Pc, C]), axis=0))
        ax.view_init(elev=el, azim=az)
        ax.set_title(t)
    ax.legend()
    fig.suptitle(title(r, "camera path (red) and sparse points (1st-99th percentile)"))
    plt.tight_layout()
    _save_fig(fig, r, "sfm_camera_path", save)
    plt.show()
    # Interactive view (replaces inspect_stage1.py's open3d window): coloured points + cameras
    import plotly.graph_objects as go
    pts = list(rec.points3D.values())
    idx = np.random.default_rng(0).choice(len(pts), size=min(len(pts), point_limit), replace=False)
    xyz = np.array([pts[i].xyz for i in idx])
    col = [f"rgb({c[0]},{c[1]},{c[2]})" for c in (pts[i].color for i in idx)]
    fig = go.Figure([go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers",
                                  marker=dict(size=1.5, color=col), name="points"),
                     go.Scatter3d(x=C[:, 0], y=C[:, 1], z=C[:, 2], mode="markers+lines",
                                  marker=dict(size=2, color="red"), name="cameras")])
    fig.update_layout(title=title(r, "sparse points and cameras (interactive)"), height=650,
                      scene_aspectmode="data", margin=dict(l=0, r=0, t=40, b=0))
    _save_fig(fig, r, "sfm_points_interactive", save)
    fig.show()


# --------------------------------------------------------------------------- dense

def show_dense(r, point_limit=80_000, save=False):
    import open3d as o3d
    import stage2a_mesh as m
    p = r["stages"]["dense"] / "fused.ply"
    if not p.is_file():
        print(f"{title(r, 'dense')}: no fused.ply (skipped)")
        return
    pcd = o3d.io.read_point_cloud(str(p))
    print(f"{title(r, 'dense')}: {len(pcd.points):,} points | normals {pcd.has_normals()} | "
          f"{p.stat().st_size / 1e6:.0f} MB")
    import plotly.graph_objects as go
    fig = go.Figure([m._points(pcd, point_limit, "dense points")])
    fig.update_layout(title=title(r, f"dense cloud (showing up to {point_limit:,} points)"),
                      height=650, scene_aspectmode="data", margin=dict(l=0, r=0, t=40, b=0))
    _save_fig(fig, r, "dense_points", save)
    fig.show()


# --------------------------------------------------------------------------- mesh

def show_mesh(r, max_triangles=200_000, save=False):
    import open3d as o3d
    import plotly.graph_objects as go
    import stage2a_mesh as m
    d = r["stages"]["mesh"]
    if not (d / "mesh.ply").is_file():
        print(f"{title(r, 'mesh')}: no mesh.ply (skipped)")
        return
    s = json.loads((d / "summary.json").read_text()) if (d / "summary.json").is_file() else {}
    mesh = o3d.io.read_triangle_mesh(str(d / "mesh.ply"))
    print(f"{title(r, 'mesh')}: {len(mesh.vertices):,} vertices | {len(mesh.triangles):,} triangles"
          f" | source {s.get('source')} | depth {s.get('settings', {}).get('depth')} | "
          f"pieces {s.get('mesh', {}).get('connected_pieces')} | watertight "
          f"{s.get('mesh', {}).get('watertight')}")
    show = mesh
    note = ""
    if len(mesh.triangles) > max_triangles:
        show = mesh.simplify_quadric_decimation(max_triangles)
        note = " (preview simplified)"
    v, t = np.asarray(show.vertices), np.asarray(show.triangles)
    colors = m._rgb(np.asarray(show.vertex_colors)) if show.has_vertex_colors() else None
    fig = go.Figure([go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=t[:, 0], j=t[:, 1], k=t[:, 2],
                               vertexcolor=colors, color=None if colors else "lightgray")])
    fig.update_layout(title=title(r, "mesh" + note), height=700, scene_aspectmode="data",
                      margin=dict(l=0, r=0, t=40, b=0))
    _save_fig(fig, r, "mesh", save)
    fig.show()


# --------------------------------------------------------------------------- splat

def show_splat_training(r, save=False):
    import matplotlib.pyplot as plt
    d = r["stages"]["splat"]
    if not (d / "log.json").is_file():
        print(f"{title(r, 'splat')}: no log.json (skipped)")
        return
    log = json.loads((d / "log.json").read_text())
    step = [x["step"] for x in log]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
    for ax, key, t in zip(axes, ["loss", "n", "peak_gb"],
                          ["Training loss", "Number of Gaussians", "Peak GPU memory (GB)"]):
        ax.plot(step, [x[key] for x in log])
        ax.set_title(t)
        ax.set_xlabel("step")
    fig.suptitle(title(r, "splat training"))
    plt.tight_layout()
    _save_fig(fig, r, "splat_training", save)
    plt.show()


def splat_metrics(d):
    p = Path(d) / "eval" / "metrics.json"
    return json.loads(p.read_text()) if p.is_file() else None


def show_splat_metrics(r, save=False):
    import matplotlib.pyplot as plt
    m = splat_metrics(r["stages"]["splat"])
    if not m:
        print(f"{title(r, 'splat')}: no eval/metrics.json (training did not save metrics)")
        return None
    rows = m["per_view"]
    print(f"{title(r, 'splat')}: {len(rows)} held-out views | {m['num_gaussians']:,} Gaussians | "
          + " | ".join(f"{k.upper()} {v:.3f}" for k, v in m["mean"].items()))
    print("  note:", m.get("note", ""))
    fig, axes = plt.subplots(3, 1, figsize=(13, 7), sharex=True)
    names = [Path(x["name"]).stem.replace("frame_", "") for x in rows]
    for ax, key in zip(axes, ["psnr", "ssim", "lpips"]):
        ax.bar(names, [x[key] for x in rows])
        ax.axhline(m["mean"][key], color="black", linestyle="--", linewidth=1)
        ax.set_ylabel(key.upper() + (" (lower is better)" if key == "lpips" else ""))
    axes[-1].set_xlabel("held-out frame number")
    axes[-1].tick_params(axis="x", rotation=90)
    fig.suptitle(title(r, "held-out metrics"))
    plt.tight_layout()
    _save_fig(fig, r, "splat_metrics", save)
    plt.show()
    return rows


def compare_view(r, name, rows, save=False):
    """Photo vs splat render vs difference for one held-out view (from the saved eval PNGs)."""
    import matplotlib.pyplot as plt
    from PIL import Image
    d = r["stages"]["splat"] / "eval"
    x = next(x for x in rows if x["name"] == name)
    stem = Path(name).stem
    gt = np.asarray(Image.open(d / "gt" / f"{stem}.png"), dtype=np.float32)
    out = np.asarray(Image.open(d / "splat" / f"{stem}.png"), dtype=np.float32)
    err = np.abs(gt - out).mean(axis=2) / 255.0
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    axes[0].imshow(gt.astype(np.uint8))
    axes[0].set_title(f"photo: {name}")
    axes[1].imshow(out.astype(np.uint8))
    axes[1].set_title(f"splat: PSNR {x['psnr']:.2f}, SSIM {x['ssim']:.3f}, LPIPS {x['lpips']:.3f}")
    axes[2].imshow(err, cmap="magma", vmin=0, vmax=0.25)
    axes[2].set_title("difference (brighter = larger error)")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title(r, "photo vs splat (held-out view)"))
    plt.tight_layout()
    _save_fig(fig, r, f"splat_compare_{stem}", save)
    plt.show()


def show_comparisons(r, rows, interactive=True, save=False):
    """Best and worst held-out views, plus a dropdown over all of them (ipywidgets)."""
    by = sorted(rows, key=lambda x: x["psnr"])
    for x in ([by[0], by[-1]] if len(by) > 1 else by):
        compare_view(r, x["name"], rows, save)
    if interactive and len(by) > 2:
        import ipywidgets as widgets
        options = [(f"{x['name']}  (PSNR {x['psnr']:.1f})", x["name"]) for x in by]
        print("All held-out views, worst to best:")
        widgets.interact(lambda name: compare_view(r, name, rows),
                         name=widgets.Dropdown(options=options, value=by[-1]["name"],
                                               description="view"))


def splat_viewer(r, start_frame=None):
    """Interactive novel-view renderer (view_local.ipynb). Needs an NVIDIA GPU, torch and gsplat."""
    import ipywidgets as widgets
    import pycolmap
    import torch
    from IPython.display import display
    from PIL import Image
    from gsplat.rendering import rasterization
    d = r["stages"]["splat"]
    sfm = input_folder(r, d, "sfm")
    if sfm is None or not (sfm / "undistorted" / "sparse").is_dir():
        print("splat viewer: the SfM folder this splat was trained from is not here "
              f"({sfm}); copy its undistorted/sparse/ back to use the viewer.")
        return
    dev = "cuda"
    ck = torch.load(d / "ckpt.pt", map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    splats = {k: v.to(dev) for k, v in ck["splats"].items()}
    del ck
    gauss = dict(means=splats["means"], quats=splats["quats"],
                 scales=torch.exp(splats["scales"]), opacities=torch.sigmoid(splats["opacities"]),
                 colors=torch.cat([splats["sh0"], splats["shN"]], 1))
    bg = torch.ones(3, device=dev) if cfg["bg"] == "white" else torch.zeros(3, device=dev)
    rec = pycolmap.Reconstruction(str(sfm / "undistorted" / "sparse"))
    images = sorted(rec.images.values(), key=lambda i: i.name)
    cam = rec.cameras[images[0].camera_id]
    W, H = cam.width // cfg["factor"], cam.height // cfg["factor"]
    K = np.array(cam.calibration_matrix(), dtype=np.float32)
    K[0] *= W / cam.width
    K[1] *= H / cam.height

    def c2w_of(im):
        pose = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        w2c = np.eye(4)
        w2c[:3] = pose.matrix()
        return np.linalg.inv(w2c)

    poses = np.stack([c2w_of(im) for im in images])
    dirs = poses[:, :3, 2]
    Q = np.eye(3) - dirs[:, :, None] * dirs[:, None, :]
    center = np.linalg.solve(Q.sum(0), np.einsum("nij,nj->i", Q, poses[:, :3, 3]))
    up = -poses[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    print(f"{title(r, 'splat viewer')}: {len(gauss['means']):,} Gaussians | {len(images)} cameras "
          f"| render size {W} x {H}. Release a slider to render; views far from the camera path "
          "can show haze and floating blobs.")

    def axis_rotation(axis, degrees):
        a, t = axis / np.linalg.norm(axis), np.radians(degrees)
        X = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        return np.eye(3) + np.sin(t) * X + (1 - np.cos(t)) * X @ X

    @torch.no_grad()
    def render(c2w):
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=dev)
        img, _, _ = rasterization(
            gauss["means"], gauss["quats"], gauss["scales"], gauss["opacities"], gauss["colors"],
            w2c[None], torch.tensor(K, device=dev)[None], W, H,
            sh_degree=cfg["sh_degree"], packed=False, backgrounds=bg[None])
        return Image.fromarray((img[0].clamp(0, 1) * 255).byte().cpu().numpy())

    def novel_view(frame, orbit, tilt, distance):
        c2w = poses[frame].copy()
        R = axis_rotation(up, orbit)
        R = axis_rotation(R @ c2w[:3, 0], -tilt) @ R
        c2w[:3, :3] = R @ c2w[:3, :3]
        c2w[:3, 3] = center + distance * (R @ (c2w[:3, 3] - center))
        display(render(c2w))

    def slider(cls, value, lo, hi, step, name):
        return cls(value=value, min=lo, max=hi, step=step, description=name,
                   continuous_update=False, layout=widgets.Layout(width="500px"))

    start = len(images) // 4 if start_frame is None else start_frame
    widgets.interact(
        novel_view,
        frame=slider(widgets.IntSlider, start, 0, len(images) - 1, 1, "start frame"),
        orbit=slider(widgets.IntSlider, 0, -180, 180, 5, "orbit (deg)"),
        tilt=slider(widgets.IntSlider, 0, -45, 45, 5, "tilt (deg)"),
        distance=slider(widgets.FloatSlider, 1.0, 0.4, 2.0, 0.1, "distance"))


# --------------------------------------------------------------------------- summary

def summary_table(runs):
    """One row per run: recorded results and the settings that differ (the run label)."""
    import pandas as pd
    import run_control
    rows = []
    for r in runs:
        row = {"video": r["video"], "data": "QUICK TEST" if r["quick"] else "real",
               "run (non-default settings)": r["run"]}
        out_of_date = []
        for s, d in r["stages"].items():
            rec = read_record(d)
            if not rec:
                row[f"{s} status"] = "no record"
                continue
            row[f"{s} status"] = rec.get("status")
            res = rec.get("results", {})
            if rec.get("status") == "complete" and run_control.stale_reasons(r["layout"], d):
                out_of_date.append(s)
            if s == "frames":
                row["frames kept"] = res.get("frames_saved")
                row["frame max side"] = rec["settings"].get("max_side")
            elif s == "sfm":
                row["registered / total"] = (f"{res.get('registered')}/{res.get('total')}"
                                             if res else None)
                row["reproj px"] = (round(res["mean_reproj_px"], 3)
                                    if res.get("mean_reproj_px") is not None else None)
                row["sparse points"] = res.get("points3D")
            elif s == "dense":
                row["dense points"] = res.get("points")
            elif s == "mesh":
                rs = rec.get("result_settings", {})
                row["mesh source/depth"] = f"{rs.get('source')}/d{rs.get('depth')}"
                row["mesh vertices"] = res.get("mesh", {}).get("vertices")
                row["mesh triangles"] = res.get("mesh", {}).get("triangles")
            elif s == "splat":
                row["splat steps"] = rec["settings"].get("max_steps")
                mean = res.get("mean") or (splat_metrics(d) or {}).get("mean") or {}
                for k in ("psnr", "ssim", "lpips"):
                    row[k.upper()] = round(mean[k], 3) if k in mean else None
                row["gaussians"] = res.get("num_gaussians")
        row["out of date"] = ", ".join(out_of_date) or ""
        rows.append(row)
    return pd.DataFrame(rows)
