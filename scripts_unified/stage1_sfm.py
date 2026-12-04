"""Stage 1: Structure-from-Motion with pycolmap 4.2.1 (same method as scripts/Andy_Scripts/Phase_1_SfM/sfm_pipeline.py).

SIFT features with one shared camera, sequential matching, incremental mapping; the model with
the most registered images is kept.

Input : frames folder (frame_0000.jpg ..., consecutive in time)
Output: <out_dir>/
          images/            the frames used (copied; COLMAP and undistortion read them here)
          database.db        COLMAP database
          sparse/            raw mapper output (one numbered subfolder per model)
          sparse_best/       largest model, COLMAP binary (cameras/images/points3D...)
          sparse_points.ply  sparse point cloud
          undistorted/       undistorted images + PINHOLE model (input for dense and splat)
          summary.txt        registration summary
          metrics.json       registration metrics, timings, settings
          camera_path.csv    camera centres in name order (for the camera-path plot)
"""
from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pycolmap


def _cam_center(im):
    try:
        return np.asarray(im.projection_center())
    except AttributeError:
        T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        M = T.matrix()
        return -M[:, :3].T @ M[:, 3]


def prepare_frames(src_dir, dst_dir, n_frames=None):
    """Copy the first n_frames consecutive frames (all if None) to dst_dir.
    Consecutive, not strided, so neighbouring frames keep their overlap."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    frames = sorted(src_dir.glob("*.jpg"))
    if not frames:
        raise RuntimeError(f"No .jpg files in {src_dir}")
    if n_frames is not None:
        frames = frames[:n_frames]
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in frames:
        shutil.copy(f, dst_dir / f.name)
    return [f.name for f in frames]


def extract(database_path, image_dir, camera_model="OPENCV"):
    """SIFT features, one shared camera for all frames."""
    reader_options = pycolmap.ImageReaderOptions()
    reader_options.camera_model = camera_model
    pycolmap.extract_features(database_path, image_dir,
                              camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader_options)


def match(database_path, overlap=20):
    """Sequential matching (frames come from one continuous walk)."""
    pairing = pycolmap.SequentialPairingOptions()
    pairing.overlap = overlap
    pycolmap.match_sequential(database_path, pairing_options=pairing)


def map_incremental(database_path, image_dir, sparse_dir):
    """Incremental mapping with bundle adjustment. Returns {id: Reconstruction}."""
    sparse_dir = Path(sparse_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    maps = pycolmap.incremental_mapping(database_path, image_dir, sparse_dir)
    if not maps:
        raise RuntimeError("No model was reconstructed (check parallax, blur, overlap).")
    return maps


def pick_best(maps):
    """Largest model by registered image count."""
    best_id = max(maps, key=lambda k: maps[k].num_reg_images())
    return best_id, maps[best_id]


def summarize(maps, best_id, rec, image_names):
    reg_names = {im.name for im in rec.images.values()}
    missing = sorted(set(image_names) - reg_names)
    return "\n".join([
        f"models found:            {len(maps)}  "
        f"(registered per model: { {k: m.num_reg_images() for k, m in maps.items()} })",
        f"best model id:           {best_id}",
        f"registered / total:      {rec.num_reg_images()} / {len(image_names)}",
        f"sparse 3D points:        {rec.num_points3D()}",
        f"observations:            {rec.compute_num_observations()}",
        f"mean reprojection error: {rec.compute_mean_reprojection_error():.4f} px",
        f"unregistered frames ({len(missing)}): {missing}",
    ])


def save_outputs(rec, image_dir, out_dir, undistort=True):
    """COLMAP binary model, sparse PLY, and undistorted images."""
    out_dir = Path(out_dir)
    best_dir = out_dir / "sparse_best"
    best_dir.mkdir(parents=True, exist_ok=True)
    rec.write(best_dir)
    rec.export_PLY(str(out_dir / "sparse_points.ply"))
    if undistort:
        pycolmap.undistort_images(out_dir / "undistorted", best_dir, image_dir)


def export_metrics(rec, maps, names, out_dir, timings, settings):
    """metrics.json and camera_path.csv, for visualization and comparison."""
    out_dir = Path(out_dir)
    reg = sorted(rec.images.values(), key=lambda im: im.name)
    with open(out_dir / "camera_path.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "x", "y", "z"])
        for im in reg:
            w.writerow([im.name, *_cam_center(im).tolist()])
    metrics = {
        "pycolmap": pycolmap.__version__,
        "has_cuda": bool(getattr(pycolmap, "has_cuda", False)),
        "settings": settings,
        "timings_s": timings,
        "n_models": len(maps),
        "registered_per_model": {str(k): m.num_reg_images() for k, m in maps.items()},
        "registered": rec.num_reg_images(),
        "total": len(names),
        "unregistered": sorted(set(names) - {im.name for im in reg}),
        "points3D": rec.num_points3D(),
        "observations": rec.compute_num_observations(),
        "mean_reproj_px": rec.compute_mean_reprojection_error(),
        "cameras": [{"id": cid, "text": str(c)} for cid, c in rec.cameras.items()],
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def run_sfm(frames_src, work_dir, n_frames=None, camera_model="OPENCV", overlap=20, undistort=True):
    """Full Stage 1 into work_dir (which the caller has already emptied). Returns metrics."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    image_dir = work_dir / "images"
    database_path = work_dir / "database.db"
    if database_path.exists():
        raise RuntimeError(f"{database_path} already exists; COLMAP would append to it.")
    timings = {}

    names = prepare_frames(frames_src, image_dir, n_frames)
    print(f"Using {len(names)} frames | pycolmap {pycolmap.__version__} "
          f"| CUDA: {getattr(pycolmap, 'has_cuda', False)}")
    t = time.time(); extract(database_path, image_dir, camera_model)
    timings["extract"] = time.time() - t
    t = time.time(); match(database_path, overlap)
    timings["match"] = time.time() - t
    t = time.time(); maps = map_incremental(database_path, image_dir, work_dir / "sparse")
    timings["mapping"] = time.time() - t

    best_id, rec = pick_best(maps)
    text = summarize(maps, best_id, rec, names)
    print(text)
    (work_dir / "summary.txt").write_text(text + "\n\n" + rec.summary())

    t = time.time(); save_outputs(rec, image_dir, work_dir, undistort)
    timings["save_undistort"] = time.time() - t
    timings = {k: round(v, 1) for k, v in timings.items()}
    print("timings (s):", timings)
    return export_metrics(rec, maps, names, work_dir, timings,
                          {"n_frames": n_frames, "camera_model": camera_model, "overlap": overlap})


def run(ctx):
    """Pipeline entry point. ctx comes from run_control.execute."""
    s = ctx["settings"]
    m = run_sfm(ctx["inputs"]["frames"], ctx["out_dir"], n_frames=s["n_frames"],
                camera_model=s["camera_model"], overlap=s["overlap"], undistort=True)
    return {k: m[k] for k in ("registered", "total", "n_models", "points3D", "mean_reproj_px",
                              "has_cuda", "timings_s")}


def validate_output(out_dir, settings=None):
    """Problems with an SfM folder. Dense and splat only need undistorted/ (and settings.json)."""
    out_dir = Path(out_dir)
    problems = []
    und = out_dir / "undistorted"
    for f in ("cameras.bin", "images.bin", "points3D.bin"):
        if not (und / "sparse" / f).is_file():
            problems.append(f"undistorted/sparse/{f} is missing")
    if not list((und / "images").glob("*.jpg")):
        problems.append("undistorted/images/ has no images")
    return problems
