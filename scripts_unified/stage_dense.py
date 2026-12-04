"""Dense reconstruction: patch-match stereo + fusion (method of scripts/Andy_Scripts/Phase_2A_Poisson/dense_colab.ipynb).

Two backends with the same settings:
  "pycolmap" : pycolmap-cuda12 4.2.1 (Colab / Linux). This is the backend that has been used.
  "colmap"   : the official COLMAP 4.2.1 CUDA binary for Windows (COLMAP.bat). NOT TESTED:
               the option names below are checked against `COLMAP.bat <command> -h` at run time.
Neither backend runs without an NVIDIA GPU; pip pycolmap on Windows has no CUDA.

Input : SfM folder (uses sfm/undistorted/: images + PINHOLE sparse model)
Output: <out_dir>/fused.ply      dense points with normals and colours (input for a dense mesh)
        <out_dir>/workspace/     depth and normal maps (local only; deleted after a successful
                                 fusion when delete_workspace is True)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

WHERE_HELP = (
    "  local    : runs here with the COLMAP 4.2.1 CUDA build for Windows (not bundled; see\n"
    "             SETUP.md). Needs an NVIDIA GPU; time grows with image count and max_image_size.\n"
    "  external : the notebook stops after all other possible stages and lists the files to copy\n"
    "             to Colab (GPU runtime), where full_pipeline_colab.ipynb runs only this stage.")

FUSED = "fused.ply"


# --------------------------------------------------------------------------- workspace

def make_workspace(undistorted, dst):
    """Copy undistorted images + sparse model into a fresh workspace with empty stereo folders."""
    dst = Path(dst)
    shutil.copytree(undistorted, dst, dirs_exist_ok=True)
    for sub in ("depth_maps", "normal_maps", "consistency_graphs"):
        (dst / "stereo" / sub).mkdir(parents=True, exist_ok=True)
    n = len(list((dst / "images").glob("*.jpg")))
    import pycolmap
    reg = pycolmap.Reconstruction(str(dst / "sparse")).num_reg_images()
    if n != reg:
        raise RuntimeError(f"workspace has {n} images but the sparse model registers {reg}")
    return n


def timing_refs(image_dir, k=3):
    """k reference images spread evenly over the sequence (original: frames 0, 66, 133 of 200)."""
    names = sorted(p.name for p in Path(image_dir).glob("*.jpg"))
    return [names[round(i * len(names) / k)] for i in range(k)]


def write_timing_cfg(ws, refs):
    (Path(ws) / "stereo" / "patch-match.cfg").write_text(
        "".join(f"{r}\n__auto__, 20\n" for r in refs))


# --------------------------------------------------------------------------- pycolmap backend

def _pm_options(s, geom):
    import pycolmap
    o = pycolmap.PatchMatchOptions()
    o.max_image_size = s["max_image_size"]
    o.cache_size = s["cache_gb"]
    o.geom_consistency = geom
    return o


def pycolmap_patch_match(ws, s, geom):
    import pycolmap
    if not getattr(pycolmap, "has_cuda", False):
        raise RuntimeError("This pycolmap has no CUDA. Install pycolmap-cuda12 (Linux/Colab GPU).")
    pycolmap.patch_match_stereo(ws, options=_pm_options(s, geom))


def pycolmap_fuse(ws, out_ply, s):
    import pycolmap
    fo = pycolmap.StereoFusionOptions()
    fo.cache_size = s["cache_gb"]
    pycolmap.stereo_fusion(out_ply, ws, options=fo, output_type="ply",
                           input_type="geometric" if s["geom_consistency"] else "photometric")


# --------------------------------------------------------------------------- COLMAP binary backend (untested)

def find_colmap(colmap_exe=None):
    """COLMAP.bat (or colmap.exe) from the config path, else from PATH."""
    if colmap_exe:
        p = Path(colmap_exe)
        if p.is_dir():
            p = next((p / n for n in ("COLMAP.bat", "bin/colmap.exe") if (p / n).exists()), p)
        if not p.is_file():
            raise FileNotFoundError(f"colmap_exe not found: {colmap_exe}")
        return str(p)
    for name in ("COLMAP.bat", "colmap"):
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError("COLMAP not found. Set DENSE['colmap_exe'] to COLMAP.bat (see SETUP.md), "
                            "or set DENSE['where'] = 'external' to run dense on Colab.")


def _colmap(exe, *args, capture=False):
    cmd = [exe, *map(str, args)]
    r = subprocess.run(cmd, capture_output=capture, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"COLMAP failed ({r.returncode}): {' '.join(cmd)}\n"
                           + ((r.stdout or "") + (r.stderr or ""))[-2000:])
    return (r.stdout or "") + (r.stderr or "")


def check_colmap(exe):
    """Confirm the binary runs and accepts the options this stage passes. Returns the help text."""
    pm = _colmap(exe, "patch_match_stereo", "-h", capture=True)
    fu = _colmap(exe, "stereo_fusion", "-h", capture=True)
    needed = {"patch_match_stereo": (pm, ["--PatchMatchStereo.max_image_size",
                                          "--PatchMatchStereo.cache_size",
                                          "--PatchMatchStereo.geom_consistency"]),
              "stereo_fusion": (fu, ["--StereoFusion.cache_size", "--input_type",
                                     "--output_type"])}
    missing = [f"{cmd} {o}" for cmd, (text, opts) in needed.items() for o in opts if o not in text]
    if missing:
        raise RuntimeError("This COLMAP build does not list these options: " + ", ".join(missing)
                           + ". It may be a different version than 4.2.1.")
    return pm


def colmap_patch_match(exe, ws, s, geom):
    _colmap(exe, "patch_match_stereo", "--workspace_path", ws, "--workspace_format", "COLMAP",
            "--PatchMatchStereo.max_image_size", s["max_image_size"],
            "--PatchMatchStereo.cache_size", s["cache_gb"],
            "--PatchMatchStereo.geom_consistency", "true" if geom else "false")


def colmap_fuse(exe, ws, out_ply, s):
    _colmap(exe, "stereo_fusion", "--workspace_path", ws, "--workspace_format", "COLMAP",
            "--input_type", "geometric" if s["geom_consistency"] else "photometric",
            "--output_type", "PLY", "--output_path", out_ply,
            "--StereoFusion.cache_size", s["cache_gb"])


# --------------------------------------------------------------------------- stage

def ply_header(path):
    """(vertex count, property names) from a PLY header, without loading the points."""
    with open(path, "rb") as f:
        head = f.read(4096).split(b"end_header")[0].decode("ascii", "replace")
    count, props = 0, []
    for line in head.splitlines():
        parts = line.split()
        if parts[:2] == ["element", "vertex"]:
            count = int(parts[2])
        elif parts[:1] == ["property"]:
            props.append(parts[-1])
    return count, props


def run(ctx, backend, workspace_root=None):
    """backend: "pycolmap" or "colmap". workspace_root: where the depth maps are computed
    (default <out_dir>/workspace; Colab uses fast local disk instead of Drive)."""
    s, out = ctx["settings"], Path(ctx["out_dir"])
    und = Path(ctx["inputs"]["sfm"]) / "undistorted"
    ws = Path(workspace_root) / ctx["video"] if workspace_root else out / "workspace"
    test_ws = ws.parent / (ws.name + "_timing")
    exe = None
    if backend == "colmap":
        exe = find_colmap(s.get("colmap_exe"))
        check_colmap(exe)
        print("COLMAP:", exe)
        pm = lambda w, g: colmap_patch_match(exe, w, s, g)
        fuse = lambda w, o: colmap_fuse(exe, w, o, s)
    elif backend == "pycolmap":
        pm = lambda w, g: pycolmap_patch_match(w, s, g)
        fuse = lambda w, o: pycolmap_fuse(w, o, s)
    else:
        raise ValueError(backend)

    results = {"backend": backend}
    if s.get("timing_test", True):
        shutil.rmtree(test_ws, ignore_errors=True)
        n = make_workspace(und, test_ws)
        refs = timing_refs(test_ws / "images")
        write_timing_cfg(test_ws, refs)
        t = time.time()
        pm(test_ws, False)
        per = (time.time() - t) / len(refs)
        passes = 2 if s["geom_consistency"] else 1
        est = per * n * passes / 3600
        print(f"timing test: {per:.0f} s per image, one pass | rough full run: {est:.1f} h")
        results["timing_s_per_image"] = round(per, 1)
        shutil.rmtree(test_ws, ignore_errors=True)

    shutil.rmtree(ws, ignore_errors=True)
    n = make_workspace(und, ws)
    t = time.time()
    pm(ws, s["geom_consistency"])
    results["patch_match_s"] = round(time.time() - t, 1)
    t = time.time()
    fused = out / FUSED
    fuse(ws, fused)
    results["fusion_s"] = round(time.time() - t, 1)

    count, props = ply_header(fused)
    if count == 0:
        raise RuntimeError("fusion produced no points")
    print(f"fused.ply: {count:,} points, {fused.stat().st_size / 1e6:.0f} MB, fields {props}")
    results.update(images=n, points=count)

    if s.get("delete_workspace", True):
        shutil.rmtree(ws, ignore_errors=True)
        results["workspace"] = "deleted after fusion"
    else:
        results["workspace"] = str(ws)
    return results


def validate_output(out_dir, settings=None):
    """Problems with a returned dense folder."""
    p = Path(out_dir) / FUSED
    if not p.is_file():
        return [f"{FUSED} is missing"]
    try:
        count, props = ply_header(p)
    except OSError as e:
        return [f"cannot read {FUSED}: {e}"]
    problems = []
    if count == 0:
        problems.append(f"{FUSED} has no points")
    if not {"nx", "ny", "nz"} <= set(props):
        problems.append(f"{FUSED} has no normals (the dense mesh needs them)")
    return problems


def take_files(inputs):
    """What an external dense run needs from this machine."""
    sfm = Path(inputs["sfm"])
    return [sfm / "undistorted", sfm / "settings.json"]
