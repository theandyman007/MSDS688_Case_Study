"""Environment and dependency checks. Each check stops early with a clear message.

Inputs: none (inspects the running Python, installed packages, GPU).
Outputs: none (prints reports; returns version dicts that are saved in settings.json records).
"""
from __future__ import annotations

import importlib.metadata as md
import platform
import shutil
import subprocess
import sys

from run_control import PipelineStop, ask

# Versions of the tested local setup (Windows, Python 3.10, NVIDIA GPU). See SETUP.md.
# Packages marked None have no pin (any version is accepted).
LOCAL_PINS = {
    "numpy": "2.2.6",
    "opencv-python": "5.1.0.95",
    "pycolmap": "4.2.1",
    "open3d": "0.20.0",
    "plotly": "7.2.0",
    "torch": "2.4.1+cu124",
    "torchvision": "0.19.1+cu124",
    "gsplat": "1.5.3+pt24cu124",
    "torchmetrics": "1.9.0",
    "scikit-learn": "1.7.2",
    "matplotlib": "3.10.9",
    "pandas": "2.3.3",
    "ipywidgets": "8.1.9",
    "pillow": "12.3.0",
}
LOCAL_PYTHON = (3, 10)

# Colab: torch and numpy come with the runtime and are not pinned; the rest match local.
COLAB_PINS = {
    "pycolmap": "4.2.1",          # or pycolmap-cuda12 4.2.1 (same import name)
    "open3d": "0.20.0",
    "gsplat": "1.5.3",
    "torchmetrics": "1.9.0",
}

# Packages each stage needs (distribution names).
STAGE_PACKAGES = {
    "frames": ["opencv-python", "numpy"],
    "sfm": ["pycolmap", "numpy"],
    "dense": ["pycolmap", "numpy"],
    "mesh": ["open3d", "pycolmap", "numpy"],
    "mesh_previews": ["plotly"],
    "splat": ["torch", "gsplat", "torchmetrics", "scikit-learn", "opencv-python", "pycolmap",
              "numpy"],
}
# Distributions that can stand in for another (same import name).
ALTERNATIVES = {"pycolmap": ["pycolmap", "pycolmap-cuda12"],
                "opencv-python": ["opencv-python", "opencv-python-headless",
                                  "opencv-contrib-python"]}


def installed_version(dist):
    """(distribution actually found, version) or (None, None)."""
    for name in ALTERNATIVES.get(dist, [dist]):
        try:
            return name, md.version(name)
        except md.PackageNotFoundError:
            continue
    return None, None


def confirm_environment(preset="ask"):
    """Show which Python this notebook runs in and ask the user to confirm it.

    preset: "ask" prompts; "current" accepts it; a path must equal the running interpreter.
    """
    print(f"Python      {platform.python_version()}  ({sys.executable})")
    print(f"Platform    {platform.platform()}")
    if preset not in ("ask", "current"):
        if str(preset).lower().rstrip("\\/") != sys.executable.lower().rstrip("\\/"):
            raise PipelineStop(
                f"ENVIRONMENT is set to {preset}\nbut this notebook runs in {sys.executable}.\n"
                "A notebook cannot switch its own kernel: select the right kernel "
                "(VS Code: top-right kernel picker) and run again.")
        print("Environment matches the config cell.")
        return sys.executable
    answer = ask("Is this the Python environment you want to use for the pipeline?",
                 {"yes": "continue with it",
                  "no": "stop, so you can pick another kernel (top-right in VS Code)"},
                 "yes" if preset == "current" else "ask")
    if answer == "no":
        raise PipelineStop("Select the kernel you want (VS Code: kernel picker, top right), "
                           "then run the notebook again. To install packages into it, "
                           "uncomment the install cell at the top.")
    if sys.version_info[:2] != LOCAL_PYTHON:
        print(f"WARNING: the tested setup uses Python {'.'.join(map(str, LOCAL_PYTHON))}; "
              f"this is {platform.python_version()}. The gsplat wheel in SETUP.md needs 3.10.")
    return sys.executable


def check_packages(stages, pins, strict_missing=True):
    """Report installed versions for the packages these stages need.

    Missing package -> stop. Version different from the pin -> warning (results may differ).
    """
    needed = []
    for s in stages:
        for p in STAGE_PACKAGES.get(s, []):
            if p not in needed:
                needed.append(p)
    missing, differ = [], []
    if not needed:
        print("No stages run on this machine in this session; no packages to check.")
        return {}
    print(f"{'package':16s} {'installed':22s} pinned")
    for p in needed:
        found, ver = installed_version(p)
        pin = pins.get(p)
        shown = f"{ver} ({found})" if found and found != p else (ver or "MISSING")
        print(f"{p:16s} {shown:22s} {pin or '-'}")
        if ver is None:
            missing.append(p)
        elif pin and ver != pin and not ("+" not in pin and ver.split("+")[0] == pin):
            differ.append(f"{p} {ver} (tested: {pin})")
    if differ:
        print("WARNING: versions differ from the tested setup: " + "; ".join(differ))
    if missing and strict_missing:
        raise PipelineStop(f"Missing packages for the enabled stages: {', '.join(missing)}.\n"
                           "Uncomment and run the install cell at the top of the notebook "
                           "(see SETUP.md), restart the kernel, then run again.")
    return {p: installed_version(p)[1] for p in needed}


def nvidia_smi():
    """GPU name, driver and memory from nvidia-smi, or None if there is no NVIDIA driver."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,driver_version,memory.total,memory.used",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    rows = []
    for line in out.stdout.strip().splitlines():
        name, driver, total, used = [x.strip() for x in line.split(",")]
        rows.append(dict(name=name, driver=driver, total_mb=int(total), used_mb=int(used)))
    return rows or None


def require_gpu(purpose):
    """Stop unless an NVIDIA GPU is visible. Returns the nvidia-smi rows."""
    gpus = nvidia_smi()
    if not gpus:
        raise PipelineStop(f"{purpose} needs an NVIDIA GPU with a working driver, and "
                           "nvidia-smi was not found or reported no GPU.\n"
                           "Hand this stage off instead (set its 'where' to 'external').")
    for g in gpus:
        print(f"GPU {g['name']} | driver {g['driver']} | "
              f"{g['used_mb']} of {g['total_mb']} MB in use")
    return gpus


def check_torch_cuda():
    """Stop unless torch can use CUDA. Returns (device name, free GB, total GB)."""
    try:
        import torch
    except ImportError:
        raise PipelineStop("torch is not installed (needed for splat training).") from None
    print(f"torch {torch.__version__} | built for CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        raise PipelineStop("torch cannot see a CUDA GPU. This torch build may be CPU-only "
                           f"({torch.__version__}), or the driver is too old for CUDA "
                           f"{torch.version.cuda}. See SETUP.md.")
    free, total = torch.cuda.mem_get_info()
    name = torch.cuda.get_device_name(0)
    print(f"{name} | free {free / 1e9:.1f} of {total / 1e9:.1f} GB")
    return name, free / 1e9, total / 1e9


def gsplat_smoke_test():
    """One forward and backward pass through gsplat's compiled CUDA code (from gsplat_local)."""
    import torch
    from gsplat.rendering import rasterization
    n = 100
    means = (torch.rand(n, 3, device="cuda")
             + torch.tensor([-0.5, -0.5, 2.0], device="cuda")).requires_grad_()
    K = torch.tensor([[100., 0, 64], [0, 100., 64], [0, 0, 1]], device="cuda")
    img, _, _ = rasterization(
        means, torch.rand(n, 4, device="cuda"), torch.full((n, 3), 0.05, device="cuda"),
        torch.full((n,), 0.5, device="cuda"), torch.rand(n, 3, device="cuda"),
        torch.eye(4, device="cuda")[None], K[None], 128, 128, packed=False)
    img.mean().backward()
    if not (img.max() > 0 and torch.isfinite(means.grad).all()):
        raise PipelineStop("gsplat loaded but its test render failed. See SETUP.md.")
    print("gsplat GPU render OK")


def gsplat_wheel_tag():
    """Wheel folder name for the running torch / CUDA / Python / GPU (a wheel only fits these)."""
    import torch
    major, minor = torch.cuda.get_device_capability(0)
    return (f"gsplat1.5.3_torch{torch.__version__.split('+')[0]}_cu{torch.version.cuda.replace('.', '')}"
            f"_py{sys.version_info.major}{sys.version_info.minor}_sm{major}{minor}")


def ensure_gsplat_colab(root, legacy_dirs=()):
    """Colab: install gsplat 1.5.3 from a saved wheel that matches this runtime, else build one
    (method of scripts/Andy_Scripts/Phase_2B_gsplat/gsplat_colab.ipynb, Block 2) and save it.

    Wheels are kept in <root>/data_unified/_colab_wheels/<tag>/. legacy_dirs: other folders to
    search (only a folder whose name contains this runtime's torch/CUDA/Python/GPU values is used).
    """
    import glob
    import os
    import re
    from pathlib import Path
    import torch

    if not torch.cuda.is_available():
        raise PipelineStop("gsplat needs a GPU runtime (Runtime > Change runtime type > GPU).")
    found, ver = installed_version("gsplat")
    if ver and ver.startswith("1.5.3"):
        print("gsplat", ver, "already installed")
        return
    tag = gsplat_wheel_tag()
    store = Path(root) / "data_unified" / "_colab_wheels" / tag
    wheels = sorted(glob.glob(str(store / "gsplat-*.whl")))
    t, cu, py, sm = (torch.__version__.split("+")[0], torch.version.cuda.replace(".", ""),
                     f"{sys.version_info.major}{sys.version_info.minor}", tag.split("_sm")[-1])
    for d in legacy_dirs:
        for w in sorted(glob.glob(str(Path(d) / "*" / "gsplat-*.whl"))):
            name = Path(w).parent.name
            if all(x in name for x in (f"torch{t}", f"cu{cu}", f"py{py}", f"sm{sm}")):
                wheels.append(w)
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    subprocess.run(pip + ["ninja", "jaxtyping", "rich", "torchmetrics==1.9.0"], check=True)
    if wheels:
        print("Using saved wheel:", wheels[0])
    else:
        print(f"No saved gsplat wheel for {tag}; building one (this takes a while)...")
        src, out = Path("/content/gsplat_src"), Path("/content/wheels")
        shutil.rmtree(src, ignore_errors=True)
        shutil.rmtree(out, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", "--branch", "v1.5.3", "--recursive",
                        "https://github.com/nerfstudio-project/gsplat.git", str(src)], check=True)
        # Patches from the working Colab build: C++20 for nvcc (newer torch headers need it)
        # and fewer parallel compile jobs (Colab runs out of memory otherwise).
        setup = src / "setup.py"
        text = setup.read_text()
        for old, new in [('"-std=c++17"', '"-std=c++20"'),
                         ('os.environ["MAX_JOBS"] = "10"', 'os.environ["MAX_JOBS"] = "2"')]:
            if old not in text:
                raise PipelineStop(f"gsplat setup.py no longer contains {old}; the build patch "
                                   "needs updating (see SETUP.md).")
            text = text.replace(old, new)
        setup.write_text(text)
        env = dict(os.environ, TORCH_CUDA_ARCH_LIST=f"{sm[:-1]}.{sm[-1]}")
        log = Path("/content/gsplat_build.log")
        with open(log, "w") as f:
            r = subprocess.run([sys.executable, "-m", "pip", "wheel", "-v", "--no-deps",
                                "--no-build-isolation", "-w", str(out), str(src)],
                               stdout=f, stderr=subprocess.STDOUT, env=env)
        built = sorted(glob.glob(str(out / "gsplat-*.whl")))
        if r.returncode != 0 or not built:
            seen = []
            for line in open(log, errors="replace"):
                if re.search(r"error[ :(#]", line) and line not in seen:
                    seen.append(line)
            raise PipelineStop("gsplat build failed. First distinct errors:\n"
                               + "".join(l[:300] for l in seen[:15]) + f"\nFull log: {log}")
        store.mkdir(parents=True, exist_ok=True)
        shutil.copy(built[0], store)
        wheels = [str(store / Path(built[0]).name)]
        print("Built and saved:", wheels[0])
    subprocess.run(pip + ["--no-deps", "--force-reinstall", wheels[0]], check=True)


def versions():
    """Versions saved in every settings.json record."""
    out = {"python": platform.python_version()}
    for p in ["numpy", "opencv-python", "pycolmap", "open3d", "torch", "gsplat", "torchmetrics"]:
        found, ver = installed_version(p)
        if ver:
            out[found] = ver
    try:
        import pycolmap
        out["pycolmap_has_cuda"] = bool(getattr(pycolmap, "has_cuda", False))
    except ImportError:
        pass
    return out
