"""Stage 2B: 3D Gaussian Splatting with gsplat 1.5.3 (method of scripts/Andy_Scripts/Phase_2B_gsplat/gsplat_local.ipynb / gsplat_colab.ipynb).

Training: SfM points initialise the Gaussians; gsplat DefaultStrategy densifies and prunes;
loss = (1 - ssim_lambda) * L1 + ssim_lambda * (1 - SSIM); SH degree rises by one every 1000 steps
up to 3; the means learning rate decays to 1% over training. Includes the v1.5.3 opacity-reset
workaround. Every `test_every`-th image (by name) is held out and scored at the end.

Input : SfM folder (uses sfm/undistorted/: images + PINHOLE model)
Output: <out_dir>/ckpt.pt          resumable checkpoint (splats, optimisers, RNG state, log)
        <out_dir>/config.json      training settings, versions, GPU, strategy, scene scale
        <out_dir>/log.json         loss, number of Gaussians, peak GPU memory, time (every 100 steps)
        <out_dir>/splat.ply        exported Gaussians (open in an external splat viewer)
        <out_dir>/eval/metrics.json, eval/gt/*.png, eval/splat/*.png   held-out evaluation
Needs an NVIDIA GPU with CUDA torch + gsplat.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

DEV = "cuda"
SH_DEGREE = 3
C0 = 0.28209479177387814

WHERE_HELP = (
    "  local    : trains here on this NVIDIA GPU (torch 2.4.1+cu124 and gsplat 1.5.3; see\n"
    "             SETUP.md). The full 30k-step run took hours on an 8 GB RTX 3070 laptop GPU;\n"
    "             lower SPLAT['factor'] if GPU memory runs out.\n"
    "  external : the notebook stops after all other possible stages and lists the files to copy\n"
    "             to Colab (GPU runtime), where full_pipeline_colab.ipynb runs only this stage.")


def load_scene(data_dir, factor=2, test_every=8):
    import cv2
    import pycolmap
    import torch
    rec = pycolmap.Reconstruction(f"{data_dir}/sparse")
    views = []
    for im in sorted(rec.images.values(), key=lambda i: i.name):
        cam = rec.cameras[im.camera_id]
        if cam.model.name != "PINHOLE":
            raise RuntimeError(f"expected undistorted PINHOLE cameras, got {cam.model.name}")
        bgr = cv2.imread(f"{data_dir}/images/{im.name}")
        if bgr is None or bgr.shape[:2] != (cam.height, cam.width):
            raise RuntimeError(f"image missing or wrong size: {im.name}")
        w, h = cam.width // factor, cam.height // factor
        rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        K = np.array(cam.calibration_matrix(), dtype=np.float32)
        K[0] *= w / cam.width
        K[1] *= h / cam.height
        pose = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3] = pose.matrix()
        views.append(dict(name=im.name, image=torch.from_numpy(rgb.copy()),
                          K=torch.from_numpy(K), w2c=torch.from_numpy(w2c), w=w, h=h))
    train = [v for i, v in enumerate(views) if i % test_every != 0]
    test = [v for i, v in enumerate(views) if i % test_every == 0]
    centers = np.stack([np.linalg.inv(v["w2c"].numpy())[:3, 3] for v in views])
    scene_scale = float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1)
    pts = list(rec.points3D.values())
    xyz = np.array([p.xyz for p in pts], dtype=np.float32)
    rgb = np.array([p.color for p in pts], dtype=np.float32) / 255.0
    print(f"{len(train)} train, {len(test)} test, {len(xyz)} points, scene_scale {scene_scale:.3f}")
    return train, test, xyz, rgb, scene_scale


def init_params(xyz, rgb):
    import torch
    from sklearn.neighbors import NearestNeighbors
    d, _ = NearestNeighbors(n_neighbors=4).fit(xyz).kneighbors(xyz)
    dist = np.sqrt((d[:, 1:] ** 2).mean(1)).clip(1e-7)
    n = len(xyz)
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1
    tensors = dict(
        means=torch.from_numpy(xyz),
        scales=torch.log(torch.from_numpy(dist).float())[:, None].repeat(1, 3),
        quats=quats,
        opacities=torch.logit(torch.full((n,), 0.1)),
        sh0=((torch.from_numpy(rgb) - 0.5) / C0)[:, None, :],
        shN=torch.zeros(n, (SH_DEGREE + 1) ** 2 - 1, 3))
    return torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(DEV)) for k, v in tensors.items()})


def make_optimizers(splats, scene_scale):
    import torch
    lrs = dict(means=1.6e-4 * scene_scale, scales=5e-3, quats=1e-3,
               opacities=5e-2, sh0=2.5e-3, shN=2.5e-3 / 20)
    return {k: torch.optim.Adam([splats[k]], lr=lr, eps=1e-15) for k, lr in lrs.items()}


def background(mode, training):
    import torch
    if mode == "white":
        return torch.ones(3, device=DEV)
    if mode == "random" and training:
        return torch.rand(3, device=DEV)
    return torch.zeros(3, device=DEV)


def render(splats, view, sh_degree, bg, packed=False):
    import torch
    from gsplat.rendering import rasterization
    img, _, info = rasterization(
        splats["means"], splats["quats"], torch.exp(splats["scales"]),
        torch.sigmoid(splats["opacities"]),
        torch.cat([splats["sh0"], splats["shN"]], 1),
        view["w2c"][None].to(DEV), view["K"][None].to(DEV), view["w"], view["h"],
        sh_degree=sh_degree, packed=packed, backgrounds=bg[None])
    return img, info   # img: [1, H, W, 3]


def _train_cfg(s):
    return dict(max_steps=s["max_steps"], factor=s["factor"], bg=s["bg"],
                ssim_lambda=s["ssim_lambda"], seed=s["seed"], sh_degree=SH_DEGREE,
                test_every=s["test_every"])


def train(data_dir, out_dir, s, tmp_dir=None):
    """Train (or resume from out_dir/ckpt.pt). tmp_dir: where checkpoints are first written
    (Colab: local disk, then copied to Drive); default out_dir."""
    import gsplat
    import pycolmap
    import torch
    from gsplat.strategy import DefaultStrategy
    from gsplat.strategy.ops import reset_opa
    from torchmetrics.functional.image import structural_similarity_index_measure as ssim_fn

    cfg = _train_cfg(s)
    max_steps, ssim_lambda, packed = cfg["max_steps"], cfg["ssim_lambda"], s.get("packed", False)
    out_dir = str(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    train_views, _, xyz, rgb, scene_scale = load_scene(data_dir, cfg["factor"], cfg["test_every"])

    ck_path = f"{out_dir}/ckpt.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False) if os.path.exists(ck_path) else None
    if ck:
        if ck["cfg"] != cfg:
            raise RuntimeError(f"Settings differ from the checkpoint ({ck['cfg']}); "
                               "choose 'overwrite' or 'new_run' instead of resuming.")
        splats = torch.nn.ParameterDict(
            {k: torch.nn.Parameter(v.to(DEV)) for k, v in ck["splats"].items()})
    else:
        splats = init_params(xyz, rgb)

    opts = make_optimizers(splats, scene_scale)
    sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1 / max_steps))
    strategy = DefaultStrategy()
    strategy.check_sanity(splats, opts)
    state = strategy.initialize_state(scene_scale=scene_scale)
    start, log = 0, []
    if ck:
        for k in opts:
            opts[k].load_state_dict(ck["opts"][k])
        sched.load_state_dict(ck["sched"])
        state = {k: v.to(DEV) if torch.is_tensor(v) else v for k, v in ck["state"].items()}
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
        start, log = ck["step"] + 1, ck["log"]
        print("Resuming at step", start)
        del ck

    with open(f"{out_dir}/config.json", "w") as f:
        json.dump({**cfg, "packed": packed, "gsplat": gsplat.__version__,
                   "torch": torch.__version__, "pycolmap": pycolmap.__version__,
                   "gpu": torch.cuda.get_device_name(0), "strategy": vars(strategy),
                   "scene_scale": scene_scale}, f, indent=2)

    tmp = Path(tmp_dir or out_dir) / "ckpt.pt.tmp"
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for step in range(start, max_steps):
        view = train_views[rng.integers(len(train_views))]
        gt = view["image"].to(DEV).float()[None] / 255.0
        img, info = render(splats, view, min(step // 1000, SH_DEGREE),
                           background(cfg["bg"], True), packed)
        strategy.step_pre_backward(splats, opts, state, step, info)
        l1 = (img - gt).abs().mean()
        ssim = ssim_fn(img.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2), data_range=1.0)
        loss = (1 - ssim_lambda) * l1 + ssim_lambda * (1 - ssim)
        loss.backward()
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        strategy.step_post_backward(splats, opts, state, step, info, packed=packed)
        # v1.5.3 bug workaround: its own periodic opacity reset never fires
        if 0 < step < strategy.refine_stop_iter and step % strategy.reset_every == 0:
            reset_opa(params=splats, optimizers=opts, state=state, value=strategy.prune_opa * 2.0)

        if step % 100 == 0 or step == max_steps - 1:
            row = dict(step=step, loss=loss.item(), n=len(splats["means"]),
                       peak_gb=torch.cuda.max_memory_allocated() / 1e9, sec=time.time() - t0)
            log.append(row)
            print({k: round(v, 4) for k, v in row.items()})

        if (step + 1) % s["ckpt_every"] == 0 or step == max_steps - 1:
            torch.save(dict(
                step=step, cfg=cfg, log=log,
                splats={k: v.detach().cpu() for k, v in splats.items()},
                opts={k: o.state_dict() for k, o in opts.items()},
                sched=sched.state_dict(), state=state,
                rng=rng.bit_generator.state, torch_rng=torch.get_rng_state()), tmp)
            final_tmp = Path(ck_path + ".tmp")
            if tmp != final_tmp:                      # Colab: copy from local disk to Drive
                shutil.copy(tmp, final_tmp)
            os.replace(final_tmp, ck_path)            # never leaves a half-written ckpt.pt
            with open(f"{out_dir}/log.json", "w") as f:
                json.dump(log, f)
            print(f"checkpoint at step {step}: {os.path.getsize(ck_path) / 1e9:.2f} GB")
    if tmp.exists():
        tmp.unlink()
    return log


def export_and_evaluate(data_dir, out_dir):
    """splat.ply + held-out metrics (PSNR, SSIM, LPIPS-alex) and GT/render PNGs."""
    import cv2
    import gsplat
    import torch
    import torchmetrics
    from gsplat import export_splats
    from torchmetrics.functional.image import structural_similarity_index_measure as ssim_fn
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    out_dir = str(out_dir)
    ck = torch.load(f"{out_dir}/ckpt.pt", map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    splats = {k: v.to(DEV) for k, v in ck["splats"].items()}
    del ck
    export_splats(**{k: splats[k] for k in ["means", "scales", "quats", "opacities", "sh0", "shN"]},
                  format="ply", save_to=f"{out_dir}/splat.ply")

    train_views, test_views, *_ = load_scene(data_dir, cfg["factor"], cfg["test_every"])
    n_views = len(train_views) + len(test_views)
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(DEV)
    os.makedirs(f"{out_dir}/eval/gt", exist_ok=True)
    os.makedirs(f"{out_dir}/eval/splat", exist_ok=True)
    rows = []
    with torch.no_grad():
        for v in test_views:
            img, _ = render(splats, v, SH_DEGREE, background(cfg["bg"], False))
            pred = img.clamp(0, 1).permute(0, 3, 1, 2)
            gt = v["image"].to(DEV).float().permute(2, 0, 1)[None] / 255.0
            rows.append(dict(name=v["name"],
                             psnr=(-10 * torch.log10(((pred - gt) ** 2).mean())).item(),
                             ssim=ssim_fn(pred, gt, data_range=1.0).item(),
                             lpips=lpips(pred, gt).item()))
            lpips.reset()
            for tag, t in [("gt", gt), ("splat", pred)]:
                a = (t[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                cv2.imwrite(f"{out_dir}/eval/{tag}/{Path(v['name']).stem}.png",
                            cv2.cvtColor(a, cv2.COLOR_RGB2BGR))

    mean = {k: float(np.mean([r[k] for r in rows])) for k in ["psnr", "ssim", "lpips"]}
    with open(f"{out_dir}/eval/metrics.json", "w") as f:
        json.dump(dict(mean=mean, per_view=rows, config=cfg, num_gaussians=len(splats["means"]),
                       lpips_net="alex", gsplat=gsplat.__version__, torch=torch.__version__,
                       torchmetrics=torchmetrics.__version__,
                       note=f"Camera poses were solved using all {n_views} frames, "
                            "including held-out views."), f, indent=2)
    print(mean, len(rows), "test views")
    return dict(mean=mean, test_views=len(rows), num_gaussians=len(splats["means"]))


def run(ctx, data_copy_root=None, tmp_dir=None):
    """Pipeline entry point. data_copy_root: copy undistorted/ there first (Colab: fast local
    disk instead of Drive). tmp_dir: where checkpoints are written before being moved."""
    s, out = ctx["settings"], Path(ctx["out_dir"])
    data = Path(ctx["inputs"]["sfm"]) / "undistorted"
    if data_copy_root:
        local = Path(data_copy_root) / ctx["video"]
        shutil.copytree(data, local, dirs_exist_ok=True)
        data = local
    log = train(data, out, s, tmp_dir)
    ev = export_and_evaluate(data, out)
    last = log[-1] if log else {}
    return {"steps": s["max_steps"], "final_loss": last.get("loss"), "peak_gb": last.get("peak_gb"),
            "train_sec_this_session": last.get("sec"), **ev}


def has_checkpoint(out_dir):
    """True if an interrupted training run can be resumed from this folder."""
    return (Path(out_dir) / "ckpt.pt").is_file()


def validate_output(out_dir, settings=None):
    out_dir = Path(out_dir)
    problems = [f"{n} is missing" for n in ("ckpt.pt", "config.json", "log.json", "splat.ply",
                                            "eval/metrics.json") if not (out_dir / n).is_file()]
    if not problems and settings is not None:
        cfg = json.loads((out_dir / "config.json").read_text())
        want = _train_cfg(settings)
        diff = {k: (cfg.get(k), v) for k, v in want.items() if cfg.get(k) != v}
        if diff:
            problems.append(f"config.json differs from the requested settings: {diff}")
    return problems


def take_files(inputs):
    sfm = Path(inputs["sfm"])
    return [sfm / "undistorted", sfm / "settings.json"]
