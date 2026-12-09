"""Make slide GIFs comparing the original frames with 3D Gaussian Splat renders.

Runs: locally (NVIDIA GPU; MSDS688_splat env: torch 2.4.1+cu124, gsplat 1.5.3, pycolmap 4.2.1, Pillow).
Input : data_unified/<video>/splat/ckpt.pt
        data_unified/<video>/sfm/undistorted/images/*.jpg and sparse/ (the PINHOLE cameras the splat was trained on)
Output: data_unified/<video>/gif/original.gif      undistorted video frames
        data_unified/<video>/gif/splat.gif         splat rendered from the same camera poses
        data_unified/<video>/gif/side_by_side.gif  both in one GIF (always in sync)
The two single GIFs have the same frame count, size and timing.

Usage (from the project root):
    python scripts_unified/make_gifs.py --video IMG_9205
    python scripts_unified/make_gifs.py --video IMG_9207 --step 2 --fps 10 --width 360
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pycolmap
import torch
from PIL import Image, ImageDraw, ImageFont
from gsplat.rendering import rasterization

ROOT = Path(__file__).resolve().parents[1]
DEV = "cuda"


def load_gaussians(ckpt_path):
    """Activated Gaussians + the training config stored in the stage 2B checkpoint."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg, s = ck["cfg"], ck["splats"]
    del ck  # drop optimiser state (most of the file)
    g = dict(means=s["means"], quats=s["quats"], scales=torch.exp(s["scales"]),
             opacities=torch.sigmoid(s["opacities"]), colors=torch.cat([s["sh0"], s["shN"]], 1))
    return {k: v.to(DEV) for k, v in g.items()}, cfg


def load_cameras(undistorted_dir, factor):
    """Views sorted by image name (same order as stage2b_splat.load_scene), at training resolution."""
    rec = pycolmap.Reconstruction(str(undistorted_dir / "sparse"))
    views = []
    for im in sorted(rec.images.values(), key=lambda i: i.name):
        cam = rec.cameras[im.camera_id]
        if cam.model.name != "PINHOLE":
            raise RuntimeError(f"expected PINHOLE cameras, got {cam.model.name}")
        w, h = cam.width // factor, cam.height // factor
        K = np.array(cam.calibration_matrix(), dtype=np.float32)
        K[0] *= w / cam.width
        K[1] *= h / cam.height
        pose = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3] = pose.matrix()
        views.append(dict(name=im.name, K=K, w2c=w2c, w=w, h=h))
    return views


@torch.no_grad()
def render(g, view, sh_degree, bg):
    img, _, _ = rasterization(
        g["means"], g["quats"], g["scales"], g["opacities"], g["colors"],
        torch.from_numpy(view["w2c"])[None].to(DEV), torch.from_numpy(view["K"])[None].to(DEV),
        view["w"], view["h"], sh_degree=sh_degree, packed=False, backgrounds=bg[None])
    return Image.fromarray((img[0].clamp(0, 1) * 255).round().byte().cpu().numpy())


def label(im, text, size):
    """White text on a dark box in the top-left corner."""
    if not text:
        return im
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=size)
    x0, y0, x1, y1 = d.textbbox((8, 8), text, font=font)
    d.rectangle((x0 - 4, y0 - 4, x1 + 4, y1 + 4), fill=(0, 0, 0))
    d.text((8, 8), text, fill=(255, 255, 255), font=font)
    return im


def save_gif(frames, path, fps):
    pal = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=256) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=int(round(1000 / fps)),
                loop=0, optimize=True)
    print(f"{path}  {len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True, help="e.g. IMG_9205")
    p.add_argument("--run", default=None, help="run label under runs/ (default: unlabelled run)")
    p.add_argument("--start", type=int, default=0, help="first view index (0-199)")
    p.add_argument("--end", type=int, default=None, help="last view index, exclusive")
    p.add_argument("--step", type=int, default=2, help="use every n-th view")
    p.add_argument("--fps", type=float, default=10)
    p.add_argument("--width", type=int, default=360, help="output width of each panel (px)")
    p.add_argument("--labels", action="store_true", help="draw 'Original' / '3D Gaussian Splat' labels")
    p.add_argument("--mark_heldout", action="store_true",
                   help="tag frames that were held out of training (every test_every-th view)")
    a = p.parse_args()

    vdir = ROOT / "data_unified" / a.video
    base = vdir / "runs" / a.run if a.run else vdir
    splat_dir, und = base / "splat", base / "sfm" / "undistorted"
    if a.run and not und.is_dir():  # a splat-only run reads the default SfM folder
        und = vdir / "sfm" / "undistorted"
    out_dir = base / "gif"
    out_dir.mkdir(parents=True, exist_ok=True)

    g, cfg = load_gaussians(splat_dir / "ckpt.pt")
    views = load_cameras(und, cfg["factor"])
    bg = torch.ones(3, device=DEV) if cfg["bg"] == "white" else torch.zeros(3, device=DEV)
    idx = list(range(len(views)))[a.start:a.end:a.step]
    print(f"{a.video}: {len(g['means']):,} Gaussians, rendering {len(idx)} of {len(views)} views "
          f"at {views[0]['w']}x{views[0]['h']}, output width {a.width}")

    W = a.width
    H = int(round(views[0]["h"] * W / views[0]["w"])) // 2 * 2
    fsize = max(12, W // 20)
    orig, spl, both = [], [], []
    for n, i in enumerate(idx):
        v = views[i]
        held = a.mark_heldout and i % cfg["test_every"] == 0
        gt = Image.open(und / "images" / v["name"]).convert("RGB").resize((W, H), Image.LANCZOS)
        sp = render(g, v, cfg["sh_degree"], bg).resize((W, H), Image.LANCZOS)
        gt = label(gt, "Original video" if a.labels else "", fsize)
        sp = label(sp, ("3D Gaussian Splat" if a.labels else "") + (" (held-out view)" if held else ""), fsize)
        orig.append(gt)
        spl.append(sp)
        sbs = Image.new("RGB", (2 * W + 8, H), (255, 255, 255))
        sbs.paste(gt, (0, 0))
        sbs.paste(sp, (W + 8, 0))
        both.append(sbs)
        if n % 20 == 0:
            print(f"  {n + 1}/{len(idx)}  {v['name']}")

#    save_gif(orig, out_dir / "original.gif", a.fps)
#    save_gif(spl, out_dir / "splat.gif", a.fps)
    save_gif(both, out_dir / "side_by_side.gif", a.fps)


if __name__ == "__main__":
    main()