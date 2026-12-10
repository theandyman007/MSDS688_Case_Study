# Making the splat-vs-video GIFs

A walkthrough of `scripts_unified/make_gifs.py`: how it turns a trained splat into a GIF that plays
the real frames next to renders of the 3D model from the same camera positions, and how to choose
its settings and use the result.

**Runs:** locally, in the pipeline's environment, on an NVIDIA GPU (torch with CUDA, gsplat 1.5.3,
pycolmap 4.2.1, Pillow). Nothing moves to or from Colab.

**Before this:** [00_overview.md](full_pipeline/00_overview.md) (the pipeline);
[knowledge.md](knowledge.md) §2–4 (K, undistortion, pose); [gaussians.md](gaussians.md) (what's
rendered and how); [evaluation.md](evaluation.md) §1 (held-out views).

**Paths** are relative to the project root (the folder that contains `scripts_unified/`).
**Reference runs** are the four videos the pipeline was developed on; their numbers are examples.

---

## Contents

1. [The big idea](#1-the-big-idea)
2. [Where the inputs come from](#2-where-the-inputs-come-from)
3. [Script walkthrough](#3-script-walkthrough)
4. [The output files](#4-the-output-files)
5. [How GIFs work](#5-how-gifs-work)
6. [Choosing start, end, step and fps](#6-choosing-start-end-step-and-fps)
7. [Putting the GIFs in PowerPoint](#7-putting-the-gifs-in-powerpoint)
8. [Limitations and caveats](#8-limitations-and-caveats)
9. [Explain it back](#9-explain-it-back)
10. [Quick reference](#10-quick-reference)

---

## Exercise setup

Run once per session (the same block as in [knowledge.md](knowledge.md#exercise-setup)):

```python
from pathlib import Path
ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "scripts_unified").is_dir())
DATA = ROOT / "data_unified"
VIDEOS = sorted(p.name for p in DATA.iterdir()
                if p.is_dir() and not p.name.startswith("_")) if DATA.is_dir() else []
VIDEO = VIDEOS[0] if VIDEOS else None
print("project root:", ROOT, "| videos:", VIDEOS, "| using:", VIDEO)
```

---

## 1. The big idea

A Gaussian splat is a 3D model of the scene that can be rendered from **any** camera position
([gaussians.md](gaussians.md)).

The pipeline's SfM stage already worked out where the phone was, and which way it pointed, for
each of the 200 frames taken from the video. If we render the splat from those same 200 camera
positions, every real frame gets a matching synthetic image taken from the same viewpoint. Playing
the pairs in order gives a GIF that moves in lockstep: the real video on the left, and the 3D
reconstruction "re-filmed" along the same path on the right.

```
  real frame k  ─────────────────────────────►  left panel, frame k
       │
       │ SfM found its camera pose (where + which way)
       ▼
  camera pose k ──► render the splat from pose k ──►  right panel, frame k
```

The right panel isn't a recording of the splat made by hand. Each frame is computed from the same
camera numbers that describe the matching real frame.

---

## 2. Where the inputs come from

### 2.1 The pipeline, as far as the GIF needs it

```
 source/videos/<video>  ── Stage 0 ──►  frames/        200 sharp frames (+ frames_log.csv)
                        ── Stage 1 ──►  sfm/undistorted/images/   the frames, undistorted
                                        sfm/undistorted/sparse/   PINHOLE camera + 200 poses
                        ── Stage 2B ─►  splat/ckpt.pt  the trained Gaussians + settings
                        ── make_gifs.py ─►  gif/side_by_side.gif
```

Each stage is explained in [full_pipeline/](full_pipeline/00_overview.md).

### 2.2 What the script reads, and why

| File | What's inside | Why the GIF needs it |
|---|---|---|
| `splat/ckpt.pt` | The trained Gaussians (raw tensors), optimizer state and training settings (`cfg`) | The Gaussians are the 3D model we render. `cfg` gives the training resolution (`factor`), background color, SH degree and `test_every`, so the renders match the training setup exactly. |
| `sfm/undistorted/sparse/` | One PINHOLE camera (intrinsics) and 200 image poses (extrinsics) | The camera positions to render from. These are the **same** cameras the splat was trained with. |
| `sfm/undistorted/images/` | The 200 frames after undistortion | The "original" panel. They line up pixel for pixel with the renders. |
| `frames/frames_log.csv` | For each `frame_XXXX.jpg`: its window and `source_frame` (frame number in the video) | Not read by the script. You use it to turn a time in the video into `--start`/`--end` values (§6). |

### 2.3 Why `ckpt.pt` and not `splat.ply`?

Both hold the same Gaussians. `splat.ply` is an export for external splat viewers. `ckpt.pt` is
what training saved, and it also holds `cfg`, the settings needed to render exactly as the
evaluation did. Its tensors are already in the form gsplat expects, so no file parsing is needed.

### 2.4 Why the undistorted frames and not the raw video?

SfM modeled the phone lens's slight bending (the OPENCV camera model) and then **undistorted** the
frames: it resampled them as if taken by a perfect pinhole camera
([knowledge.md §3](knowledge.md#3-lens-distortion-and-undistortion)). Undistortion also changes the
image size a little (reference IMG_9205: 1080 × 1923 instead of 1080 × 1920). The splat was trained
on these undistorted images, so a render from pose *k* lines up with undistorted frame *k*, not
with the raw video frame.

---

## 3. Script walkthrough

### 3.1 Overall flow of `main()`

```
 parse arguments (--video, --run, --start, --end, --step, --fps, --width, --labels, --mark_heldout)
        │
        ▼
 find folders: data_unified/<video>/[runs/<run>/]{splat, sfm/undistorted, gif}
        │
        ▼
 load_gaussians(ckpt.pt)                    ──► Gaussians on the GPU + cfg
 load_cameras(undistorted, cfg["factor"])   ──► 200 views (K, w2c, w, h), sorted by name
        │
        ▼
 pick frames: idx = range(200)[start:end:step]
        │
        ▼
 for each index i:
     original = undistorted image i, resized to the output size
     splat    = render(Gaussians, view i), resized to the output size
     (optional labels) ──► append to the original / splat / side-by-side lists
        │
        ▼
 save_gif ──► side_by_side.gif   (original.gif and splat.gif are optional, §4)
```

The script finds the project root from its own location (`ROOT = Path(__file__).resolve().parents[1]`),
so it works from any working directory.

### 3.2 `load_gaussians`: from checkpoint to renderable Gaussians

```python
ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
cfg, s = ck["cfg"], ck["splats"]
del ck  # drop optimiser state (most of the file)
g = dict(means=s["means"], quats=s["quats"], scales=torch.exp(s["scales"]),
         opacities=torch.sigmoid(s["opacities"]), colors=torch.cat([s["sh0"], s["shN"]], 1))
return {k: v.to(DEV) for k, v in g.items()}, cfg
```

- **Load on the CPU first.** A checkpoint can be several GB, but the Gaussians themselves are only
  about a third of it. The rest is Adam's state (two extra numbers per parameter,
  [knowledge.md §8.6](knowledge.md#86-adam)) and densification bookkeeping. Only the Gaussians go
  to the GPU.
- **Apply `exp` and `sigmoid`** to get real sizes and opacities
  ([gaussians.md §1](gaussians.md#1-what-one-gaussian-is)).
- **Join `sh0` (N × 1 × 3) and `shN` (N × 15 × 3)** into `colors` (N × 16 × 3), the layout gsplat
  wants.

Size check, using the reference IMG_9175 splat:

$$
2{,}836{,}043 \text{ Gaussians} \times 59 \text{ floats} \times 4 \text{ bytes} \approx 669.3 \text{ MB}
$$

In plain English: that's the size of its `splat.ply` (669,307,626 bytes), and its `ckpt.pt`
(2.03 GB) is about three times larger because of the optimizer state.

### 3.3 `load_cameras`: K and w2c for every view

```python
for im in sorted(rec.images.values(), key=lambda i: i.name):
    cam = rec.cameras[im.camera_id]
    w, h = cam.width // factor, cam.height // factor
    K = np.array(cam.calibration_matrix(), dtype=np.float32)
    K[0] *= w / cam.width
    K[1] *= h / cam.height
    pose = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3] = pose.matrix()
```

- **Sorted by name**, the same order as training's `load_scene`. That makes index `i` here the same
  view as index `i` in training, which is what makes `i % test_every == 0` correctly mark the
  held-out views.
- **`// factor`** gives the training resolution (reference IMG_9205: 1080 × 1923 → 540 × 961).
- **K is scaled** to that resolution
  ([knowledge.md §2](knowledge.md#2-the-pinhole-camera-and-the-matrix-k)).
- **pycolmap gives a 3 × 4 `[R | t]`**, padded here to the 4 × 4 `w2c`
  ([knowledge.md §4](knowledge.md#4-camera-pose-where-the-camera-is-and-which-way-it-points)).
  The `callable(...)` check handles pycolmap versions where `cam_from_world` is a method rather
  than a property.

### 3.4 `render`: one image from one camera

```python
img, _, _ = rasterization(
    g["means"], g["quats"], g["scales"], g["opacities"], g["colors"],
    torch.from_numpy(view["w2c"])[None].to(DEV), torch.from_numpy(view["K"])[None].to(DEV),
    view["w"], view["h"], sh_degree=sh_degree, packed=False, backgrounds=bg[None])
return Image.fromarray((img[0].clamp(0, 1) * 255).round().byte().cpu().numpy())
```

- The rendering itself (project, sort, blend) is explained in
  [gaussians.md §3](gaussians.md#3-how-rendering-rasterization-works).
- **`[None]`** adds a batch dimension: gsplat can render many cameras at once, and we pass one.
- **`sh_degree=3`** uses all 16 color coefficients, as the evaluation did.
- **`backgrounds`** is white or black, matching training.
- **The output `img`** has shape 1 × H × W × 3 with floats from 0 to 1. Clamp, scale to 0–255 and
  convert to 8-bit to get a normal image.
- **`@torch.no_grad()`** on the function: we're not training, so PyTorch doesn't keep gradients.
  That saves GPU memory.

This is the same call training's `export_and_evaluate` uses to make `splat/eval/splat/*.png`, so a
GIF frame for a held-out view should closely match the matching evaluation image.

### 3.5 `label`: optional text

Draws white text on a black box in the top-left corner. With `--labels` the text is
"Original video" or "3D Gaussian Splat", and `--mark_heldout` adds "(held-out view)" to the views
hidden from training.

### 3.6 The main loop: picking frames, resizing, pairing

```python
idx = list(range(len(views)))[a.start:a.end:a.step]
...
W = a.width
H = int(round(views[0]["h"] * W / views[0]["w"])) // 2 * 2
```

- **`[start:end:step]`** is ordinary Python slicing: start at `start`, stop **before** `end`, take
  every `step`-th. `range(200)[60:120:2]` → 60, 62, …, 118 (30 frames).
- **Output height** keeps the aspect ratio, rounded down to an even number. Reference IMG_9205:
  $961 \times 360 / 540 = 640.7 \rightarrow 641 \rightarrow 640$.
- **Both panels are resized with LANCZOS** (a high-quality resizing filter) to the same W × H. The
  render is made at training resolution (540 wide), then shrunk. Rendering large and shrinking
  smooths jagged edges better than rendering small directly.
- **Side by side** puts both panels on one white canvas, `2W + 8` wide, with an 8-pixel gap.

### Exercise GIF1: check the size claim

**Needs:** setup block · torch · a `splat` output · reads only

```python
import torch
ck = torch.load(DATA / VIDEO / "splat" / "ckpt.pt", map_location="cpu", weights_only=False)
print(ck.keys())
print(ck["cfg"])
n = sum(v.numel() for v in ck["splats"].values())
print({k: tuple(v.shape) for k, v in ck["splats"].items()})
print(f"{n / len(ck['splats']['means']):.0f} floats per Gaussian, {n * 4 / 1e6:.1f} MB")
print(f"splat.ply: {(DATA / VIDEO / 'splat' / 'splat.ply').stat().st_size / 1e6:.1f} MB")
```

Question: does the MB figure match `splat.ply`? Which `cfg` values does the GIF script use?

<details><summary>Answer</summary>

It should match `splat.ply` closely (59 floats × 4 bytes per Gaussian, plus a small header). The
script uses `factor`, `bg`, `sh_degree` and `test_every` from `cfg`.
</details>

### Exercise GIF2: is the GIF frame the same as the evaluation image?

**Needs:** setup block · NVIDIA GPU, torch, gsplat, pycolmap, Pillow · a `splat` output ·
**writes files: overwrites `data_unified/<video>/gif/side_by_side.gif`** (run it before making
your final GIF)

This makes a one-frame GIF at training width from held-out view 8, then compares its right half
with the evaluation render of the same view.

```python
import subprocess, sys, numpy as np
from PIL import Image
subprocess.run([sys.executable, str(ROOT / "scripts_unified" / "make_gifs.py"), "--video", VIDEO,
                "--start", "8", "--end", "9", "--width", "540"], check=True)
sbs = np.asarray(Image.open(DATA / VIDEO / "gif" / "side_by_side.gif").convert("RGB"), dtype=float)
W = (sbs.shape[1] - 8) // 2
gif = sbs[:, W + 8:]                                    # right panel = the splat render
name = sorted((DATA / VIDEO / "sfm" / "undistorted" / "images").glob("*.jpg"))[8].stem
ref = np.asarray(Image.open(DATA / VIDEO / "splat" / "eval" / "splat" / f"{name}.png")
                 .convert("RGB").resize(gif.shape[1::-1]), dtype=float)
print(name, "| mean absolute difference (0-255):", np.abs(gif - ref).mean().round(2))
```

Expect a small but non-zero difference. Where does it come from? (Hint: §5.)

<details><summary>Answer</summary>

The GIF has at most 256 colors per frame (§5.1), so every pixel is snapped to the nearest palette
color. The evaluation PNG keeps full 8-bit color. The rendering itself is the same call.
</details>

---

## 4. The output files

The script always writes **`data_unified/<video>/gif/side_by_side.gif`**: the original on the left
and the splat on the right in one image, so the two halves can never drift apart.

It can also write two separate GIFs:

- **`original.gif`**: only the undistorted frames.
- **`splat.gif`**: only the renders.

These have identical frame counts, sizes and timing, so they can be placed side by side on a slide
and resized or arranged separately. The script builds the frames for both on every run, but the
two lines that save them are commented out at the end of `main()`:

```python
#    save_gif(orig, out_dir / "original.gif", a.fps)
#    save_gif(spl, out_dir / "splat.gif", a.fps)
    save_gif(both, out_dir / "side_by_side.gif", a.fps)
```

To get them, remove the `#` from those two lines (keeping the indentation of the line below). The
docstring at the top of the script still lists all three files as outputs. The trade-off is
playback sync in PowerPoint (§7).

---

## 5. How GIFs work

### 5.1 256 colors per frame

A GIF frame can use at most 256 colors (a **palette**). `save_gif` converts each RGB frame with
`convert("P", palette=Image.Palette.ADAPTIVE, colors=256)`: Pillow picks the 256 colors that best
represent **that frame**, then maps every pixel to the nearest one. Smooth gradients, such as sky or
blurry backgrounds, can show **banding**: visible steps between shades. That's a GIF limit, not a
splat flaw.

### 5.2 Frame timing

$$
\text{delay per frame} = \operatorname{round}\!\left(\frac{1000}{\text{fps}}\right)\ \text{ms}
$$

In plain English: `--fps 10` gives 100 ms per frame. GIFs store delays in **hundredths of a
second**, so values that aren't multiples of 10 ms get rounded: `--fps 15` asks for 67 ms and ends
up at 60 or 70 ms. Use fps values that divide 100 evenly (5, 10, 20, 25) if exact timing matters.

### 5.3 Looping and optimizing

- **`loop=0`** means loop forever.
- **`optimize=True`** lets Pillow shrink the palette where it can.

### 5.4 What sets the file size

$$
\text{GIF size} \;\propto\; W \times H \times N_{\text{frames}} \;\;(\text{times how "busy" the frames are})
$$

In plain English: double the width and the file grows about four times (the height doubles too).
Double the frames and it doubles. GIF compression (LZW) handles flat areas well and fine, noisy
detail badly. To shrink a GIF, lower `--width`, raise `--step`, or narrow `--start`/`--end`.

### Exercise GIF3: read back what was saved

**Needs:** setup block · Pillow · a GIF made by `make_gifs.py` · reads only

```python
from PIL import Image
p = DATA / VIDEO / "gif" / "side_by_side.gif"
if p.exists():
    im = Image.open(p)
    print("frames:", im.n_frames, "| size:", im.size, "| delay (ms):", im.info.get("duration"),
          "| loop:", im.info.get("loop"), f"| file {p.stat().st_size / 1e6:.1f} MB")
else:
    print("No GIF yet for", VIDEO)
```

Question: make a GIF with `--fps 15` and read the delay back. Was it 67?

---

## 6. Choosing start, end, step and fps

### 6.1 The arguments count frames, not seconds

`--start` and `--end` are positions in the 200 extracted frames (`frame_0000` … `frame_0199`),
with `--end` excluded. Use `frames_log.csv` to go from video time to frame number:

$$
t_{\text{video}}(k) = \frac{\texttt{source\_frame}_k}{\text{video fps}}
$$

In plain English: frame *k* was taken from video frame `source_frame`, so dividing by the video's
frame rate gives its time in seconds.

### 6.2 How fast the GIF plays compared with the real video

$$
\text{speed-up} \approx \text{step} \times \frac{\text{video duration}}{200} \times \text{GIF fps}
$$

In plain English: consecutive GIF frames are `step` extracted frames apart, which is
$\text{step} \times \frac{\text{duration}}{200}$ seconds of real video. The GIF shows each frame for
$1/\text{fps}$ seconds. Real time divided by GIF time is the speed-up. Above 1 is fast-forward,
below 1 is slow motion.

Reference runs:

| Video | Length | Real time between extracted frames | `--step 1 --fps 10` | `--step 2 --fps 10` |
|---|---|---|---|---|
| IMG_9175 | 122.8 s @ 59.92 fps | ≈ 0.61 s | ≈ 6.1× | ≈ 12.3× |
| IMG_9176 | 182.7 s @ 29.98 fps | ≈ 0.91 s | ≈ 9.1× | ≈ 18.3× |
| IMG_9205 | 20.2 s @ 29.98 fps | ≈ 0.10 s | ≈ 1.0× | ≈ 2.0× |
| IMG_9207 | 14.2 s @ 29.98 fps | ≈ 0.07 s | ≈ 0.7× | ≈ 1.4× |

Raising `--step` makes the GIF faster **and** jumpier (fewer frames over the same stretch of
video). Lowering `--fps` slows it down without dropping frames, but each frame stays on screen
longer, so it can look choppy.

Worked example (IMG_9175, frames 60–119, `--step 1 --fps 10`): 60 GIF frames at 10 fps = 6 s of
GIF, covering about 60 × 0.61 ≈ 37 s of video, so about 6× speed.

The time between extracted frames isn't perfectly even (each window keeps its sharpest frame,
wherever it falls), so the speed varies a little from frame to frame
([01_sharp_frames.md Exercise 1.A](full_pipeline/01_sharp_frames.md#exercise-1a-how-far-apart-are-the-saved-frames)).

### 6.3 Suggested settings

| Video type | Suggestion | Result |
|---|---|---|
| Short clip (about 15–20 s) | `--step 1 --fps 10` (whole clip, 200 frames) | ≈ real time |
| Short clip | `--step 2 --fps 10` (whole clip, 100 frames) | ≈ 1.4–2× speed, smaller file |
| Long clip (2–3 min) | `--step 1 --fps 8`–`10`, a 40–80 frame range | ≈ 5–9× speed; frames are 0.6–0.9 s apart, so skipping any makes the motion jumpy |

### Exercise GIF4: find the frames for a time range

**Needs:** setup block · opencv · a `frames` output and its video in `source/videos/` · reads only

```python
import csv, cv2
t0, t1 = 5, 10                                         # seconds into the video
src = next((ROOT / "source" / "videos").glob(VIDEO + ".*"))
fps = cv2.VideoCapture(str(src)).get(cv2.CAP_PROP_FPS)
rows = list(csv.DictReader(open(DATA / VIDEO / "frames" / "frames_log.csv")))
idx = [int(r["window"]) for r in rows if t0 <= int(r["source_frame"]) / fps < t1]
print(f"--start {idx[0]} --end {idx[-1] + 1}   ({len(idx)} frames)")
```

Then, using the formula in §6.2, predict the speed-up for that range at `--step 1 --fps 10` before
making the GIF.

---

## 7. Putting the GIFs in PowerPoint

1. **Insert → Pictures → This Device**, then choose the GIF(s).
2. GIFs play automatically in Slide Show and loop forever (`loop = 0`).
3. For a pair of separate GIFs, select both, set the same height and width under
   **Format → Size**, then use **Align → Align Top** so they sit level.
4. If you use **Compress Pictures**, check the GIFs still animate afterward.

**Staying in sync.** PowerPoint plays each GIF on its own timer. `original.gif` and `splat.gif`
(§4) have identical frame counts and delays and start together when the slide appears, but they can
drift slightly apart over many loops. `side_by_side.gif` is a single file, so its two halves can
never drift. Use it when exact frame-by-frame comparison matters.

```
 ┌──────────────────── slide ─────────────────────┐
 │  Option A: two GIFs           Option B: one    │
 │  ┌────────┐ ┌────────┐       ┌───────┬───────┐ │
 │  │original│ │ splat  │       │ orig. │ splat │ │
 │  │  .gif  │ │  .gif  │       │       │       │ │
 │  └────────┘ └────────┘       └───────┴───────┘ │
 │  can drift slightly           always in sync   │
 │  (needs §4 enabled)           (the default)    │
 └────────────────────────────────────────────────┘
```

---

## 8. Limitations and caveats

- **Training-view bias.** 175 of the 200 camera poses were training views, and the model was
  optimized to reproduce exactly those images. The GIF shows the splat at its best. The honest
  quality numbers are the held-out scores
  ([evaluation.md §6](evaluation.md#6-why-the-scores-can-mislead)). Use `--mark_heldout` to flag
  the views the model never saw.
- **Only along the recorded path.** The GIF re-renders the path the phone actually took. Away from
  it, splats often show haze and "floaters" in areas the camera never saw well. The GIF doesn't
  show that; the interactive `splat_viewer` in `scripts_unified/visualize.ipynb` does.
- **Undistorted, not raw.** The "original" panel is the undistorted frame (slightly resampled and
  resized), not a frame straight out of the video.
- **GIF color loss.** 256 colors per frame causes banding in both panels (§5.1).
- **Resolution.** The splats were trained at half resolution (`factor = 2`), and the GIF is smaller
  again. Fine detail is limited by both.
- **Not real-time playback.** The GIF's speed depends on `--step` and `--fps` (§6.2), not on the
  original video's timing.
- **Moving objects.** A splat models a static scene. Anything that moved during filming (people,
  leaves, the photographer's shadow) shows up blurred or ghosted in the render.

### Exercise GIF5: see the bias

**Needs:** NVIDIA GPU environment · a `splat` output · **writes files: overwrites
`gif/side_by_side.gif`**

From the project root:

```
python scripts_unified/make_gifs.py --video <video> --start 40 --end 80 --step 1 --labels --mark_heldout
```

Watch the held-out frames (40, 48, 56, 64, 72). Do they look noticeably worse than their
neighbors?

---

## 9. Explain it back

Without looking, explain how the GIF is made, in under a minute. Then check whether you mentioned:

- SfM gave a camera pose (and K) for each of the 200 frames
- the splat is rendered from each of those poses: project, sort, blend
  ([gaussians.md §3](gaussians.md#3-how-rendering-rasterization-works))
- each render is paired with the undistorted frame from the same pose, and why undistorted
- the trained Gaussians come from `ckpt.pt`, converted with `exp` and `sigmoid`
- GIF limits: 256 colors, delays in hundredths of a second
- most frames are training views, so it's a best case; the held-out scores are the fair measure

**Likely questions:**

<details><summary>"Isn't the right side just the video again?"</summary>

No. It's computed from the 3D model, which stores only Gaussians, no images. Held-out frames (flag
them with `--mark_heldout`) were never shown to the model, and it still reproduces them.
</details>

<details><summary>"Why is it blurry or hazy in places?"</summary>

Areas the camera saw from only a few angles, or that moved during filming, aren't well constrained.
Also check for GIF banding (§5.1).
</details>

<details><summary>"Can you move the camera somewhere new?"</summary>

Yes, that's the point of a 3D model. Close to the recorded path it looks good; far from it,
floaters and holes appear.
</details>

<details><summary>"Why does the long video's GIF look fast?"</summary>

The 200 frames are spread over 2–3 minutes, so each GIF frame skips 0.6–0.9 s of real time (§6.2).
</details>

<details><summary>"How good is it, in numbers?"</summary>

Quote the held-out PSNR / SSIM / LPIPS ([evaluation.md](evaluation.md)), not anything from the
GIF.
</details>

<details><summary>"What's the difference from the photogrammetry mesh?"</summary>

The mesh is a solid surface (triangles) fitted to the points. The splat is a cloud of soft,
see-through blobs optimized to match the photos, which captures fine detail and reflections a mesh
misses.
</details>

---

## 10. Quick reference

From the project root, in the pipeline's environment (`python` meaning that environment's Python):

```
# whole video, every 2nd frame, labels
python scripts_unified/make_gifs.py --video <video> --labels

# a section, every frame, held-out frames flagged
python scripts_unified/make_gifs.py --video <video> --start 60 --end 120 --step 1 --fps 10 --labels --mark_heldout

# smaller file
python scripts_unified/make_gifs.py --video <video> --width 270 --step 3
```

| Argument | Default | Effect |
|---|---|---|
| `--video` | (required) | Which `data_unified/<video>/` to use |
| `--run` | none | Use `runs/<run>/` instead of the default run |
| `--start` / `--end` | 0 / all | Range of extracted frames (end excluded) |
| `--step` | 2 | Use every n-th frame |
| `--fps` | 10 | GIF frames per second |
| `--width` | 360 | Width of each panel in pixels |
| `--labels` | off | Draw "Original video" / "3D Gaussian Splat" |
| `--mark_heldout` | off | Tag the views hidden from training |

**Output:** `data_unified/<video>/gif/side_by_side.gif` (plus `original.gif` and `splat.gif` if
enabled, §4).
