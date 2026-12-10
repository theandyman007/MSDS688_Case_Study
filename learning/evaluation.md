# Evaluating a splat

How the pipeline scores a trained splat, what the three scores mean, and why they need careful
reading. Used by [05_gaussian_splatting.md](full_pipeline/05_gaussian_splatting.md),
[07_results_and_limitations.md](full_pipeline/07_results_and_limitations.md) and
[gif.md](gif.md).

**Before this:** [gaussians.md](gaussians.md) (what is being rendered).

**Paths** are relative to the project root. **Reference runs** are the four videos the pipeline
was developed on; their numbers are examples.

---

## Contents

1. [Training views and held-out views](#1-training-views-and-held-out-views)
2. [PSNR](#2-psnr)
3. [SSIM](#3-ssim)
4. [LPIPS](#4-lpips)
5. [What gets saved](#5-what-gets-saved)
6. [Why the scores can mislead](#6-why-the-scores-can-mislead)
7. [Explain it back](#7-explain-it-back)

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

## 1. Training views and held-out views

A splat is trained to reproduce its photos, so scoring it on those same photos would only show how
well it memorized them. Instead, the frames are sorted by name and every 8th one
(`test_every = 8`) is **held out**:

$$
\text{test} = \{\, i : i \bmod 8 = 0 \,\}, \qquad \text{train} = \{\, i : i \bmod 8 \ne 0 \,\}
$$

In plain English: with 200 frames, frames 0, 8, 16, …, 192 (25 frames) are never used for
training. The other 175 are. After training, the splat is rendered from the 25 held-out camera
poses and each render is compared with the real frame.

---

## 2. PSNR

**Peak signal-to-noise ratio**, with pixel values in [0, 1]:

$$
\text{PSNR} = -10 \log_{10}\!\Big(\frac{1}{N}\sum (\hat{I} - I)^2\Big) \quad \text{dB}
$$

In plain English: the average squared pixel error (the **MSE**), on a log scale. Higher is better.
Every +10 dB means ten times less squared error. Identical images give infinity.

PSNR rewards exact pixel values, so a slightly shifted but sharp image can score worse than a
blurry one in the right place.

---

## 3. SSIM

**Structural similarity**, computed over small windows and averaged:

$$
\text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + c_1)(2\sigma_{xy} + c_2)}{(\mu_x^2 + \mu_y^2 + c_1)(\sigma_x^2 + \sigma_y^2 + c_2)}
$$

In plain English: in each small patch, compare average brightness ($\mu$), contrast ($\sigma$) and
how the two patches vary together ($\sigma_{xy}$, the structure). The score is 1 for identical
images, and higher is better. It tracks edges and texture better than PSNR. $c_1, c_2$ are small
constants that avoid division by zero.

SSIM is also part of the training loss
([05_gaussian_splatting.md §4](full_pipeline/05_gaussian_splatting.md#4-one-training-step)).

---

## 4. LPIPS

**Learned perceptual image patch similarity.** Both images go through a neural network trained on
image recognition (AlexNet here). The score is a weighted distance between the network's internal
features. **Lower is better** (0 = identical). It tends to agree with what people notice, such as
blur and missing texture, better than PSNR or SSIM do.

| Score | Better | Measures |
|---|---|---|
| PSNR | higher | exact pixel values |
| SSIM | higher (max 1) | local brightness, contrast and structure |
| LPIPS | lower (min 0) | perceptual difference, via a neural network |

---

## 5. What gets saved

`scripts_unified/stage2b_splat.py`, `export_and_evaluate`, renders each held-out view at full SH
degree and saves:

| Path | Contents |
|---|---|
| `splat/eval/gt/*.png` | the real held-out frames, at training resolution |
| `splat/eval/splat/*.png` | the renders from the same poses |
| `splat/eval/metrics.json` | PSNR, SSIM and LPIPS per view (`per_view`), their means (`mean`), and a `note` |

Reference runs:

| Video | Gaussians | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|
| IMG_9175 | 2,836,043 | 25.58 | 0.843 | 0.096 |
| IMG_9176 | 2,449,994 | 27.34 | 0.896 | 0.077 |
| IMG_9205 | 365,113 | 38.39 | 0.970 | 0.124 |
| IMG_9207 | 424,738 | 35.72 | 0.975 | 0.053 |

### Exercise E1: recompute PSNR from the saved images, and find the worst views

**Needs:** setup block · opencv · a `splat` output · reads only

```python
import json, cv2, numpy as np
from pathlib import Path
ev = DATA / VIDEO / "splat" / "eval"
m = json.load(open(ev / "metrics.json"))
row = m["per_view"][0]
stem = Path(row["name"]).stem
gt = cv2.imread(str(ev / "gt" / f"{stem}.png")).astype(float) / 255
sp = cv2.imread(str(ev / "splat" / f"{stem}.png")).astype(float) / 255
print(row["name"], gt.shape, "| recorded PSNR", round(row["psnr"], 3),
      "| from PNGs", round(-10 * np.log10(((gt - sp) ** 2).mean()), 3))
for r in sorted(m["per_view"], key=lambda r: r["psnr"])[:3]:
    print("worst:", r["name"], round(r["psnr"], 1), "dB, LPIPS", round(r["lpips"], 3))
print(m["note"])
```

Questions: why is the PSNR from the PNGs slightly different from the recorded one? Open the worst
pair in `eval/gt/` and `eval/splat/`: what went wrong there?

<details><summary>Example result (reference run IMG_9205)</summary>

frame_0000 recorded 36.486 dB and gave 36.461 dB from the PNGs. The small difference comes from
rounding the render to 8-bit PNG before saving. The worst views were frame_0080 (30.0 dB),
frame_0088 (31.3) and frame_0064 (32.0).
</details>

### Exercise E2: what PSNR does to noise and to a shift

**Needs:** no data · numpy

```python
import numpy as np
rng = np.random.default_rng(0)
img = np.zeros((200, 200)); img[:, 100:] = 1.0            # a sharp vertical edge
psnr = lambda a, b: -10 * np.log10(((a - b) ** 2).mean())
noisy = np.clip(img + rng.normal(0, 0.05, img.shape), 0, 1)
shifted = np.zeros_like(img); shifted[:, 102:] = 1.0       # same edge, 2 px to the right
row = np.convolve(np.pad(img[0], 4, mode="edge"), np.ones(9) / 9, mode="valid")
blurred = np.tile(row, (200, 1))                           # edge smeared over 9 px
for name, x in [("noise sd 0.05", noisy), ("shift 2 px", shifted), ("blur 9 px", blurred)]:
    print(f"{name:14s} PSNR {psnr(img, x):5.1f} dB")
```

Question: which looks worst to a person, and which does PSNR rank worst?

<details><summary>Result and answer</summary>

```
noise sd 0.05  PSNR  29.1 dB
shift 2 px     PSNR  20.0 dB
blur 9 px      PSNR  24.3 dB
```

The 2-pixel shift looks almost perfect (the same sharp edge, slightly moved), yet PSNR ranks it
worst, below a visible blur. PSNR compares pixels at the same position, so any misalignment is
punished heavily. That's one reason to check SSIM, LPIPS and the images themselves.
</details>

---

## 6. Why the scores can mislead

**1. Near-duplicate test views.** The held-out frames are only fair if they're genuinely new
viewpoints. When a short video is split into 200 frames, neighboring frames are a fraction of a
second apart (2–3 video frames per window for a 15–20 s clip). Every held-out frame then has a
training frame from almost the same position, and predicting it is close to copying. In the
reference runs, the two short videos scored 8–13 dB higher in PSNR than the two long ones
([01_sharp_frames.md §2](full_pipeline/01_sharp_frames.md#2-the-window-formula)).

**2. The poses saw the test frames.** SfM solved the camera poses using all 200 frames, including
the held-out ones. The held-out images weren't used to train the Gaussians, but they did help place
the cameras. `eval/metrics.json` says so in its `note`.

**3. The metrics can disagree.** In the reference runs, IMG_9205 had the highest PSNR (38.39) but
the worst LPIPS (0.124, against 0.053 for IMG_9207). Its renders matched pixel values well on large
plain walls but looked less perceptually faithful.

**4. Training-view bias in anything else you show.** Only 25 of 200 views are held out. A GIF or
video rendered along the recorded path is 7/8 training views, where the splat is at its best. The
held-out scores are the honest numbers; anything rendered from training views is a best case.

**5. Only near the recorded path.** All held-out views lie on the path the camera actually took.
Far from it, splats often show haze and "floaters" (stray blobs). The scores don't measure that.

For a fair comparison between videos, use the same spacing between frames in time, and judge by
LPIPS and by eye as well as by PSNR.

---

## 7. Explain it back

Without looking, explain how the splat is scored and how far to trust the scores. Then check
whether you mentioned:

- every 8th frame held out of training, then rendered from its pose and compared with the photo
- PSNR (pixel error, log scale, higher better), SSIM (local structure, higher better), LPIPS
  (neural-network perceptual distance, lower better)
- that near-duplicate neighboring frames make held-out views too easy
- that the held-out frames still helped solve the camera poses
- that the metrics can disagree, so look at the images too
- that anything rendered along the recorded path is mostly training views
