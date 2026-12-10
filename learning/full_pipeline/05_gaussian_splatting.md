# 05 · Stage 2B: Gaussian splatting

**Purpose:** build a scene model that reproduces the photos from their camera positions and can
render new views near them.
**Code:** `scripts_unified/stage2b_splat.py`, using gsplat 1.5.3, torch and torchmetrics.
**Runs:** NVIDIA GPU. All four reference splats trained on a laptop RTX 3070 (8 GB).
**Input:** `sfm/undistorted/` (PINHOLE images, poses and sparse points).
**Output:** `splat/ckpt.pt`, `config.json`, `log.json`, `splat.ply`, `eval/`, `settings.json`.

**Before this:** [gaussians.md](../gaussians.md) (what is being trained, and how it's rendered);
[knowledge.md §8.5–8.8](../knowledge.md#85-gradient-descent-and-backpropagation) (gradient
descent, Adam, learning-rate schedules, `exp`/`sigmoid`); [evaluation.md](../evaluation.md) for
§7.

---

## Contents

1. [The flow](#1-the-flow)
2. [Load the scene and hold out test views](#2-load-the-scene-and-hold-out-test-views)
3. [Initialize one Gaussian per SfM point](#3-initialize-one-gaussian-per-sfm-point)
4. [One training step](#4-one-training-step)
5. [Densify and prune](#5-densify-and-prune)
6. [Checkpoints and resuming](#6-checkpoints-and-resuming)
7. [Export and evaluation](#7-export-and-evaluation)
8. [Reference results](#8-reference-results)
9. [Explain it back](#9-explain-it-back)

---

## Exercise setup

Run once per session (the same block as in [knowledge.md](../knowledge.md#exercise-setup)):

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

## 1. The flow

`run` calls `train`, then `export_and_evaluate`:

```
load scene ─► initialize Gaussians ─► 30,000 training steps ─► export splat.ply ─► score held-out views
   (§2)             (§3)               (§4–6, checkpoints)                          (§7)
```

The idea in one sentence: start with one blob per SfM point, then repeatedly render a training
photo's view, compare it with the photo, and adjust every blob to reduce the difference.

---

## 2. Load the scene and hold out test views

`load_scene` reads the undistorted model. Every camera must be PINHOLE. Each image is shrunk by
`factor` = 2 (for example 1080 × 1923 → 540 × 961), and K is scaled to match
([knowledge.md §2](../knowledge.md#2-the-pinhole-camera-and-the-matrix-k)). Each view stores its
image, K, its world-to-camera matrix and its size.

Images are sorted by name, and every 8th one (`test_every`) is held out of training
([evaluation.md §1](../evaluation.md#1-training-views-and-held-out-views)): with 200 frames, 25
for testing and 175 for training.

It also computes a **scene scale**, used to size learning rates and densification thresholds:

$$
s_{\text{scene}} = 1.1 \times \max_i \lVert \mathbf C_i - \bar{\mathbf C} \rVert
$$

In plain English: how far the farthest camera is from the cameras' average position, plus 10%.
It was 5.56 for the reference IMG_9205 run. Because SfM units are arbitrary
([knowledge.md §6](../knowledge.md#6-scale-is-unknown)), anything measured in distance has to be
relative to the scene like this.

---

## 3. Initialize one Gaussian per SfM point

`init_params` creates one Gaussian per sparse 3D point (29,949 for IMG_9205). The six parameter
groups ([gaussians.md §1](../gaussians.md#1-what-one-gaussian-is)) start like this:

| Parameter | Stored | Converted for rendering | Initial value |
|---|---|---|---|
| `means` | 3D position | as is | the SfM point |
| `scales` | $\mathbf{s}$ (3 numbers) | $\exp(\mathbf{s})$, the axis lengths | $\log$ of the distance to nearby points (below) |
| `quats` | quaternion (4 numbers) | normalized to a rotation | $(1,0,0,0)$, no rotation |
| `opacities` | $\hat o$ | $\sigma(\hat o)$ | $\text{logit}(0.1) \approx -2.20$ |
| `sh0` | 1 × 3 SH coefficients | base color | $(\text{rgb} - 0.5)/C_0$, the SfM point's color |
| `shN` | 15 × 3 SH coefficients | view-dependent color | 0 |

**Initial size:** with $d_1, d_2, d_3$ the distances to the 3 nearest other points,

$$
s = \log \sqrt{\tfrac{1}{3}\left(d_1^2 + d_2^2 + d_3^2\right)} \quad \text{(same on all 3 axes)}
$$

In plain English: each Gaussian starts as a sphere about as wide as the gap to its neighbors, so
together they roughly cover the surface without huge overlaps or holes. Every Gaussian starts
fairly see-through (opacity 0.1), with no rotation and no view-dependent color.

---

## 4. One training step

Each step in `train`:

1. Pick a random **training** view.
2. **Render** it from the current Gaussians, over a white background
   ([gaussians.md §3](../gaussians.md#3-how-rendering-rasterization-works)).
3. Compare the render with the real photo using the **loss**:

   $$
   \mathcal{L} = (1 - \lambda)\, \frac{1}{N}\sum_{\text{pixels}} \lvert \hat{I} - I \rvert \;+\; \lambda\,\big(1 - \text{SSIM}(\hat{I}, I)\big), \qquad \lambda = 0.2
   $$

   In plain English: 80% of the loss is the average per-pixel color difference (L1), and 20% is
   how much the local structure differs (SSIM, [evaluation.md §3](../evaluation.md#3-ssim)). The
   L1 term gets colors right; the SSIM term keeps edges crisp.
4. **Backpropagate** (`loss.backward()`): compute how the loss changes with every parameter of
   every Gaussian that touched the image.
5. **Adam** updates each parameter group with its own learning rate
   ([knowledge.md §8.6](../knowledge.md#86-adam)), set in `make_optimizers`: means
   $1.6\times10^{-4}\cdot s_{\text{scene}}$, scales $5\times10^{-3}$, quats $10^{-3}$, opacities
   $5\times10^{-2}$, sh0 $2.5\times10^{-3}$, shN $2.5\times10^{-3}/20$.
6. The position learning rate shrinks smoothly over training
   ([knowledge.md §8.7](../knowledge.md#87-learning-rate-schedules)):
   $\eta_{\text{means}}(t) = \eta_0 \cdot 0.01^{\,t / 30{,}000}$, reaching 1% of the starting rate at
   the last step. Positions move freely early on and only fine-tune at the end.
7. **Densify and prune** (§5).

The **SH degree** rises by one every 1,000 steps, up to 3: $L(t) = \min(\lfloor t/1000 \rfloor, 3)$.
Base colors settle first, and view-dependent effects are learned after that.

---

## 5. Densify and prune

The starting Gaussians are too few and too big to capture detail. gsplat's `DefaultStrategy`
changes the set of Gaussians during training. Its settings are recorded in `splat/config.json`:

| Setting | Value | Meaning |
|---|---|---|
| `refine_start_iter` / `refine_stop_iter` | 500 / 15,000 | Densify and prune only between these steps. |
| `refine_every` | 100 | How often. |
| `grow_grad2d` | 0.0002 | Grow a Gaussian if its average screen-space position gradient exceeds this. |
| `grow_scale3d` | 0.01 | Size limit, × scene scale, between "duplicate" (small) and "split" (large). |
| `prune_opa` | 0.005 | Remove Gaussians whose opacity is below this. |
| `prune_scale3d` | 0.1 | Remove Gaussians larger than this × scene scale. |
| `reset_every` | 3,000 | Opacity reset interval (below). |

In plain English:

- **Grow:** a Gaussian whose position the loss keeps pushing hard (large gradient) sits in a region
  that isn't represented well. If it's small, it's **duplicated** (a copy fills the gap). If it's
  large, it's **split** into two smaller ones (adding detail).
- **Prune:** nearly invisible Gaussians, and ones that grew too big, are removed.
- **Opacity reset:** every 3,000 steps, all opacities are lowered to at most
  $2 \times \texttt{prune\_opa} = 0.01$. Gaussians that matter quickly regain opacity, while useless
  ones stay faint and are pruned. This mainly clears out "floaters", stray blobs in mid-air.

**A workaround in the code:** a comment in `train` says gsplat 1.5.3's own periodic opacity reset
never fires, so the training loop calls `reset_opa` itself at steps 3,000, 6,000, 9,000 and 12,000.

Because refinement stops at 15,000, the number of Gaussians is fixed for the second half of
training. Reference runs, from `log.json`:

| Step | IMG_9175 | IMG_9176 | IMG_9205 | IMG_9207 |
|---|---|---|---|---|
| 0 | 94,773 | 94,681 | 29,949 | 45,535 |
| 1,000 | 218,897 | 214,442 | 76,174 | 86,139 |
| 3,000 | 1,364,936 | 1,237,950 | 286,138 | 268,536 |
| 7,000 | 2,293,281 | 2,065,465 | 320,850 | 359,180 |
| 15,000 and final | 2,836,043 | 2,449,994 | 365,113 | 424,738 |

### Exercise 5.A: watch the Gaussians grow and stop

**Needs:** setup block · matplotlib · a `splat` output · reads only

```python
import json, matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for v in VIDEOS:
    p = DATA / v / "splat" / "log.json"
    if not p.exists():
        continue
    log = json.load(open(p))
    steps = [r["step"] for r in log]
    ax[0].plot(steps, [r["n"] for r in log], label=v)
    ax[1].plot(steps, [r["loss"] for r in log], label=v, lw=0.7)
    last = max(r["step"] for r in log if r["n"] != log[-1]["n"])
    print(f"{v}: count last changed after step {last}; final {log[-1]['n']:,}")
ax[0].set_title("number of Gaussians"); ax[1].set_title("loss (one random view per entry)")
ax[1].set_yscale("log"); ax[0].legend(); plt.tight_layout(); plt.show()
```

Questions: the loss curve is jagged. Why? (Each logged value is the loss on one randomly chosen
view.) Can you see the opacity resets at 3,000, 6,000, 9,000 and 12,000?

<details><summary>Example result (reference run IMG_9205)</summary>

The count last changed after step 14,800 (the log has one entry every 100 steps) in all four
reference runs; IMG_9205's final count was 365,113.

The resets are hard to see. The logged loss is often a little higher in the few hundred steps after
each reset (every Gaussian has just become nearly transparent), but each entry is the loss on one
random view, so the noise from view to view is about as large as the bump.
</details>

### Exercise 5.B: why weren't they pruned?

**Needs:** the result of [gaussians.md Exercise G1](../gaussians.md#exercise-g1-look-inside-a-trained-splat)
(or its example result)

In the reference IMG_9205 splat, the 10th-percentile opacity is 0.004, below `prune_opa` (0.005).
Why are those Gaussians still there?

<details><summary>Answer</summary>

Pruning only happens between steps 500 and 15,000. After that, Gaussians can still fade during the
remaining 15,000 steps of training, but nothing removes them. They cost memory and render time but
contribute almost nothing to the image.
</details>

---

## 6. Checkpoints and resuming

Every `ckpt_every` steps and at the end, the loop saves `ckpt.pt`. It holds the Gaussians, the
optimizer states, the learning-rate schedule, the densification state, both random-number-generator
states and the log. It's written to a temporary file first and then renamed, so an interruption can
never leave a half-written checkpoint.

If training is interrupted and the pipeline is re-run with `reuse`, it resumes from the last
checkpoint with the same random sequence. It refuses to resume if the settings differ. The
checkpoint is large (250 MB for IMG_9205), mostly because of Adam's state
([knowledge.md §8.6](../knowledge.md#86-adam)).

---

## 7. Export and evaluation

`export_and_evaluate`:

1. Writes `splat.ply` with gsplat's `export_splats`: the standard 3DGS PLY format that external
   viewers (for example SuperSplat) open.
2. Renders each of the 25 held-out views at full SH degree and saves the real image (`eval/gt/`)
   and the render (`eval/splat/`) as PNGs.
3. Scores each pair with PSNR, SSIM and LPIPS, and saves per-view values and means to
   `eval/metrics.json`.

What the scores mean, and how far to trust them, is in [evaluation.md](../evaluation.md).

---

## 8. Reference results

| Video | Gaussians (start → end) | Train time | Peak GPU | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|---|---|
| IMG_9175 | 94,773 → 2,836,043 | 78.6 min | 4.50 GB | 25.58 | 0.843 | 0.096 |
| IMG_9176 | 94,681 → 2,449,994 | 35.4 min | 3.04 GB | 27.34 | 0.896 | 0.077 |
| IMG_9205 | 29,949 → 365,113 | 20.4 min | 0.66 GB | 38.39 | 0.970 | 0.124 |
| IMG_9207 | 45,535 → 424,738 | 23.0 min | 0.76 GB | 35.72 | 0.975 | 0.053 |

Train time is `train_sec_this_session` from the run record (training only, without evaluation).
All four ran the full 30,000 steps.

**Read the PSNR column carefully.** The two short videos score 8–13 dB higher, but that doesn't
mean they're much better reconstructions. Their held-out frames are about 0.1 s from a training
frame, nearly copies, and IMG_9205 has the worst LPIPS of the four despite the best PSNR. See
[evaluation.md §6](../evaluation.md#6-why-the-scores-can-mislead). For a visual check, see the
GIFs ([gif.md](../gif.md)).

---

## 9. Explain it back

Without looking, explain this stage in under two minutes. Then check whether you mentioned:

- one Gaussian per SfM point, sized to the gap to its neighbors, colored like the point
- every 8th view held out
- a training step: render a random training view, L1 + SSIM loss against the photo,
  backpropagate, Adam update
- the position learning rate shrinking, and SH degree rising over time
- densify (duplicate small, split large) where gradients are high; prune faint or huge ones
- opacity resets to clear floaters, and refinement stopping at 15,000
- export to `splat.ply` and scoring the held-out views
- why the short videos' PSNR is misleading
