# Gaussians and how a splat is rendered

What a 3D Gaussian splat is made of, and how an image is produced from it. This is the
representation that splat training
([05_gaussian_splatting.md](full_pipeline/05_gaussian_splatting.md)) optimizes and that the GIF
script ([gif.md](gif.md)) renders.

**Before this:** [knowledge.md](knowledge.md) §2 (the matrix K), §4 (the pose, w2c) and §8.8
(storing values with `exp` and `sigmoid`).

**Paths** are relative to the project root. **Reference runs** are the four videos the pipeline
was developed on; their numbers are examples.

---

## Contents

1. [What one Gaussian is](#1-what-one-gaussian-is)
2. [Color that changes with viewing angle](#2-color-that-changes-with-viewing-angle)
3. [How rendering (rasterization) works](#3-how-rendering-rasterization-works)
4. [Rendering in the code](#4-rendering-in-the-code)
5. [Explain it back](#5-explain-it-back)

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

## 1. What one Gaussian is

A 3D Gaussian is a soft, fuzzy ellipsoid: densest at its center and fading smoothly outward. A
splat is millions of them, each with its own position, shape, opacity and color. Together they
reproduce the scene's appearance. Each one is described by 59 numbers:

| Parameter | Stored as | Count | Meaning |
|---|---|---|---|
| `means` | $\boldsymbol{\mu}$ | 3 | center position (x, y, z) |
| `quats` | $q$ | 4 | rotation (a quaternion) |
| `scales` | $\mathbf{s}$ (log) | 3 | size along its three axes |
| `opacities` | $\hat o$ (logit) | 1 | how solid it is |
| `sh0` | | 3 | base color (RGB) |
| `shN` | | 15 × 3 = 45 | view-dependent color (spherical harmonics, degrees 1–3) |

Its shape in space:

$$
G(\mathbf{x}) = \exp\!\Big(-\tfrac12 (\mathbf{x}-\boldsymbol{\mu})^\top \Sigma^{-1} (\mathbf{x}-\boldsymbol{\mu})\Big),
\qquad
\Sigma = R(q)\, S\, S^\top R(q)^\top,\quad S = \operatorname{diag}(e^{s_1}, e^{s_2}, e^{s_3})
$$

In plain English: $G$ is 1 at the center $\boldsymbol\mu$ and falls toward 0 with distance. The
**covariance** $\Sigma$ sets its shape: start with a sphere, stretch it along three axes by the
scales, then rotate it by $q$. Building $\Sigma$ this way guarantees a valid ellipsoid however the
numbers change during training.

**Stored vs used values.** Scales are stored as logs and opacities as logits
([knowledge.md §8.8](knowledge.md#88-storing-values-that-must-stay-in-a-range)), so before
rendering the code converts them:

$$
\text{scale} = e^{s}, \qquad o = \sigma(\hat o) = \frac{1}{1 + e^{-\hat o}}
$$

gsplat normalizes the quaternions itself, so they're passed as stored.

---

## 2. Color that changes with viewing angle

A shiny surface looks different from different directions. To capture that, each Gaussian's color
is a function of the viewing direction $\mathbf d$, built from **spherical harmonics** (SH):
smooth patterns over the directions on a sphere.

$$
\mathbf{c}(\mathbf{d}) = \max\!\Big(0,\; \sum_{\ell=0}^{L} \sum_{m=-\ell}^{\ell} \mathbf{k}_{\ell m}\, Y_{\ell m}(\mathbf{d}) + \tfrac12\Big),
\qquad Y_{00} = C_0 = \frac{1}{2\sqrt{\pi}} \approx 0.2821
$$

In plain English: the color is a sum of patterns, each weighted by a learned coefficient
$\mathbf k_{\ell m}$ (one per color channel). Degree $\ell = 0$ is a single constant pattern: the
same color from every angle. Higher degrees add patterns that vary with direction, for shine and
reflections.

- Degree 3 uses $1 + 3 + 5 + 7 = 16$ coefficients per color channel. That's why `sh0` holds 1
  (the constant part) and `shN` holds 15.
- The $+\tfrac12$ offset is why training starts each Gaussian with
  $\mathbf k_{00} = (\text{rgb} - 0.5)/C_0$: with the other coefficients at zero, that gives exactly
  the starting color rgb.

---

## 3. How rendering (rasterization) works

**Rasterization** turns the Gaussians into an image for one camera (its K and w2c):

```
 millions of 3D Gaussians
        │  1. project each one through w2c and K → a 2D ellipse on the image
        ▼
 2D ellipses with depth
        │  2. sort them front-to-back (per 16×16 pixel tile)
        ▼
 per pixel: ordered list of overlapping ellipses
        │  3. blend front-to-back until the pixel is (almost) opaque
        ▼
 final image (+ background color showing through any gaps)
```

**Step 1: projecting the shape.** The center moves through w2c and K like any point
([knowledge.md §4](knowledge.md#4-camera-pose-where-the-camera-is-and-which-way-it-points)). The
shape becomes a 2D covariance:

$$
\Sigma' = J\, W\, \Sigma\, W^\top J^\top
$$

In plain English: $W$ is the rotation part of w2c, and $J$ is the local slope of the perspective
projection (how much a small 3D step moves the pixel). Together they flatten the 3D ellipsoid
into the 2D ellipse it looks like on screen.

**Step 2: sorting.** The image is divided into 16 × 16 pixel tiles, and the ellipses touching each
tile are sorted by depth. Working per tile is what makes this fast on a GPU.

**Step 3: blending.** For pixel $\mathbf p$, Gaussian $i$ covers it by

$$
\alpha_i = o_i \cdot \exp\!\Big(-\tfrac12\, \boldsymbol\Delta_i^\top \Sigma_i'^{-1} \boldsymbol\Delta_i\Big),
\qquad \boldsymbol\Delta_i = \mathbf p - \boldsymbol\mu_i'
$$

In plain English: its opacity, fading with distance from the ellipse's center
$\boldsymbol\mu_i'$. Then the pixel's color is

$$
C(\mathbf p) = \sum_{i=1}^{N} \mathbf c_i\, \alpha_i\, T_i \;+\; T_{N+1}\,\mathbf c_{\text{bg}},
\qquad T_i = \prod_{j<i} (1 - \alpha_j)
$$

In plain English: go through the Gaussians nearest first. Each adds its color, weighted by how
opaque it is ($\alpha_i$) and by how much light still gets through the ones in front of it ($T_i$,
the **transmittance**). Whatever light is left over shows the background color. The pipeline
trains with a white background (`bg = "white"`), so gaps render white.

**Why it can be trained.** Every step above is smooth: nudge a Gaussian's position, size, opacity
or color, and the pixels change smoothly. That means the gradient of an image error can flow back
to every Gaussian ([knowledge.md §8.5](knowledge.md#85-gradient-descent-and-backpropagation)),
which is what splat training relies on.

---

## 4. Rendering in the code

Both the training code (`scripts_unified/stage2b_splat.py`, `render`) and the GIF script
(`scripts_unified/make_gifs.py`, `render`) call the same gsplat function:

```python
img, _, info = rasterization(
    means, quats, torch.exp(scales), torch.sigmoid(opacities),
    torch.cat([sh0, shN], 1),                     # colors: N × 16 × 3
    w2c[None], K[None], width, height,            # [None] = a batch of one camera
    sh_degree=sh_degree, packed=packed, backgrounds=bg[None])
# img: 1 × H × W × 3, floats 0–1
```

- `exp` and `sigmoid` convert the stored values (§1).
- `sh0` (N × 1 × 3) and `shN` (N × 15 × 3) are joined into the N × 16 × 3 layout gsplat expects.
- `[None]` adds a batch dimension: gsplat can render several cameras at once.
- `sh_degree` limits how many SH coefficients are used (training raises it from 0 to 3).
- `packed=True` uses less GPU memory at some cost in speed.

### Exercise G1: look inside a trained splat

**Needs:** setup block · torch · a `splat` output · reads only (loads the checkpoint into memory;
it can be several GB)

```python
import torch
ck = torch.load(DATA / VIDEO / "splat" / "ckpt.pt", map_location="cpu", weights_only=False)
s = ck["splats"]
print("step", ck["step"], {k: tuple(t.shape) for k, t in s.items()})
n = sum(t.numel() for t in s.values())
print(f"{n / len(s['means']):.0f} floats per Gaussian, {n * 4 / 1e6:.1f} MB of Gaussians")
q = torch.tensor([0.1, 0.5, 0.9])
print("opacity 10/50/90 %:", torch.quantile(torch.sigmoid(s["opacities"]), q).numpy().round(3))
print("largest axis 10/50/90 %:",
      torch.quantile(torch.exp(s["scales"]).max(1).values, q).numpy().round(4))
ply = DATA / VIDEO / "splat" / "splat.ply"
print(f"splat.ply {ply.stat().st_size / 1e6:.1f} MB | ckpt.pt "
      f"{(DATA / VIDEO / 'splat' / 'ckpt.pt').stat().st_size / 1e6:.1f} MB")
```

This ran on the reference splats (up to 2.8 million Gaussians). `torch.quantile` has an input-size
limit, so on a much larger splat it may raise an error. If it does, take a random sample first, for
example `s["opacities"][torch.randperm(len(s["opacities"]))[:1_000_000]]`.

Questions: does the "MB of Gaussians" figure match the size of `splat.ply`? Why is `ckpt.pt`
about three times larger? (Hint:
[knowledge.md §8.6](knowledge.md#86-adam).)

<details><summary>Example result (reference run IMG_9205)</summary>

59 floats per Gaussian. Opacities 0.004 / 0.141 / 0.999 and largest axis 0.021 / 0.059 / 0.267
(SfM units) at the 10th / 50th / 90th percentiles. The Gaussians alone match the size of
`splat.ply`; for IMG_9175, 2,836,043 Gaussians × 59 floats × 4 bytes ≈ 669.3 MB, and its
`splat.ply` is 669,307,626 bytes. The checkpoint also holds Adam's two running averages per
number, plus training bookkeeping.
</details>

---

## 5. Explain it back

Without looking, explain how one image is rendered from a splat, in under a minute. Then check
whether you mentioned:

- each Gaussian's position, shape (scales + rotation → covariance), opacity and SH color
- `exp` and `sigmoid` converting the stored values
- projecting each Gaussian through w2c and K into a 2D ellipse
- sorting front to back
- blending: opacity × falloff, weighted by the transmittance of everything in front
- the background color filling whatever light is left
- that every step is smooth, which is why it can be trained by gradient descent
