# Foundational knowledge

The ideas that the pipeline and GIF walkthroughs build on: how a camera turns 3D into pixels, how
3D is recovered from pixels, what 3D models are made of, and how the pipeline's optimizers work.

Each section starts with a **Used in** line naming the walkthroughs that depend on it. You can read
this file straight through first, or jump here when a walkthrough links to a section.

Two related concept files go deeper on specific topics:

- [gaussians.md](gaussians.md): what a 3D Gaussian is and how a splat is rendered.
- [evaluation.md](evaluation.md): how the splat is scored, and why scores can mislead.

**Paths** in this file are written relative to the project root (the folder that contains
`scripts_unified/`). **Reference runs** are the four videos the pipeline was developed on
(IMG_9175, IMG_9176, IMG_9205, IMG_9207); their numbers are examples, and your own data will give
different ones.

---

## Contents

1. [An image is an array of numbers](#1-an-image-is-an-array-of-numbers)
2. [The pinhole camera and the matrix K](#2-the-pinhole-camera-and-the-matrix-k)
3. [Lens distortion and undistortion](#3-lens-distortion-and-undistortion)
4. [Camera pose: where the camera is and which way it points](#4-camera-pose-where-the-camera-is-and-which-way-it-points)
5. [Triangulation and reprojection error](#5-triangulation-and-reprojection-error)
6. [Scale is unknown](#6-scale-is-unknown)
7. [Point clouds, normals and meshes](#7-point-clouds-normals-and-meshes)
8. [Optimization basics](#8-optimization-basics)
9. [Explain it back](#9-explain-it-back)

---

## Exercise setup

Exercises run in a Python session (for example a scratch notebook) using the pipeline's
environment. Run this block once per session. It finds the project root from wherever the
notebook is saved, and picks the first processed video in `data_unified/`. Every exercise only
reads files.

```python
from pathlib import Path
ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "scripts_unified").is_dir())
DATA = ROOT / "data_unified"
VIDEOS = sorted(p.name for p in DATA.iterdir()
                if p.is_dir() and not p.name.startswith("_")) if DATA.is_dir() else []
VIDEO = VIDEOS[0] if VIDEOS else None
print("project root:", ROOT, "| videos:", VIDEOS, "| using:", VIDEO)
```

Exercises marked **Needs: no data** run anywhere. The others need pipeline outputs for at least
one video. Without them, read the example results instead.

---

## 1. An image is an array of numbers

**Used in:** all stages.

OpenCV loads a color image as an array of shape `(height, width, 3)` of 8-bit integers (0–255),
in **B, G, R** order (not R, G, B). A 1080 × 1920 portrait frame is `(1920, 1080, 3)`: rows
first, then columns. Grayscale images have one channel. Most of the pipeline converts pixel
values to floats between 0 and 1 before doing arithmetic.

Two consequences come up again and again:

- **Pixel coordinates** are written $(u, v)$: $u$ counts columns to the right, $v$ counts rows
  down. Array indexing is the other way round: `img[v, u]`.
- **Resizing** an image changes every distance measured in pixels. That matters for the camera
  matrix (§2).

---

## 2. The pinhole camera and the matrix K

**Used in:** SfM, dense, splat training, GIF rendering.

An ideal camera is a **pinhole**: every ray of light passes through one point, the camera center,
and lands on the image plane behind it. Put the camera at the origin looking down its own +z axis,
with x to the right and y down (the convention COLMAP and gsplat use). A point at
$(X_c, Y_c, Z_c)$ in front of the camera lands on pixel $(u, v)$:

$$
u = f_x \frac{X_c}{Z_c} + c_x, \qquad v = f_y \frac{Y_c}{Z_c} + c_y
$$

In plain English: divide by depth (farther things look smaller), scale by the focal length
measured in pixels ($f_x, f_y$), then shift to the image center $(c_x, c_y)$, called the
**principal point**.

The same thing written as a matrix:

$$
K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix},
\qquad
\begin{bmatrix} u \\ v \\ 1 \end{bmatrix} \sim K \begin{bmatrix} X_c \\ Y_c \\ Z_c \end{bmatrix}
$$

In plain English: multiply the camera-space point by $K$, then divide by the third number (the
depth) to get pixel coordinates. The $\sim$ means "equal after that division". $K$ holds the
camera's **intrinsics**: properties of the lens and sensor that don't change when the camera
moves.

**Resizing changes K.** If an image shrinks from width $W$ to $w$ and height $H$ to $h$:

$$
f_x' = f_x \cdot \frac{w}{W}, \quad c_x' = c_x \cdot \frac{w}{W}, \qquad
f_y' = f_y \cdot \frac{h}{H}, \quad c_y' = c_y \cdot \frac{h}{H}
$$

In plain English: halve the image and every distance in pixels halves too, including the focal
length and the center. The splat trains at half resolution, so both the training code and the GIF
script scale K this way (`K[0] *= w / W` scales the first row, `K[1] *= h / H` the second).

---

## 3. Lens distortion and undistortion

**Used in:** SfM, dense, splat training, GIF rendering.

A real phone lens bends light slightly, so straight lines near the image edges can look curved.
SfM therefore uses COLMAP's **OPENCV** camera model, which adds radial ($k_1, k_2$) and tangential
($p_1, p_2$) distortion to the pinhole model. With $x = X_c/Z_c$, $y = Y_c/Z_c$ and
$r^2 = x^2 + y^2$:

$$
\begin{aligned}
x_d &= x\,(1 + k_1 r^2 + k_2 r^4) + 2 p_1 x y + p_2 (r^2 + 2x^2) \\
y_d &= y\,(1 + k_1 r^2 + k_2 r^4) + p_1 (r^2 + 2y^2) + 2 p_2 x y \\
u &= f_x x_d + c_x, \qquad v = f_y y_d + c_y
\end{aligned}
$$

In plain English: before scaling to pixels, points are pushed slightly toward or away from the
image center, more so the farther out they are (radial), plus a small sideways shift if the lens
isn't perfectly parallel to the sensor (tangential).

**Undistortion** uses those solved values to resample each image so that it behaves like an ideal
**PINHOLE** camera, which has only $f_x, f_y, c_x, c_y$. The dense stage, the splat and the GIF
all use undistorted images. Undistortion can change the image size slightly.

**Reference run (IMG_9205):** SfM found $f_x = 876.3$, $f_y = 882.8$, $c_x = 540$, $c_y = 960$,
$k_1 = -0.0050$, $k_2 = 0.0012$, $p_1 = -0.00064$, $p_2 = 0.00011$. The distortion values are tiny
because the phone already corrects most lens distortion in software. The undistorted frames are
1080 × **1923**, not 1080 × 1920.

---

## 4. Camera pose: where the camera is and which way it points

**Used in:** SfM, the mesh crop, splat training, GIF rendering.

The **pose** (the **extrinsics**) says where a camera is and which way it points. COLMAP stores,
for each image, a rotation $R$ and translation $\mathbf t$ that move a world point into that
camera's coordinates:

$$
\mathbf{X}_c = R\,\mathbf{X}_w + \mathbf{t}
\qquad\Longleftrightarrow\qquad
\begin{bmatrix}\mathbf{X}_c\\1\end{bmatrix} =
\underbrace{\begin{bmatrix} R & \mathbf{t} \\ 0 & 1 \end{bmatrix}}_{\text{w2c}}
\begin{bmatrix}\mathbf{X}_w\\1\end{bmatrix}
$$

In plain English: to see the world from a camera, rotate the world by $R$ and shift it by
$\mathbf t$ until the camera sits at the origin looking down +z. The 4 × 4 matrix is the
**world-to-camera** transform, `w2c`. pycolmap calls it `cam_from_world` and returns the top
3 × 4 part, `[R | t]`; the code pads it to 4 × 4.

The camera's position in the world (its **center**) and its viewing direction follow from that:

$$
\mathbf{C} = -R^\top \mathbf{t}, \qquad \mathbf{d} = \text{third row of } R
$$

In plain English: the center is the one world point that maps to the camera origin, and the
viewing direction is the world direction that becomes the camera's "straight ahead" (+z) axis.
pycolmap provides both as `projection_center()` and `viewing_direction()`. The SfM stage writes
every camera center to `sfm/camera_path.csv`.

Putting §2–4 together, a world point reaches a pixel in three steps: **pose** (world → camera),
**distortion** (OPENCV model only), **K** (camera → pixels). Call the whole chain $\pi$:

$$
\mathbf{x} = \pi(K, R, \mathbf t, \mathbf X_w)
$$

### Exercise K1: read K and a pose yourself

**Needs:** setup block · pycolmap · an `sfm` output · reads only

```python
import csv, numpy as np, pycolmap
rec = pycolmap.Reconstruction(str(DATA / VIDEO / "sfm" / "undistorted" / "sparse"))
cam = next(iter(rec.cameras.values()))
print(cam.model.name, cam.width, cam.height)
print("K =\n", np.round(cam.calibration_matrix(), 2))

im = sorted(rec.images.values(), key=lambda i: i.name)[8]           # the 9th frame by name
pose = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
M = pose.matrix()                                                   # 3x4 [R | t]
R, t = M[:, :3], M[:, 3]
print(im.name, "camera center =", np.round(-R.T @ t, 4))

rows = csv.DictReader(open(DATA / VIDEO / "sfm" / "camera_path.csv"))
row = next(r for r in rows if r["name"] == im.name)
print("camera_path.csv          =", [round(float(row[k]), 4) for k in "xyz"])
```

The `callable(...)` check handles pycolmap versions where `cam_from_world` is a method rather
than a property.

Questions: do the two centers agree? (Undistortion changes the pixels, not the poses.) Is $c_x$
close to half the width?

<details><summary>Example result and answers</summary>

The camera is `PINHOLE` (this is the undistorted model). The two centers agree to every printed
digit, because `camera_path.csv` is computed from the same poses. $c_x$ is at or very near half
the width, as expected for a phone camera.
</details>

---

## 5. Triangulation and reprojection error

**Used in:** SfM (the main quality number), the mesh's normal orientation.

If the same physical point is seen in two or more frames with known poses, the rays from each
camera center through its pixel should meet at the point. Finding that 3D point is
**triangulation**. Measurements are noisy, so the rays never meet exactly. Instead, SfM picks the
point whose projections land closest to where it was actually seen. The miss distance is the
**reprojection error**:

$$
e_{ij} = \big\lVert \pi(K, R_i, \mathbf t_i, \mathbf X_j) - \mathbf x_{ij} \big\rVert
$$

In plain English: project 3D point $\mathbf X_j$ into image $i$ with the camera model $\pi$ (§4),
and measure in pixels how far that lands from the spot $\mathbf x_{ij}$ where the feature was
detected.

The **mean reprojection error** over all observations is SfM's main quality number. Under about
1 px is good: points project back to within a pixel of where they were seen. The reference runs
were all between 0.44 and 0.64 px.

Each 3D point also has a **track**: the list of images that saw it. A point seen in many images
is confirmed from many viewpoints, so it's more trustworthy than one seen in only two.

### Exercise K2: reproject one point by hand

**Needs:** setup block · pycolmap · an `sfm` output · reads only

This repeats, for one observation, what bundle adjustment does millions of times: project a 3D
point through the OPENCV camera model and compare with where it was detected.

```python
import numpy as np, pycolmap
rec = pycolmap.Reconstruction(str(DATA / VIDEO / "sfm" / "sparse_best"))
cam = next(iter(rec.cameras.values()))
fx, fy, cx, cy, k1, k2, p1, p2 = cam.params
pid, p = next(iter(rec.points3D.items()))
el = p.track.elements[0]                       # first image that saw this point
im = rec.images[el.image_id]
pose = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
M = pose.matrix()                              # 3x4 [R | t]
Xc = M[:, :3] @ p.xyz + M[:, 3]                # world -> camera
x, y = Xc[0] / Xc[2], Xc[1] / Xc[2]
r2 = x*x + y*y
radial = 1 + k1*r2 + k2*r2*r2
xd = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x)
yd = y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y
u, v = fx*xd + cx, fy*yd + cy
obs = im.points2D[el.point2D_idx].xy
print(f"point {pid} seen in {p.track.length()} images; first: {im.name}")
print(f"projected ({u:.2f}, {v:.2f})  observed ({obs[0]:.2f}, {obs[1]:.2f})  "
      f"error {np.hypot(u - obs[0], v - obs[1]):.3f} px")
print(f"COLMAP's stored mean error for this point: {p.error:.3f} px")
```

Question: set `k1 = k2 = p1 = p2 = 0` and run it again. How much does ignoring the lens
distortion move the projection, and is that more or less than the reprojection error?

<details><summary>Example result (reference run IMG_9205)</summary>

Point 1016, seen in 28 images, with an error of 0.31 px in the first one. COLMAP's stored mean
for that point was 0.314 px.
</details>

---

## 6. Scale is unknown

**Used in:** SfM, mesh, splat (every distance in the pipeline).

From photos alone, a small room filmed up close looks the same as a big room filmed from far
away. SfM therefore recovers shape and camera positions only **up to an unknown scale**, plus an
arbitrary position and rotation of the whole scene. All distances in this pipeline are in these
arbitrary "SfM units", not meters, and the axes don't necessarily line up with "up".

A distance can only be compared with other distances in the same reconstruction. To get real
units you'd need a known length in the scene.

---

## 7. Point clouds, normals and meshes

**Used in:** SfM, dense, mesh. (Gaussians, the splat's representation, are in
[gaussians.md](gaussians.md).)

- A **point cloud** is a list of 3D positions, usually with colors. SfM gives a **sparse** one
  (only distinctive, well-matched points). The dense stage gives a **dense** one (most visible
  surfaces).
- A **normal** is a unit vector at a point, perpendicular to the surface there, pointing
  "outward", toward the side the cameras saw. Surface reconstruction needs normals, and they must
  point consistently.
- A **mesh** is a set of vertices joined into triangles. It's **watertight** if it has no holes or
  open edges, so that it encloses a volume.

---

## 8. Optimization basics

**Used in:** SfM (geometric verification, bundle adjustment), mesh (the crop, Poisson), splat
training.

Almost every stage solves a problem of the form "find the numbers that make some error as small as
possible". This section covers the few tools the pipeline uses to do that.

### 8.1 Objective and loss

An **objective** (or **loss**) is a single number that measures how wrong the current guess is.
Optimizing means changing the unknowns $\theta$ to make it small:

$$
\theta^\ast = \arg\min_\theta \; L(\theta)
$$

In plain English: $\theta^\ast$ is the set of values with the lowest loss. Examples in the
pipeline: total squared reprojection error (SfM), distance from all cameras' viewing lines (the
mesh crop), and how different a render is from a photo (the splat).

### 8.2 Least squares

The most common loss is a **sum of squared errors**. When each error is a linear function of the
unknowns, $\mathbf{r} = A\theta - \mathbf b$, there's a direct solution:

$$
\min_\theta \lVert A\theta - \mathbf b\rVert^2
\quad\Longrightarrow\quad
A^\top A\,\theta = A^\top \mathbf b
$$

In plain English: setting the slope of the loss to zero gives a small linear system (the
**normal equations**) that can be solved in one step. The mesh stage uses this to find the point
all cameras were looking at
([04_poisson_mesh.md §3](full_pipeline/04_poisson_mesh.md#3-crop-to-the-subject)).

When the errors depend **non-linearly** on the unknowns, as reprojection error does (it divides by
depth and applies rotations), there's no one-step solution. Solvers start from a guess, make a
local linear approximation, solve that, and repeat until the loss stops dropping. **Bundle
adjustment** in SfM works this way.

### 8.3 Outliers and robust losses

Squaring makes large errors count a lot: one wrong match 100 px off adds as much as 10,000 matches
1 px off. A **robust loss** $\rho$ grows more slowly for large errors, so a few bad measurements
can't dominate:

$$
\min_\theta \sum_k \rho\big(r_k(\theta)^2\big)
$$

In plain English: instead of adding up the squared errors directly, pass each through a function
that flattens out for large values. Common choices are the Huber and Cauchy losses. Bundle
adjustment uses this form; which $\rho$ COLMAP applies by default hasn't been checked for these
docs.

### 8.4 RANSAC

When many measurements are plain wrong (not just noisy), a robust loss isn't enough. **RANSAC**
("random sample consensus") separates good measurements from bad ones:

1. Pick the smallest random sample that can define a model (2 points for a line).
2. Fit the model to that sample.
3. Count how many of *all* the measurements agree with it within a tolerance (the **inliers**).
4. Repeat many times and keep the model with the most inliers.
5. Refit to all of those inliers.

In plain English: a model fit to a sample of only good measurements will agree with all the other
good ones, while a model fit to a bad sample won't agree with much. SfM uses RANSAC to keep only
the feature matches that agree with one camera motion
([02_structure_from_motion.md §3](full_pipeline/02_structure_from_motion.md#3-matching-and-geometric-verification)).

### Exercise K3: least squares vs RANSAC

**Needs:** no data · numpy

```python
import numpy as np
rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 100)
y = 2 * x + 1 + rng.normal(0, 0.3, 100)          # true line: slope 2, intercept 1
bad = rng.choice(100, 40, replace=False)
y[bad] = rng.uniform(-10, 30, 40)                # 40% of the points are wrong
A = np.c_[x, np.ones_like(x)]
print("least squares on all points: slope %.2f, intercept %.2f"
      % tuple(np.linalg.lstsq(A, y, rcond=None)[0]))

best = None
for _ in range(200):                             # RANSAC
    i, j = rng.choice(100, 2, replace=False)
    if x[i] == x[j]:
        continue
    m = (y[j] - y[i]) / (x[j] - x[i]); b = y[i] - m * x[i]
    inliers = np.abs(y - (m * x + b)) < 1.0
    if best is None or inliers.sum() > best.sum():
        best = inliers
m, b = np.linalg.lstsq(A[best], y[best], rcond=None)[0]
print("RANSAC: %d inliers, refit slope %.2f, intercept %.2f" % (best.sum(), m, b))
```

Question: why does RANSAC find a few more than 60 inliers, when exactly 60 points are on the
line?

<details><summary>Result and answer</summary>

```
least squares on all points: slope 1.21, intercept 6.06
RANSAC: 62 inliers, refit slope 2.00, intercept 0.97
```

Two of the random "wrong" points happened to land within 1.0 of the true line, so they count as
inliers. Points that agree with the model by chance are harmless: they're close to the line
anyway.
</details>

### 8.5 Gradient descent and backpropagation

When there are millions of unknowns (a splat has tens of millions of numbers), solving equations
directly is impossible. **Gradient descent** takes many small steps downhill instead:

$$
\theta \leftarrow \theta - \eta\, \nabla_\theta L
$$

In plain English: the **gradient** $\nabla_\theta L$ says, for every unknown, which direction
increases the loss and how steeply. Step each unknown a little the opposite way. The
**learning rate** $\eta$ sets the step size: too large and it overshoots, too small and it barely
moves.

**Backpropagation** is how the gradient is computed. The loss is built from a chain of simple
operations (project, blend, subtract, average). PyTorch records that chain as it runs, then
applies the chain rule backwards through it (`loss.backward()`) to get the gradient for every
unknown in one pass.

### 8.6 Adam

The splat uses **Adam**, a version of gradient descent that adapts the step size for each unknown:

$$
\begin{aligned}
\mathbf m &\leftarrow \beta_1 \mathbf m + (1 - \beta_1)\,\mathbf g, \qquad
\mathbf v \leftarrow \beta_2 \mathbf v + (1 - \beta_2)\,\mathbf g^2 \\
\theta &\leftarrow \theta - \eta\, \frac{\hat{\mathbf m}}{\sqrt{\hat{\mathbf v}} + \epsilon}
\end{aligned}
$$

In plain English: $\mathbf g$ is the gradient. Adam keeps a running average of it ($\mathbf m$,
momentum: keep moving in a consistent direction) and a running average of its square
($\mathbf v$, how large the gradients usually are). Dividing by $\sqrt{\mathbf v}$ makes the step
roughly the same size whether that unknown's gradients are tiny or huge. $\hat{\mathbf m}$ and
$\hat{\mathbf v}$ are the averages corrected for starting at zero. PyTorch's defaults are
$\beta_1 = 0.9$, $\beta_2 = 0.999$; the splat code sets $\epsilon = 10^{-15}$.

**A practical consequence:** Adam stores two extra numbers ($m$ and $v$) per unknown. That's why
the splat checkpoint `ckpt.pt` is about three times the size of the exported `splat.ply`.

### 8.7 Learning-rate schedules

A fixed learning rate makes the unknowns jitter around the best value instead of settling. A
**schedule** lowers it over time. The splat shrinks the position learning rate exponentially:

$$
\eta(t) = \eta_0 \cdot 0.01^{\,t / T}
$$

In plain English: at step $t$ out of $T$, the rate has fallen to $0.01^{t/T}$ of where it started:
1% by the last step. Big moves early, fine adjustments at the end.

### 8.8 Storing values that must stay in a range

Some unknowns have limits: a size must be positive, an opacity must be between 0 and 1. Gradient
descent doesn't know about limits. The trick is to store an unconstrained number and convert it:

$$
\text{size} = e^{s}, \qquad \text{opacity} = \sigma(\hat o) = \frac{1}{1 + e^{-\hat o}}
$$

In plain English: `exp` turns any number into a positive one, and the **sigmoid** $\sigma$
squashes any number into 0–1. The optimizer can move $s$ and $\hat o$ anywhere, and the converted
values always stay valid. The inverse of the sigmoid is the **logit**, $\log\frac{p}{1-p}$, used
to set a starting opacity.

### Exercise K4: fit one 1D Gaussian with Adam

**Needs:** no data · torch (CPU is fine)

This is splat training in miniature: one blob with a center, a width (stored as a log) and an
opacity (stored as a logit), fit to a target curve with an L1 loss and Adam.

```python
import torch
x = torch.linspace(-3, 3, 200)
target = 0.8 * torch.exp(-0.5 * ((x - 1.0) / 0.5) ** 2)    # center 1.0, width 0.5, opacity 0.8
mu = torch.tensor(0.0, requires_grad=True)
log_s = torch.tensor(0.0, requires_grad=True)               # width = exp(log_s)
logit_o = torch.tensor(0.0, requires_grad=True)             # opacity = sigmoid(logit_o)
opt = torch.optim.Adam([mu, log_s, logit_o], lr=0.05)
for step in range(501):
    pred = torch.sigmoid(logit_o) * torch.exp(-0.5 * ((x - mu) / torch.exp(log_s)) ** 2)
    loss = (pred - target).abs().mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print(f"step {step:3d}  loss {loss.item():.4f}  center {mu.item():.3f}  "
              f"width {torch.exp(log_s).item():.3f}  opacity {torch.sigmoid(logit_o).item():.3f}")
```

Questions: the loss gets small by step 100 but then wobbles instead of falling to zero. Why? What
would a learning-rate schedule (§8.7) change?

<details><summary>Result and answer</summary>

```
step   0  loss 0.1959  center 0.050  width 0.951  opacity 0.488
step 100  loss 0.0012  center 1.006  width 0.503  opacity 0.798
step 200  loss 0.0019  center 1.002  width 0.499  opacity 0.800
step 300  loss 0.0017  center 1.005  width 0.500  opacity 0.800
step 400  loss 0.0015  center 0.992  width 0.500  opacity 0.800
step 500  loss 0.0022  center 1.005  width 0.500  opacity 0.800
```

With a fixed learning rate, every step has roughly the same size, so the center keeps hopping
back and forth around 1.0 instead of settling. Shrinking the learning rate over time would make
the steps smaller and let it settle.
</details>

---

## 9. Explain it back

Without looking, explain each of these out loud, then check against the list.

- **How a 3D point becomes a pixel.** Did you mention: world → camera with the pose ($R$,
  $\mathbf t$), dividing by depth, scaling by focal length and shifting by the principal point
  ($K$), and lens distortion for a real camera?
- **Where the camera is.** Did you mention: $\mathbf C = -R^\top\mathbf t$, and that the viewing
  direction is the camera's +z axis in world terms?
- **Reprojection error.** Did you mention: project the triangulated point back into each image,
  measure the pixel distance to the detected feature, and that under about 1 px on average is
  good?
- **Why there are no meters.** Did you mention: photos alone can't tell a small, close scene from
  a big, far one?
- **RANSAC vs least squares.** Did you mention: least squares is pulled off by outliers; RANSAC
  fits to small random samples, keeps the model most measurements agree with, then refits to
  those?
- **Gradient descent with Adam.** Did you mention: the gradient from backpropagation, a step
  against it, per-unknown step sizes from running averages, a shrinking learning rate, and
  `exp`/`sigmoid` to keep values valid?
