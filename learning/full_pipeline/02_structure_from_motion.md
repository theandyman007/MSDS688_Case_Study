# 02 · Stage 1: structure from motion

**Purpose:** find each frame's camera pose and the lens parameters, plus a sparse set of 3D points.
**Code:** `scripts_unified/stage1_sfm.py`, using pycolmap 4.2.1 (Python bindings for COLMAP).
**Runs:** CPU locally on Windows; GPU on Colab with `pycolmap-cuda12`.
**Input:** the `frames/` folder.
**Output:** `data_unified/<video>/sfm/` (each file is explained in §6).

**Before this:** [knowledge.md](../knowledge.md) §2–6 (camera model, pose, triangulation,
reprojection error, scale) and §8.2–8.4 (least squares, robust losses, RANSAC).

---

## Contents

1. [The flow](#1-the-flow)
2. [Features: SIFT](#2-features-sift)
3. [Matching and geometric verification](#3-matching-and-geometric-verification)
4. [Incremental mapping and bundle adjustment](#4-incremental-mapping-and-bundle-adjustment)
5. [Undistortion](#5-undistortion)
6. [What's in the sfm folder](#6-whats-in-the-sfm-folder)
7. [Settings](#7-settings)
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

**Structure from motion** (SfM) recovers the 3D structure of a scene, and the camera's motion
through it, from overlapping photos. `run_sfm` calls these in order:

1. `prepare_frames` copies the frames into `sfm/images/`. With `n_frames` set (quick test), only
   the first $n$ are copied. They're taken **consecutively**, not every $k$-th frame, so neighbors
   still overlap.
2. `extract` finds SIFT features in every image (§2) and stores them in `database.db`.
   `CameraMode.SINGLE` tells COLMAP that all frames come from one camera, so it solves **one**
   shared set of lens parameters instead of 200.
3. `match` matches features between selected pairs of frames and verifies each pair
   geometrically (§3).
4. `map_incremental` builds the 3D model one image at a time (§4).
5. `pick_best` keeps the model with the most registered images. If matching breaks somewhere,
   COLMAP can produce several disconnected models.
6. `save_outputs` writes the model, a PLY of the points, and the undistorted images (§5).
7. `export_metrics` writes `metrics.json` and `camera_path.csv`.

---

## 2. Features: SIFT

SIFT finds **keypoints**: small image patches that stand out, like corners and blobs, at several
sizes. Each keypoint gets a 128-number **descriptor** that summarizes the gradient directions
around it. The descriptor is built to stay similar when the same spot is seen from a different
distance, at a different rotation or under different brightness. Two frames that both see the same
corner of a picture frame should produce keypoints with similar descriptors.

Reference runs, average keypoints per image (read from `database.db`): 12,363 (IMG_9175), 10,621
(IMG_9176), 3,650 (IMG_9205) and 5,943 (IMG_9207). Plain walls give few keypoints, which is one
reason IMG_9205, filmed in a room, has the fewest.

---

## 3. Matching and geometric verification

For a pair of frames, each descriptor in one image is matched with its nearest descriptor in the
other. Many of those matches are wrong. **Geometric verification** keeps only matches that agree
with a single rigid camera motion. For two views of a static scene, true matches
$x_1 \leftrightarrow x_2$ satisfy the **epipolar constraint**:

$$
\tilde{x}_2^\top F\, \tilde{x}_1 = 0
$$

In plain English: once you know how camera 2 sits relative to camera 1 (captured in the 3 × 3
**fundamental matrix** $F$), a point in image 1 can only appear along one specific line in image 2.
($\tilde{x}$ means the pixel written as $(u, v, 1)$.) COLMAP fits $F$, or a related model, with
**RANSAC** ([knowledge.md §8.4](../knowledge.md#84-ransac)): fit to small random samples of
matches, keep the fit that the most matches agree with, and discard the rest as outliers.

**Which pairs get matched.** Matching every pair of 200 frames would be 19,900 pairs. Because the
frames come from one continuous walk, the code uses **sequential matching**, which pairs each frame
only with frames that come after it in name order, with `overlap = 20`.

What actually happened is different from what "overlap 20" suggests. Reading `database.db` in the
reference runs shows each frame paired with the frames exactly **1, 2, 4, 8, 16, 32, 64 and 128**
positions later, and with no others: 1,345 pairs per video. That's the pattern of COLMAP's
`quadratic_overlap` option, which is on by default in pycolmap 4.2.1. Frames 3, 5, 6, 7 or 9–15
apart were never compared directly. Why the consecutive pairs up to 20 aren't there hasn't been
confirmed in the pycolmap source. It didn't hurt the reference runs (all 200 frames registered in
every video), but it's worth checking if a video fails to register (Exercise 2.A).

Of the 1,345 pairs, the number that passed verification was 928 (IMG_9175), 976 (IMG_9176), 1,118
(IMG_9205) and 1,253 (IMG_9207).

### Exercise 2.A: which pairs were matched?

**Needs:** setup block · an `sfm` output · reads only (`database.db` is opened read-only,
`mode=ro`)

```python
import sqlite3, collections
db = (DATA / VIDEO / "sfm" / "database.db").resolve()
con = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
order = {i: int(n[6:10]) for i, n in con.execute("SELECT image_id, name FROM images")}
gaps = collections.Counter()
for (pid,) in con.execute("SELECT pair_id FROM matches"):
    i2 = pid % 2147483647; i1 = (pid - i2) // 2147483647   # COLMAP's pair_id encoding
    a, b = sorted((order[i1], order[i2]))
    gaps[b - a] += 1
verified = con.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows > 0").fetchone()[0]
con.close()
print("gap between frame numbers -> number of pairs:", sorted(gaps.items()))
print("pairs matched:", sum(gaps.values()), "| verified:", verified)
```

Image IDs in the database don't follow frame order (`frame_0000` isn't ID 1), which is why the code
converts IDs to frame numbers through the names (`frame_0123.jpg` → 123) first.

Question: with only these gaps, how many matching "hops" does it take to link frame 0 to frame 199?
Why does that make the chain of poses robust even without the 3–20 neighbors?

<details><summary>Example result (reference runs) and answer</summary>

Gaps 1, 2, 4, 8, 16, 32, 64 and 128 only; 1,345 pairs matched in each video.

Any gap can be written as a sum of powers of two, so frame 0 reaches frame 199 in 5 hops
(128 + 64 + 4 + 2 + 1), and no two of the 200 frames are more than 7 hops apart. The long-gap pairs also tie distant parts of the walk together directly,
which limits how much small errors can pile up along the chain.
</details>

---

## 4. Incremental mapping and bundle adjustment

`incremental_mapping` builds the model like a jigsaw puzzle:

1. Pick a starting pair of frames with many verified matches and a wide enough **baseline** (the
   cameras far enough apart to triangulate well). Solve their relative pose and triangulate their
   shared points.
2. **Register** the next image: find which of its features match already-triangulated 3D points,
   and solve its pose from those 2D–3D correspondences. This is the **PnP** problem
   ("perspective-n-point").
3. **Triangulate** new points that this image shares with registered images.
4. **Bundle adjustment (BA):** refine all poses, all points and the lens parameters together.
5. Filter out observations with large errors, and repeat from step 2 until no more images can be
   added.

Bundle adjustment solves:

$$
\min_{\{R_i, \mathbf t_i\},\, \{\mathbf X_j\},\, K} \;\; \sum_{(i,j)\ \text{observed}} \rho\Big( \big\lVert \pi(K, R_i, \mathbf t_i, \mathbf X_j) - \mathbf x_{ij} \big\rVert^2 \Big)
$$

In plain English: adjust every camera pose, every 3D point and the lens model at once so that,
summed over every time a point was seen in an image, the projected point lands as close as possible
to the detected feature. It's a non-linear least-squares problem
([knowledge.md §8.2](../knowledge.md#82-least-squares)), and $\rho$ is a robust loss that keeps a
few bad matches from dominating ([§8.3](../knowledge.md#83-outliers-and-robust-losses)).

Each 3D point keeps a **track**: the list of images (and feature indices) that saw it. In the
reference runs the median track length was 4 for IMG_9175 and IMG_9176, and 7 for IMG_9205 and
IMG_9207: the short videos' near-duplicate frames see the same points many times.

### Exercise 2.B: plot the camera path

**Needs:** setup block · matplotlib · an `sfm` output · reads only

```python
import csv, matplotlib.pyplot as plt
vids = [v for v in VIDEOS if (DATA / v / "sfm" / "camera_path.csv").exists()]
fig = plt.figure(figsize=(3 * len(vids), 3.5))
for k, v in enumerate(vids):
    rows = list(csv.DictReader(open(DATA / v / "sfm" / "camera_path.csv")))
    x = [float(r["x"]) for r in rows]; z = [float(r["z"]) for r in rows]
    a = fig.add_subplot(1, len(vids), k + 1)
    a.plot(x, z, "-", lw=0.8); a.plot(x[0], z[0], "go"); a.plot(x[-1], z[-1], "rs")
    a.set_title(v); a.set_aspect("equal")
plt.tight_layout(); plt.show()
```

This plots x against z (a top-down view, if y is roughly "up"). SfM's axes are arbitrary
([knowledge.md §6](../knowledge.md#6-scale-is-unknown)), so if a path looks flattened, try the
other pairs of axes. Green is the first frame, red the last.

Question: does each path match how the video was filmed? In the reference runs: three loops for
the inward orbits, a loop around the room for IMG_9205, and a half circle for IMG_9207.

### Exercise 2.C: track lengths

**Needs:** setup block · numpy, pycolmap · an `sfm` output · reads only

```python
import numpy as np, pycolmap
for v in VIDEOS:
    model = DATA / v / "sfm" / "sparse_best"
    if not model.exists():
        continue
    rec = pycolmap.Reconstruction(str(model))
    tl = np.array([p.track.length() for p in rec.points3D.values()])
    print(v, "median", int(np.median(tl)), "mean", round(tl.mean(), 1), "max", tl.max(),
          "| points seen in only 2 images:", int((tl == 2).sum()))
```

Question: why is a point seen in only 2 images less trustworthy than one seen in 10?

<details><summary>Answer</summary>

Two rays always meet somewhere (or nearly), so a wrong match seen in two images can still produce
a plausible-looking point. Each extra image is an independent check: a wrong point would have to
project onto a matching feature in every one of them.
</details>

---

## 5. Undistortion

`pycolmap.undistort_images` uses the solved OPENCV lens model to resample every registered image
into an ideal PINHOLE image ([knowledge.md §3](../knowledge.md#3-lens-distortion-and-undistortion)).
It writes the images plus a copy of the model with PINHOLE cameras to `sfm/undistorted/`. The dense
stage and the splat read **only** this folder.

---

## 6. What's in the sfm folder

| File or folder | What it is |
|---|---|
| `images/` | Copies of the frames that COLMAP reads. |
| `database.db` | SQLite database: cameras, images, keypoints, descriptors, raw matches and verified pairs. Large (121 MB for IMG_9205). |
| `sparse/0/` | The raw model as the mapper wrote it (one numbered folder per model found). |
| `sparse_best/` | The largest model, in COLMAP's binary format: `cameras.bin` (lens), `images.bin` (poses and 2D features), `points3D.bin` (3D points with color, error and track), plus `frames.bin` and `rigs.bin` (COLMAP 4 additions for multi-camera rigs; here one camera). |
| `sparse_points.ply` | The 3D points as a colored point cloud that any viewer can open. |
| `undistorted/` | PINHOLE images and model (`images/`, `sparse/`). COLMAP also creates `stereo/` subfolders and `run-colmap-*.sh` scripts here, ready for its own dense command line. The pipeline doesn't use them, so `stereo/depth_maps/` stays empty. |
| `summary.txt` | Human-readable summary: models found, registered/total, points, observations, mean error, unregistered frames. |
| `metrics.json` | The same numbers plus timings, settings and the camera parameters. |
| `camera_path.csv` | Each camera center (`name`, `x`, `y`, `z`), in name order. |
| `settings.json` | The run record ([06_run_control.md §3](06_run_control.md#3-running-a-stage-and-the-settingsjson-record)). |

When there's only one model, `sparse/0/` and `sparse_best/` hold the same thing.

---

## 7. Settings

| Setting | Default | Effect |
|---|---|---|
| `n_frames` | all | Use only the first $n$ frames (quick test uses 30). |
| `camera_model` | `OPENCV` | The lens model solved for ([knowledge.md §3](../knowledge.md#3-lens-distortion-and-undistortion)). |
| `overlap` | 20 | Sequential matching window (see the caveat in §3). |

---

## 8. Reference results

| Video | Registered | 3D points | Mean reproj. error | Extract | Match | Map | Machine |
|---|---|---|---|---|---|---|---|
| IMG_9175 | 200 / 200 | 94,773 | 0.465 px | 221 s | 808 s | 410 s | Windows CPU |
| IMG_9176 | 200 / 200 | 94,681 | 0.441 px | 18 s | 168 s | 263 s | Colab GPU |
| IMG_9205 | 200 / 200 | 29,949 | 0.580 px | 129 s | 168 s | 384 s | Windows CPU |
| IMG_9207 | 200 / 200 | 45,535 | 0.635 px | 119 s | 372 s | 697 s | Windows CPU |

All four registered every frame into a single model. Feature extraction took 221 s on the Windows
CPU (IMG_9175) and 18 s on Colab (IMG_9176), with the same frame size (1080 × 1920). That's
consistent with GPU SIFT on Colab, where `metrics.json` records `has_cuda: true`. These are
different scenes, so it isn't a controlled speed comparison.

**SfM worked when:** all or nearly all frames registered, into one model, with a mean reprojection
error under about 1 px, and a camera path (Exercise 2.B) that looks like how the video was filmed.

---

## 9. Explain it back

Without looking, explain this stage in under two minutes. Then check whether you mentioned:

- SIFT keypoints and descriptors, and what they're robust to
- matching nearest descriptors, then RANSAC with the epipolar constraint to remove wrong matches
- sequential matching, and which pairs were actually compared
- incremental mapping: a starting pair, then registering one image at a time with PnP
- triangulating new points as images are added
- bundle adjustment: refining all poses, points and the lens together to minimize reprojection
  error
- undistortion to PINHOLE images for the later stages
- how to tell SfM worked
