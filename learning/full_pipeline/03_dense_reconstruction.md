# 03 · Dense reconstruction (optional)

**Purpose:** turn the sparse points into millions of points by computing a depth for most pixels.
It's only needed for the **dense mesh**; the splat doesn't use it.
**Code:** `scripts_unified/stage_dense.py`. **Runs:** NVIDIA GPU only. On Colab it uses
`pycolmap-cuda12` (the only route that has been run). Locally it would call the official COLMAP
Windows CUDA program, which is written but untested.
**Input:** `sfm/undistorted/`.
**Output:** `data_unified/<video>/dense/fused.ply` (+ `fused.ply.vis`).
**Off by default.** Of the reference videos, only IMG_9176 has a dense run.

**Before this:** [02_structure_from_motion.md](02_structure_from_motion.md);
[knowledge.md §7](../knowledge.md#7-point-clouds-normals-and-meshes) (point clouds and normals).

---

## Contents

1. [The flow](#1-the-flow)
2. [Patch-match stereo](#2-patch-match-stereo)
3. [Fusion](#3-fusion)
4. [Settings](#4-settings)
5. [Reference result](#5-reference-result)
6. [Explain it back](#6-explain-it-back)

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

SfM only triangulates distinctive, well-matched spots, so large areas of the scene have no points.
Dense reconstruction estimates a depth for (nearly) every pixel of every image, using the camera
poses SfM already found. `run` does this:

1. **Timing test** (`timing_test: True`): build a scratch workspace, run one photometric pass on
   3 reference images spread over the sequence (`timing_refs`), and print a rough estimate of the
   full run. The code assumes two passes when geometric consistency is on:

   $$
   \text{estimate (h)} = \frac{t_{\text{per image}} \times n_{\text{images}} \times n_{\text{passes}}}{3600}
   $$

   In plain English: time per image, times the number of images, times the number of passes.
   For the reference IMG_9176 run: 13.3 s × 200 × 2 / 3600 ≈ 1.5 h estimated; the actual
   patch match took 4,115 s ≈ 1.1 h.
2. **Workspace:** `make_workspace` copies the undistorted images and model, and checks that the
   image count matches the registered count.
3. **Patch-match stereo:** compute a depth map and a normal map for every image (§2).
4. **Fusion:** merge all depth maps into one point cloud, `fused.ply` (§3).
5. **Delete the workspace** (`delete_workspace: True`): the depth and normal maps take several GB.
   Only `fused.ply` is kept.

---

## 2. Patch-match stereo

For each **reference image**, COLMAP estimates, for every pixel, a depth and a surface normal: a
small tilted plane in 3D. A candidate plane is scored by projecting the pixel's surrounding patch
into nearby **source images** and comparing the appearance with normalized cross-correlation:

$$
\text{NCC}(p, q) = \frac{\sum_k (p_k - \bar{p})(q_k - \bar{q})}{\sqrt{\sum_k (p_k - \bar{p})^2 \,\sum_k (q_k - \bar{q})^2}}
$$

In plain English: compare two small patches pixel by pixel after removing each patch's average
brightness and contrast. The score is 1 when they match perfectly and around 0 when they're
unrelated. Removing brightness makes it robust to exposure changes between frames.

Searching every depth for every pixel would be far too slow. **PatchMatch** starts each pixel with
a random plane, then repeatedly:

- **propagates:** a pixel tries its neighbor's plane, because neighboring pixels usually lie on the
  same surface, and
- **refines:** it tries small random changes to its own plane.

Good guesses spread across the image quickly.

With `geom_consistency: True`, a second **geometric** pass also requires that the depth maps of
different images agree with each other in 3D. That removes many errors from the first,
**photometric** pass.

---

## 3. Fusion

**Fusion** walks through the depth maps and groups pixels from different images that land on the
same 3D spot with agreeing depth and normal. Each group that enough images support becomes one
output point, with averaged position, color and normal. `fused.ply.vis` records which images
contributed to each point. Unlike the sparse points, the fused points come **with normals**, which
the dense mesh uses directly.

---

## 4. Settings

| Setting | Default | Effect |
|---|---|---|
| `max_image_size` | 1000 | Longest image side used for depth maps. Lower is faster and uses less memory but captures less detail. |
| `geom_consistency` | True | Adds the geometric pass (cleaner, about twice the time). |
| `cache_gb` | (8 in the reference run) | Memory cache; affects speed only. |
| `timing_test` | True | Runs the estimate first. |
| `delete_workspace` | True | Deletes depth and normal maps after a successful fusion. |

---

## 5. Reference result

IMG_9176, Colab GPU:

| Timing test | Patch match | Fusion | Fused points | Size |
|---|---|---|---|---|
| 13.3 s per image per pass | 4,115 s (69 min) | 194 s | 1,900,675 | ~128 MB |

That's about 20 times the 94,681 sparse points.

`scripts_unified/SETUP.md` (§6, §9) and `scripts_unified/summary.md` still say dense hasn't been
run. This IMG_9176 run shows the Colab `pycolmap-cuda12` route working. The local COLMAP route is
still untested.

### Exercise 3.A: sparse vs dense, side by side

**Needs:** setup block · open3d · a video with a `dense` output · reads only (opens a 3D viewer
window)

```python
import open3d as o3d
v = next((v for v in VIDEOS if (DATA / v / "dense" / "fused.ply").exists()), None)
if v is None:
    print("No dense output found; see the reference numbers in §5.")
else:
    dense = o3d.io.read_point_cloud(str(DATA / v / "dense" / "fused.ply"))
    sparse = o3d.io.read_point_cloud(str(DATA / v / "sfm" / "sparse_points.ply"))
    print(v, "| dense:", len(dense.points), "points | normals", dense.has_normals(),
          "| colors", dense.has_colors())
    print(v, "| sparse:", len(sparse.points), "points | normals", sparse.has_normals())
    o3d.visualization.draw_geometries([dense.voxel_down_sample(0.01)])
```

Questions: which areas does the dense cloud fill in that the sparse cloud leaves empty? Which areas
does it still miss? (Look at plain walls, shiny surfaces, and things seen in only a few frames.)

---

## 6. Explain it back

Without looking, explain this stage in under a minute. Then check whether you mentioned:

- why it's needed (sparse points miss most surfaces) and that it's only for the dense mesh
- a depth and normal per pixel, as a small tilted plane
- scoring a plane by comparing patches across images with NCC, and why NCC ignores brightness
- PatchMatch: random start, propagate from neighbors, refine
- the geometric pass checking agreement between depth maps
- fusion merging depth maps into one cloud with normals
- that it needs an NVIDIA GPU and took about 1.2 hours in the reference run
