# 04 · Stage 2A: Poisson mesh

**Purpose:** fit a continuous triangle surface to the points.
**Code:** `scripts_unified/stage2a_mesh.py`, using Open3D 0.20.0. **Runs:** CPU.
**Input:** `sfm/sparse_best/` (always, for the camera poses), plus `dense/fused.ply` when
`source = "dense"`.
**Output:** `mesh/mesh.ply`, `mesh/mesh.obj`, `mesh/summary.json`, `settings.json`.

**Before this:** [02_structure_from_motion.md](02_structure_from_motion.md);
[knowledge.md](../knowledge.md) §4 (camera centers and viewing directions), §7 (point clouds,
normals, meshes) and §8.2 (least squares).

---

## Contents

1. [The flow](#1-the-flow)
2. [Load the points](#2-load-the-points)
3. [Crop to the subject](#3-crop-to-the-subject)
4. [Remove outliers](#4-remove-outliers)
5. [Normals](#5-normals)
6. [Screened Poisson surface reconstruction](#6-screened-poisson-surface-reconstruction)
7. [Trim and clean](#7-trim-and-clean)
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

`run` takes the points through six steps:

```
load points ─► crop to subject ─► remove outliers ─► normals ─► Screened Poisson ─► trim + clean
    (§2)            (§3)               (§4)            (§5)          (§6)               (§7)
```

The mesh can be built from the SfM points (`source = "sparse"`, the default: fast and rough) or
from the dense cloud (`source = "dense"`, which needs the dense stage). Each source has its own
defaults (`scripts_unified/paths.py`, `DEFAULTS`):

| Setting | sparse | dense | Used in |
|---|---|---|---|
| `roi_scale` | 1.0 | 1.0 | crop (§3) |
| `voxel` | 0 (off) | 0.005 | downsampling (§4) |
| `nb_neighbors` | 20 | 20 | outliers (§4) |
| `std_ratio` | 2.0 | 3.0 | outliers (§4) |
| `normal_knn` | 30 | 30 | normals (§5), sparse only |
| `depth` | 6 | 10 | Poisson (§6) |
| `density_quantile` | 0.05 | 0.1 | trim (§7) |
| `min_cluster_frac` | 0.01 | 0.01 | trim (§7) |

---

## 2. Load the points

`load_points` always loads the SfM model, to get the camera centers and viewing directions.

- **sparse:** it uses the SfM points and their colors. For each point it also adds up the unit
  vectors from the point toward every camera that saw it (the `toward` vector). That vector is used
  later to orient the normals (§5).
- **dense:** it loads `fused.ply`, which already has normals.

---

## 3. Crop to the subject

`crop_to_subject` keeps only points within a sphere around the estimated subject. The far
background, and stray points triangulated far away, would otherwise distort the surface.

**Finding the center.** It looks for the point closest to all the cameras' viewing axes. Each
camera $i$ defines a line through its center $\mathbf C_i$ along its viewing direction
$\mathbf{d}_i$. The squared distance from a point $\mathbf{c}$ to that line is
$\lVert Q_i(\mathbf{c} - \mathbf C_i)\rVert^2$, with

$$
Q_i = I - \mathbf{d}_i \mathbf{d}_i^\top
$$

In plain English: $Q_i$ removes the part of a vector that runs along the camera's viewing
direction, leaving only the sideways part, which is the distance from the line.

Minimizing the total over all cameras is a linear least-squares problem
([knowledge.md §8.2](../knowledge.md#82-least-squares)), solved in one step as a 3 × 3 system:

$$
\mathbf{c}^\ast = \arg\min_{\mathbf{c}} \sum_i \lVert Q_i(\mathbf{c} - \mathbf C_i)\rVert^2
\quad\Longrightarrow\quad
\Big(\sum_i Q_i\Big)\,\mathbf{c}^\ast = \sum_i Q_i\, \mathbf C_i
$$

In plain English: find the single point that all the cameras were looking at most directly, as a
least-squares compromise between all the viewing lines.

**The radius:**

$$
r = \texttt{roi\_scale} \times \operatorname{median}_i \lVert \mathbf C_i - \mathbf{c}^\ast \rVert
$$

In plain English: by default, keep everything at most as far from the center as a typical camera
is.

### The assumption, and when it fails

That radius assumes the subject is **inside** the ring of cameras, as in an inward orbit. The
reference runs show what happens when it isn't:

| Video | Filming | Crop radius | Scene-point distance from center (10th / 50th / 90th percentile) | Points kept |
|---|---|---|---|---|
| IMG_9175 | inward orbit | 3.83 | 1.92 / 2.92 / 11.11 | 68,065 / 94,773 |
| IMG_9176 | inward orbit | 3.87 | 1.63 / 2.51 / 8.93 | 72,157 / 94,681 |
| IMG_9205 | outward perimeter loop | 3.91 | 6.48 / 8.41 / 10.63 | **153 / 29,949** |
| IMG_9207 | 180° arc | 8.18 | 3.15 / 4.66 / 5.92 | 44,415 / 45,535 |

For IMG_9175, IMG_9176 and IMG_9207, most points lie inside the radius, as the crop assumes. The
far 10% of IMG_9175 and IMG_9176 (background) is dropped, which is what the crop is for.

**IMG_9205 was filmed the other way around:** walking along the walls and pointing the camera
across the room at the opposite wall. The center estimate still works: the cameras all point at the
middle of the room (the median cosine between each camera's viewing direction and the direction to
the center is 0.99, where 1.0 means dead-on). But the subject, the walls, lies **outside** the ring
of cameras. The typical point is 8.4 units from the center while the cameras are 3.9 away. The
sphere holds only the empty middle of the room: 153 points. The mesh built from the 146 that
survived outlier removal (1,926 vertices) doesn't represent the room.

Raising `roi_scale` makes the crop keep the walls:

| `roi_scale` | 1 | 1.5 | 2 | 2.5 | 3 | 4 |
|---|---|---|---|---|---|---|
| IMG_9205 points kept | 153 | 1,144 | 9,613 | 25,208 | 27,453 | 28,046 |

A mesh with a larger `roi_scale` hasn't been run, so whether it gives a good room surface is
untested. It would be saved in its own folder, `runs/mesh-roi3.0/mesh/` for `roi_scale = 3`
([06_run_control.md §4](06_run_control.md#4-where-results-go-folder-labels)).

### Exercise 4.A: reproduce the crop and try other `roi_scale` values

**Needs:** setup block · numpy, pycolmap · an `sfm` output · reads only

```python
import numpy as np, pycolmap
for v in VIDEOS:
    model = DATA / v / "sfm" / "sparse_best"
    if not model.exists():
        continue
    rec = pycolmap.Reconstruction(str(model))
    ims = list(rec.images.values())
    C = np.array([im.projection_center() for im in ims])
    d = np.array([im.viewing_direction() for im in ims])
    Q = np.eye(3) - d[:, :, None] * d[:, None, :]
    c = np.linalg.solve(Q.sum(0), np.einsum("nij,nj->i", Q, C))
    r = np.median(np.linalg.norm(C - c, axis=1))
    X = np.array([p.xyz for p in rec.points3D.values()])
    dist = np.linalg.norm(X - c, axis=1)
    to_c = (c - C) / np.linalg.norm(c - C, axis=1, keepdims=True)
    print(f"{v}: radius {r:.2f} | median cos(view, to-center) {np.median((to_c * d).sum(1)):.2f}"
          f" | point distance 10/50/90 %: {np.round(np.percentile(dist, [10, 50, 90]), 2)}")
    print("   kept at roi_scale 1 / 1.5 / 2 / 3 / 4:",
          [int((dist <= s * r).sum()) for s in (1, 1.5, 2, 3, 4)], "of", len(X))
```

Question: in each video, is the median point distance smaller or larger than the radius? What
does that say about where the subject was relative to the cameras?

<details><summary>Example result (reference runs)</summary>

The radius, percentiles and points kept match the two tables above. For IMG_9205 the median point
distance (8.41) is more than twice the radius (3.91): the subject was outside the camera ring. For
the others it's smaller than the radius.
</details>

---

## 4. Remove outliers

`remove_outliers`. For dense points, it first **voxel-downsamples**: space is divided into cubes of
side `voxel`, and the points in each cube are replaced by their average. That evens out the density
and cuts the point count. (It's off for sparse, because it would break the link between points and
their `toward` vectors.)

Then **statistical outlier removal**. For each point $i$, let $\bar{d}_i$ be its mean distance to
its `nb_neighbors` nearest neighbors, and let $\mu$ and $\sigma$ be the mean and standard deviation
of all the $\bar{d}_i$. Point $i$ is kept if

$$
\bar{d}_i \le \mu + \texttt{std\_ratio} \cdot \sigma
$$

In plain English: a point whose neighbors are unusually far away, compared with how far apart
points typically are, is probably a stray, a wrong triangulation floating in space. Lower
`std_ratio` removes more.

---

## 5. Normals

`orient_normals`. Poisson (§6) needs every point to have a normal, all pointing consistently
outward.

- **dense:** the normals from `fused.ply` are used as they are.
- **sparse:** Open3D estimates a normal for each point by fitting a plane to its `normal_knn` = 30
  nearest neighbors (the direction in which the neighbors vary least). A fitted plane has two
  possible normal directions, $\pm\mathbf{n}$, so the code flips each one to face the cameras that
  saw the point:

$$
\mathbf{n}_j \leftarrow
\begin{cases}
-\mathbf{n}_j & \text{if } \mathbf{n}_j \cdot \mathbf{v}_j < 0 \\
\ \ \,\mathbf{n}_j & \text{otherwise}
\end{cases}
\qquad
\mathbf{v}_j = \sum_{i \in \text{track}(j)} \frac{\mathbf C_i - \mathbf X_j}{\lVert \mathbf C_i - \mathbf X_j \rVert}
$$

In plain English: $\mathbf{v}_j$ (the `toward` vector from §2) points from the 3D point toward the
cameras that saw it. A surface can only be seen from its front side, so the normal should point
roughly toward those cameras. If it points away (negative dot product), turn it around.

---

## 6. Screened Poisson surface reconstruction

`poisson` calls Open3D's `create_from_point_cloud_poisson`.

**The idea.** Imagine an **indicator function** $\chi$ that is one value inside the object and
another outside. Its gradient $\nabla\chi$ is zero everywhere except at the surface, where it's
perpendicular to the surface. That's exactly what the normals describe. So the oriented points give
samples of the gradient, as a vector field $\mathbf{V}$. Then find the $\chi$ whose gradient best
matches $\mathbf{V}$:

$$
\min_\chi \int \lVert \nabla\chi(\mathbf{x}) - \mathbf{V}(\mathbf{x}) \rVert^2 \, d\mathbf{x}
\;+\; \alpha \sum_{\mathbf{p} \in \text{points}} \big(\chi(\mathbf{p}) - \tfrac{1}{2}\big)^2
$$

In plain English: the first term asks for a smooth inside/outside function whose edges line up
with the normals. The second ("screening") term pulls the surface to pass through the actual points
rather than just near them. The mesh is the boundary where $\chi$ crosses its middle value. (The
code doesn't set $\alpha$, so Open3D's default is used.) Minimizing the first term alone leads to
the Poisson equation $\Delta\chi = \nabla\cdot\mathbf{V}$, which gives the method its name.

**Octree depth.** $\chi$ is solved on an **octree**, a grid that is fine only near the points.
`depth` sets how fine it gets:

$$
\text{finest cell} \approx \frac{1.1 \times \text{largest extent of the point cloud}}{2^{\texttt{depth}}}
$$

In plain English: each extra level of depth halves the smallest cell. Depth 6 gives 64 cells across
the scene; depth 10 gives 1,024. Detail finer than a cell can't appear in the mesh. (The 1.1 is
Open3D's default padding around the points.)

Poisson always produces a **closed** surface, even where there were no points. Where data is
missing, it invents a smooth bulge, which is why the next step trims.

---

## 7. Trim and clean

`trim`:

1. **Density trim.** Open3D returns a **density** for every vertex, which is higher where more
   input points supported it. The lowest fraction is removed:

   $$
   \text{remove vertex } k \quad\text{if}\quad \rho_k < Q_{\texttt{density\_quantile}}(\rho)
   $$

   In plain English: $Q_q$ is the $q$-quantile, so with $q = 0.05$ the 5% least-supported
   vertices go. Those are mostly the invented bulges where there was no data.
2. Crop the mesh to the point cloud's bounding box.
3. Remove degenerate and duplicate triangles, duplicate vertices and non-manifold edges.
4. **Small pieces:** group triangles into connected pieces and drop every piece with fewer than
   `min_cluster_frac` × (triangles in the largest piece). The default of 0.01 drops pieces under
   1% of the largest.

After trimming, the mesh is open where the bulges were cut off, so **the meshes aren't
watertight**. That's expected: watertight would mean keeping the invented parts.

---

## 8. Reference results

From each `mesh/summary.json`:

| Video / source | Loaded | After crop | After outliers | Vertices | Triangles | Pieces |
|---|---|---|---|---|---|---|
| IMG_9175 sparse | 94,773 | 68,065 | 66,560 | 6,225 | 12,218 | 9 |
| IMG_9176 sparse | 94,681 | 72,157 | 70,640 | 5,602 | 10,983 | 9 |
| IMG_9176 **dense** | 1,900,675 | 1,056,588 | 893,987 | 1,243,402 | 2,453,984 | 2 |
| IMG_9205 sparse | 29,949 | **153** | 146 | 1,926 | 3,689 | 1 |
| IMG_9207 sparse | 45,535 | 44,415 | 43,370 | 4,514 | 8,846 | 3 |

For dense, "after outliers" is after voxel downsampling and outlier removal together.

Sparse meshes at depth 6 are coarse (64 cells across): a rough shape, not detail. The IMG_9176
dense mesh, at depth 10 with ~900k points, has over 200 times as many vertices. That's the clearest
sparse-vs-dense comparison in the reference data.

### Exercise 4.B: compare a sparse and a dense mesh

**Needs:** setup block · open3d · a video with both a default mesh and a dense mesh
(`runs/mesh-dense/mesh/`) · reads only

```python
import open3d as o3d
v = next((v for v in VIDEOS if (DATA / v / "runs" / "mesh-dense" / "mesh" / "mesh.ply").exists()),
         None)
if v is None:
    print("No dense mesh found; use the reference numbers below.")
else:
    for p in [DATA / v / "mesh" / "mesh.ply", DATA / v / "runs" / "mesh-dense" / "mesh" / "mesh.ply"]:
        m = o3d.io.read_triangle_mesh(str(p))
        ext = m.get_axis_aligned_bounding_box().get_max_extent()
        print(p.relative_to(DATA), len(m.vertices), "vertices", len(m.triangles),
              "triangles | extent", round(ext, 2), "| watertight", m.is_watertight())
```

Use the formula in §6 to work out the finest cell size of each. (The formula uses the point cloud's
extent; the mesh's extent is close enough.)

Question: what does that cell size mean for the smallest detail each mesh can show? Open both in
MeshLab or Blender and check.

<details><summary>Example result (reference run IMG_9176)</summary>

The sparse mesh spans 6.62 units and the dense one 5.79, so the finest cells are about
1.1 × 6.62 / 64 ≈ 0.11 and 1.1 × 5.79 / 1,024 ≈ 0.006 units. Neither is watertight.
</details>

---

## 9. Explain it back

Without looking, explain this stage in under two minutes. Then check whether you mentioned:

- cropping to a sphere around the point all cameras look at, found by least squares
- why the crop fails when the subject is outside the camera ring (the IMG_9205 example), and
  `roi_scale` as the fix
- statistical outlier removal: points with unusually distant neighbors
- normals from local plane fits, flipped to face the cameras that saw each point
- Poisson: an inside/outside function whose gradient matches the normals; the surface is its
  middle level; screening pulls it onto the points
- octree depth setting the finest detail (64 vs 1,024 cells across)
- trimming low-density vertices because Poisson invents surface where there's no data
- why the result isn't watertight
