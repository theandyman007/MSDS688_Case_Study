# 00 · Overview: from a phone video to a mesh and a splat

What the pipeline in `scripts_unified/` does, in one picture, before the stage-by-stage
walkthroughs. It also introduces the four reference videos used as examples throughout, and how
the way a video is filmed changes what comes out.

**Paths** are relative to the project root (the folder that contains `scripts_unified/`).
**Reference runs** are the four videos the pipeline was developed on; their numbers are examples,
and your own data will give different ones.

---

## Contents

1. [The big picture](#1-the-big-picture)
2. [Why build two outputs](#2-why-build-two-outputs)
3. [The reference dataset](#3-the-reference-dataset)
4. [How filming affects the result](#4-how-filming-affects-the-result)
5. [How to read the walkthroughs](#5-how-to-read-the-walkthroughs)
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

## 1. The big picture

A video is a stack of 2D pictures. To get 3D out of it, the pipeline has to work out, for a
selection of frames, **where the phone was and which way it pointed**. Once the camera positions
are known, scene points seen in several frames can be located in 3D. Two different 3D models are
then built from that:

```
 source/videos/<video>.MOV
        │
        ▼
 Stage 0  frames   keep the sharpest frame in each of 200 time windows        (OpenCV, CPU)
        │          → 200 JPEGs
        ▼
 Stage 1  sfm      find features, match them, solve camera poses + lens,       (pycolmap)
        │          triangulate sparse 3D points, undistort the frames
        │          → camera poses, tens of thousands of 3D points, undistorted images
        │
        ├──────────────────────────────┐
        ▼                              ▼
 (dense, optional)                 Stage 2B splat                               (gsplat, GPU)
   depth map per frame,              start one Gaussian per sparse point,
   fused into millions of points     train them to reproduce the photos
        │                            → splat.ply + held-out image scores
        ▼
 Stage 2A mesh                                                                 (Open3D, CPU)
   crop, clean, estimate normals,
   Screened Poisson surface
   → mesh.ply / mesh.obj
```

| Stage | Walkthrough | Code |
|---|---|---|
| 0 frames | [01_sharp_frames.md](01_sharp_frames.md) | `scripts_unified/stage0_frames.py` |
| 1 sfm | [02_structure_from_motion.md](02_structure_from_motion.md) | `scripts_unified/stage1_sfm.py` |
| dense (optional) | [03_dense_reconstruction.md](03_dense_reconstruction.md) | `scripts_unified/stage_dense.py` |
| 2A mesh | [04_poisson_mesh.md](04_poisson_mesh.md) | `scripts_unified/stage2a_mesh.py` |
| 2B splat | [05_gaussian_splatting.md](05_gaussian_splatting.md) | `scripts_unified/stage2b_splat.py` |
| (control) | [06_run_control.md](06_run_control.md) | `scripts_unified/run_control.py`, `paths.py` |

Every stage writes to `data_unified/<video>/<stage>/`. A separate script, `make_gifs.py`, turns a
trained splat into a GIF next to the original frames ([gif.md](../gif.md)).

---

## 2. Why build two outputs

They answer different questions:

| | Photogrammetry mesh (2A) | Gaussian splat (2B) |
|---|---|---|
| What it is | A surface made of triangles | Millions of soft, semi-transparent colored blobs |
| Built by | Fitting a surface to points (geometry only) | Optimizing blobs until renders match the photos |
| Good at | Measurable, editable shape; works in any 3D tool | Photorealistic views, fine detail, reflections, thin structures |
| Weak at | Fine detail and texture, thin or shiny things | Isn't a clean surface; needs a splat viewer; can't easily be measured |
| Judged by | Shape and completeness (looked at by eye) | Held-out image scores: PSNR, SSIM, LPIPS ([evaluation.md](../evaluation.md)) |

Both are built from the **same camera poses**, so the comparison is about the two
representations, not about different inputs.

---

## 3. The reference dataset

The four videos the pipeline was developed and run on. You won't have these files; they're here so
the numbers in the walkthroughs have a context.

| Video | Resolution | fps | Frames | Length | Filming pattern |
|---|---|---|---|---|---|
| IMG_9175 | 1080 × 1920 | 59.9 | 7,359 | 122.8 s | Inward orbit: three full circles around a centerpiece, 5–10 ft away, camera pointed at it |
| IMG_9176 | 2160 × 3840 (4K) | 30.0 | 5,477 | 182.7 s | Inward orbit, as above |
| IMG_9205 | 1080 × 1920 | 30.0 | 606 | 20.2 s | Outward perimeter loop: walking along the walls of a room, camera pointed across the center at the opposite wall |
| IMG_9207 | 1080 × 1920 | 30.0 | 425 | 14.2 s | 180° arc: walking a half circle around the scene while filming it |

All four are portrait (taller than wide). Where each stage ran, from the `platform` field of each
stage's `settings.json`:

| Video | frames | sfm | dense | mesh | splat |
|---|---|---|---|---|---|
| IMG_9175 | Windows | Windows | not run | Windows | Windows |
| IMG_9176 | Colab | Colab (GPU) | Colab (GPU) | Windows (sparse); Colab (dense, `runs/mesh-dense/`) | Windows |
| IMG_9205 | Windows | Windows | not run | Windows | Windows |
| IMG_9207 | Windows | Windows | not run | Windows | Windows |

"Windows" is a laptop with an RTX 3070 (8 GB). Every run used the default settings (200 windows,
30,000 splat steps, and so on), so results sit in the default folders
`data_unified/<video>/<stage>/`. The one exception is the dense mesh, which went to
`runs/mesh-dense/` because its source isn't the default
([06_run_control.md §4](06_run_control.md#4-where-results-go-folder-labels)).

### Exercise 0.A: see what each run recorded

**Needs:** setup block · any pipeline output · reads only

```python
import json
for v in VIDEOS:
    for st in ["frames", "sfm", "dense", "mesh", "splat"]:
        p = DATA / v / st / "settings.json"
        if p.exists():
            r = json.loads(p.read_text())
            print(f"{v} {st:6s} {r['status']:9s} {r['platform'][:7]:8s} "
                  f"{r['started_at']} -> {r['finished_at']}")
```

Question: which stage took the longest for each video, and which machine ran it?

<details><summary>Example result (reference runs)</summary>

Splat training was the longest stage on every video except IMG_9176, where the Colab dense stage
(about 72 minutes for patch match plus fusion) was longer. The longest single stage was IMG_9175's
splat, at about 79 minutes on the laptop. The IMG_9176 stages run on Colab show `Linux` as the
platform.
</details>

---

## 4. How filming affects the result

The pipeline's defaults make assumptions about how the video was filmed. The reference videos used
three different patterns, and the differences show up in the results.

**Inward orbit** (IMG_9175, IMG_9176): the camera circles the subject, always pointed at it. Every
camera looks toward the same middle, and the subject sits **inside** the ring of cameras. This is
the case the pipeline's mesh crop is designed for, and it worked.

**Outward perimeter loop** (IMG_9205): walking along the walls of a room, pointing across it. The
cameras still all look toward the middle of the room, but the subject, the walls, lies **outside**
the ring of cameras. The mesh crop kept a sphere around the middle and threw away almost all of
the walls: 153 of 29,949 points survived
([04_poisson_mesh.md §3](04_poisson_mesh.md#3-crop-to-the-subject)).

**180° arc** (IMG_9207): a half circle around the scene while filming it. The viewing directions
converge on a point in front of the cameras, and most scene points lay closer to that point than
the cameras were, so the crop kept 44,415 of 45,535 points.

**Video length** matters too. The frame stage always keeps 200 frames, whatever the length:

| Video | Length | Video frames per kept frame | Time between kept frames |
|---|---|---|---|
| IMG_9175 | 123 s | 36.8 | about 0.6 s |
| IMG_9176 | 183 s | 27.4 | about 0.9 s |
| IMG_9205 | 20 s | 3.0 | about 0.1 s |
| IMG_9207 | 14 s | 2.1 | about 0.07 s |

Short videos give near-identical neighboring frames. That didn't hurt SfM, but it made the splat's
held-out scores look much better than they are
([evaluation.md §6](../evaluation.md#6-why-the-scores-can-mislead)).

---

## 5. How to read the walkthroughs

Each stage file has the same layout:

1. **Purpose, code, input and output** at the top.
2. **The flow**: what the code does, step by step, naming the functions in `scripts_unified/`.
3. **The ideas**: the math, each formula followed by "In plain English". Foundational ideas link
   to [knowledge.md](../knowledge.md), [gaussians.md](../gaussians.md) and
   [evaluation.md](../evaluation.md).
4. **Settings** and what changing them does.
5. **Reference results** from the four videos.
6. **Exercises** that read the saved outputs. Each says what it needs. The example results are
   hidden in collapsible blocks so you can try first.
7. **Explain it back**: a checklist for explaining the stage without notes.

Function names are given instead of line numbers, because line numbers change whenever the code
does. Search the file for `def <name>` to find one.

---

## 6. Explain it back

Without looking, explain the whole pipeline in under a minute. Then check whether you mentioned:

- keeping the sharpest frame from each of 200 time windows
- SfM: matching features between frames to solve every camera's position and direction, plus
  sparse 3D points
- that the same camera poses feed both outputs
- the mesh: a surface fitted through the points
- the splat: Gaussians trained until their renders match the photos
- what each output is good and bad at
- one way the filming pattern or video length changed the reference results
