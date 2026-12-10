# 08 · Explaining the pipeline

Practice for explaining the whole pipeline to someone else in your own words. There's no script
to memorize here: instead, each section lists the points a good explanation covers and gives you a
prompt to practice with. Say it out loud, then check the list.

**Before this:** files 00–07. The per-stage "Explain it back" lists at the end of each file are
the building blocks; this file puts them together.

---

## 1. The short version (about 30 seconds)

**Prompt:** someone asks "what did you build?"

A good answer covers:

- the input: one phone video of a scene
- picking sharp frames from it
- working out where the camera was for each frame (structure from motion)
- building two 3D models from those camera positions: a triangle mesh and a Gaussian splat
- one line on what each is good for (mesh: shape and geometry; splat: realistic views)

---

## 2. The longer version (about 2 minutes)

**Prompt:** someone with a technical background asks "how does it work?"

Cover each stage with its key idea and one number from the reference runs:

| Stage | Key idea to get across | A number that makes it concrete |
|---|---|---|
| Frames | sharpest frame per time window, by Laplacian variance | 200 frames, whatever the video length |
| SfM | features matched across frames; RANSAC removes bad matches; cameras added one at a time; bundle adjustment minimizes reprojection error | 0.44–0.64 px mean error; every frame registered |
| Mesh | crop, clean, orient normals toward the cameras, Poisson inside/outside function, trim invented surface | depth 6 = 64 cells across, so the sparse mesh is coarse |
| Splat | one Gaussian per point, then render → compare → adjust for 30,000 steps; split and prune blobs | ~30k–95k starting Gaussians grew to ~0.4–2.8 million |
| Evaluation | every 8th frame hidden from training, then scored | PSNR / SSIM / LPIPS, read with the caveats |

Then one caveat: for example, why the short videos' high PSNR is misleading.

---

## 3. Explaining a single idea in depth

Pick one per practice session. Explain it in under a minute without looking, then check the list
in the file linked.

| Idea | Checklist |
|---|---|
| How a 3D point becomes a pixel | [knowledge.md §9](../knowledge.md#9-explain-it-back) |
| RANSAC, gradient descent, Adam | [knowledge.md §9](../knowledge.md#9-explain-it-back) |
| Sharpness and windows | [01_sharp_frames.md §6](01_sharp_frames.md#6-explain-it-back) |
| Incremental mapping and bundle adjustment | [02_structure_from_motion.md §9](02_structure_from_motion.md#9-explain-it-back) |
| Patch-match stereo | [03_dense_reconstruction.md §6](03_dense_reconstruction.md#6-explain-it-back) |
| Poisson surface reconstruction | [04_poisson_mesh.md §9](04_poisson_mesh.md#9-explain-it-back) |
| Rendering a splat | [gaussians.md §5](../gaussians.md#5-explain-it-back) |
| Training a splat | [05_gaussian_splatting.md §9](05_gaussian_splatting.md#9-explain-it-back) |
| Scoring a splat | [evaluation.md §7](../evaluation.md#7-explain-it-back) |
| How runs are managed | [06_run_control.md §8](06_run_control.md#8-explain-it-back) |

---

## 4. Likely questions

Try answering each before reading the answer.

<details><summary>"How does it know where the camera was?"</summary>

The same physical spot appears in several frames. Only one set of camera positions (up to scale)
makes all those sightings consistent. Bundle adjustment finds it by minimizing reprojection error.
</details>

<details><summary>"Is it to scale?"</summary>

No. Photos alone can't tell a small room from a big one. You'd need a known length in the scene.
</details>

<details><summary>"Why 200 frames and not the whole video?"</summary>

Neighboring video frames are nearly identical. 200 sharp frames give enough overlap while keeping
SfM and training manageable. For very short videos, 200 is actually too many: neighbors become
near-duplicates.
</details>

<details><summary>"Why does the mesh look so rough?"</summary>

The default mesh uses the sparse points at Poisson depth 6, only 64 cells across. The dense mesh
(reference IMG_9176) has over 200 times as many vertices.
</details>

<details><summary>"What happened to the room mesh (IMG_9205)?"</summary>

The crop assumes the cameras circle the subject. Filming outward along the walls puts the subject
outside the camera ring, so the crop removed it.
</details>

<details><summary>"Why is the short video's PSNR so high?"</summary>

Its test frames are about 0.1 s from training frames, so they're nearly copies. Its LPIPS is
actually the worst of the four.
</details>

<details><summary>"Is the splat just memorizing the photos?"</summary>

It's fit to the training photos, but the held-out views were never shown to it and it still
reproduces them. Far from the recorded camera path, quality drops.
</details>

<details><summary>"Why use both a mesh and a splat?"</summary>

A mesh is a clean surface you can measure, edit and 3D-print. A splat looks far more realistic but
isn't a surface.
</details>

<details><summary>"Why do you need a GPU?"</summary>

The splat renders and updates millions of Gaussians tens of thousands of times, and dense stereo
computes a depth for every pixel of every frame. SfM and the mesh run fine on a CPU (SfM's feature
extraction is faster on a GPU).
</details>

<details><summary>"Isn't the GIF's right side just the video again?"</summary>

No. It's rendered from the 3D model, which stores only Gaussians, no images. See
[gif.md §9](../gif.md#9-explain-it-back).
</details>

---

## 5. Self-test

1. Explain the whole pipeline in 30 seconds, then in 2 minutes, recording yourself if you can.
2. Compare with §1 and §2. What did you leave out?
3. Pick the idea you explained least clearly, reread its section, and try again the next day.
