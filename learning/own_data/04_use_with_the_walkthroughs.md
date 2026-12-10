# 04 · Use your data with the walkthroughs

Once [03_check_your_data.md](03_check_your_data.md) shows complete stages, the exercises in the
walkthroughs run on your data with no changes.

---

## 1. Which video the exercises use

Every walkthrough with exercises starts with the same setup block. It finds the project root from
wherever your notebook is, and picks videos from `data_unified/`:

```python
VIDEOS = sorted(...)                 # every processed video in data_unified/
VIDEO = VIDEOS[0] if VIDEOS else None   # the first one, alphabetically
```

- Exercises that loop over `VIDEOS` cover all your videos.
- Exercises that use `VIDEO` use the first one. To study a different video, run the setup block,
  then set it yourself, for example `VIDEO = "patio"` (the folder name in `data_unified/`).

The setup block skips folders starting with `_`, such as `_quick_test/`, so quick-test outputs are
never picked up.

---

## 2. Exercises that need something extra

| Exercise | Needs |
|---|---|
| [01 · 1.A](../full_pipeline/01_sharp_frames.md#exercise-1a-how-far-apart-are-the-saved-frames), [gif · GIF4](../gif.md#exercise-gif4-find-the-frames-for-a-time-range) | The original video file still in `source/videos/` (to read its frame rate). |
| [03 · 3.A](../full_pipeline/03_dense_reconstruction.md#exercise-3a-sparse-vs-dense-side-by-side) | A video with a `dense` output. |
| [04 · 4.B](../full_pipeline/04_poisson_mesh.md#exercise-4b-compare-a-sparse-and-a-dense-mesh) | A video with both a default mesh and a dense mesh in `runs/mesh-dense/`. |
| [gif · GIF2](../gif.md#exercise-gif2-is-the-gif-frame-the-same-as-the-evaluation-image), [gif · GIF5](../gif.md#exercise-gif5-see-the-bias) | The local NVIDIA GPU environment. These **overwrite** `gif/side_by_side.gif`. |
| [gif · GIF3](../gif.md#exercise-gif3-read-back-what-was-saved) | A GIF made by `make_gifs.py`. |
| Anything loading `ckpt.pt` ([gaussians.md G1](../gaussians.md#exercise-g1-look-inside-a-trained-splat), [gif · GIF1](../gif.md#exercise-gif1-check-the-size-claim)) | Enough RAM for the checkpoint (several GB for a long video). |

Exercises marked **Needs: no data** work without any outputs. The [README](../README.md#exercise-index)
lists every exercise.

---

## 3. Reading your numbers next to the reference numbers

Your results will differ from the reference runs. When they do, the walkthroughs tell you what
drives each number:

| Number | Depends mostly on | Where it's explained |
|---|---|---|
| Frames per window, time between frames | Video length and frame rate | [01_sharp_frames.md §2](../full_pipeline/01_sharp_frames.md#2-the-window-formula) |
| Sharpness scores | Scene texture (compare only within one video) | [01_sharp_frames.md §3](../full_pipeline/01_sharp_frames.md#3-how-sharpness-is-measured) |
| Features per frame, SfM points | Texture, overlap, number of frames | [02_structure_from_motion.md §2](../full_pipeline/02_structure_from_motion.md#2-features-sift) |
| Points kept by the mesh crop | Filming pattern | [04_poisson_mesh.md §3](../full_pipeline/04_poisson_mesh.md#3-crop-to-the-subject) |
| Number of Gaussians | SfM points, scene detail | [05_gaussian_splatting.md §5](../full_pipeline/05_gaussian_splatting.md#5-densify-and-prune) |
| PSNR / SSIM / LPIPS | Scene, and how far apart test and training frames are | [evaluation.md §6](../evaluation.md#6-why-the-scores-can-mislead) |
| Distances, radii, scene scale | Nothing physical: SfM units are arbitrary | [knowledge.md §6](../knowledge.md#6-scale-is-unknown) |

A few explanations rely on a specific reference case: the failed mesh crop (an outward-filmed
room), and the sparse-vs-dense comparison (a dense run). If your data doesn't include that case,
read the reference result; or film one, using [01_capture_videos.md](01_capture_videos.md).
