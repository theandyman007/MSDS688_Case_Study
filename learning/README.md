# Learning the pipeline: video → mesh and Gaussian splat

A set of walkthroughs for understanding the pipeline in `scripts_unified/`, which turns one phone
video into a photogrammetry mesh and a 3D Gaussian splat, and the script that turns a splat into a
GIF. The goal is to understand each step well enough to explain it to someone else without notes.

---

## Two ways to use this

**A. Read along (no data needed).** Every idea is explained in full, and the numbers come from four
**reference runs**: the videos IMG_9175, IMG_9176, IMG_9205 and IMG_9207, which the pipeline was
developed on. You don't have those files; their results appear as worked examples, and each
exercise's example result is hidden in a collapsible block.

**B. Run the exercises on your own data.** Start at
[own_data/00_start_here.md](own_data/00_start_here.md). It asks what you already have (outputs,
videos, or nothing) and takes you from there: filming, running the pipeline, and checking the
results. After that, every exercise runs on your data unchanged.

---

## Reading order

| # | File | What it covers |
|---|---|---|
| 1 | [full_pipeline/00_overview.md](full_pipeline/00_overview.md) | The big picture, the reference videos, how filming affects results |
| 2 | [knowledge.md](knowledge.md) | Cameras and geometry, 3D representations, optimization basics |
| 3 | [full_pipeline/01_sharp_frames.md](full_pipeline/01_sharp_frames.md) | Stage 0: picking 200 sharp frames |
| 4 | [full_pipeline/02_structure_from_motion.md](full_pipeline/02_structure_from_motion.md) | Stage 1: camera poses and sparse points |
| 5 | [full_pipeline/03_dense_reconstruction.md](full_pipeline/03_dense_reconstruction.md) | Optional: dense point cloud |
| 6 | [full_pipeline/04_poisson_mesh.md](full_pipeline/04_poisson_mesh.md) | Stage 2A: the mesh |
| 7 | [gaussians.md](gaussians.md) | What a Gaussian splat is and how it's rendered |
| 8 | [full_pipeline/05_gaussian_splatting.md](full_pipeline/05_gaussian_splatting.md) | Stage 2B: training the splat |
| 9 | [evaluation.md](evaluation.md) | Scoring the splat, and why scores mislead |
| 10 | [full_pipeline/06_run_control.md](full_pipeline/06_run_control.md) | How runs are managed; local vs Colab |
| 11 | [full_pipeline/07_results_and_limitations.md](full_pipeline/07_results_and_limitations.md) | The reference results side by side; limitations |
| 12 | [gif.md](gif.md) | Making the splat-vs-video GIFs |
| 13 | [full_pipeline/08_explaining_the_pipeline.md](full_pipeline/08_explaining_the_pipeline.md) | Practicing the explanation |

You can also read `knowledge.md`, `gaussians.md` and `evaluation.md` only when a walkthrough links
to them. Two look-up files support everything: [glossary.md](glossary.md) and
[reference.md](reference.md) (folder layout, output files, default settings, where things are in
the code).

---

## Conventions

- **Paths** are written relative to the project root, the folder that contains `scripts_unified/`.
  Links between these files are relative to each other, so this folder can be moved as a whole.
- **Code** is referred to by file and function name, such as `stage1_sfm.py`, `extract`, not by
  line number. Search the file for `def extract` to find it.
- **Formulas** are followed by "In plain English". They render in VS Code's Markdown preview and on
  GitHub.
- **Exercises** start with a **Needs** line (data, packages, GPU, and whether it writes files).
  Results are in collapsible blocks so you can try first. Each file with exercises has an
  **Exercise setup** block near the top; run it once per Python session. It finds the project root
  from wherever your notebook is and picks videos from `data_unified/`.
- **Explain it back** at the end of each file is a checklist for explaining that part without
  notes.
- **How to install and run the pipeline** isn't repeated here: it's in `scripts_unified/SETUP.md`,
  and [own_data/02_run_the_pipeline.md](own_data/02_run_the_pipeline.md) is a guided path through
  it.

---

## Exercise index

"no data" exercises run anywhere; the rest need pipeline outputs (or read the example result).
Only the two marked "writes files" change anything.

| Exercise | Shows | Needs |
|---|---|---|
| [K1](knowledge.md#exercise-k1-read-k-and-a-pose-yourself) | Reading K and a pose; computing the camera center | sfm · pycolmap |
| [K2](knowledge.md#exercise-k2-reproject-one-point-by-hand) | Reprojecting a 3D point through the lens model | sfm · pycolmap |
| [K3](knowledge.md#exercise-k3-least-squares-vs-ransac) | Least squares vs RANSAC with outliers | no data · numpy |
| [K4](knowledge.md#exercise-k4-fit-one-1d-gaussian-with-adam) | Fitting a Gaussian with Adam | no data · torch |
| [G1](gaussians.md#exercise-g1-look-inside-a-trained-splat) | What a trained splat contains | splat · torch |
| [E1](evaluation.md#exercise-e1-recompute-psnr-from-the-saved-images-and-find-the-worst-views) | Recomputing PSNR; worst views | splat · opencv |
| [E2](evaluation.md#exercise-e2-what-psnr-does-to-noise-and-to-a-shift) | How PSNR ranks noise, shift and blur | no data · numpy |
| [0.A](full_pipeline/00_overview.md#exercise-0a-see-what-each-run-recorded) | What each run recorded | any stage |
| [1.A](full_pipeline/01_sharp_frames.md#exercise-1a-how-far-apart-are-the-saved-frames) | Time between saved frames | frames + video file · opencv |
| [1.B](full_pipeline/01_sharp_frames.md#exercise-1b-watch-the-sharpness-score-fall-with-blur) | Sharpness vs blur | frames · opencv |
| [1.C](full_pipeline/01_sharp_frames.md#exercise-1c-sharpness-over-time) | Sharpness over the video | frames · matplotlib |
| [2.A](full_pipeline/02_structure_from_motion.md#exercise-2a-which-pairs-were-matched) | Which frame pairs were matched | sfm |
| [2.B](full_pipeline/02_structure_from_motion.md#exercise-2b-plot-the-camera-path) | The camera path | sfm · matplotlib |
| [2.C](full_pipeline/02_structure_from_motion.md#exercise-2c-track-lengths) | Track lengths | sfm · pycolmap |
| [3.A](full_pipeline/03_dense_reconstruction.md#exercise-3a-sparse-vs-dense-side-by-side) | Sparse vs dense clouds | dense · open3d (opens a viewer) |
| [4.A](full_pipeline/04_poisson_mesh.md#exercise-4a-reproduce-the-crop-and-try-other-roi_scale-values) | The mesh crop and `roi_scale` | sfm · pycolmap |
| [4.B](full_pipeline/04_poisson_mesh.md#exercise-4b-compare-a-sparse-and-a-dense-mesh) | Sparse vs dense mesh detail | dense mesh · open3d |
| [5.A](full_pipeline/05_gaussian_splatting.md#exercise-5a-watch-the-gaussians-grow-and-stop) | Gaussian count and loss over training | splat · matplotlib |
| [5.B](full_pipeline/05_gaussian_splatting.md#exercise-5b-why-werent-they-pruned) | When pruning stops | G1's result (thinking only) |
| [6.A](full_pipeline/06_run_control.md#exercise-6a-check-that-nothing-is-out-of-date) | Fingerprints and out-of-date checks | any stage |
| [6.B](full_pipeline/06_run_control.md#exercise-6b-predict-a-folder-name) | How settings choose the output folder | no data |
| [7.A](full_pipeline/07_results_and_limitations.md#exercise-7a-build-this-table-from-the-records) | Building the results table | sfm, mesh, splat |
| [GIF1](gif.md#exercise-gif1-check-the-size-claim) | Checkpoint vs PLY size | splat · torch |
| [GIF2](gif.md#exercise-gif2-is-the-gif-frame-the-same-as-the-evaluation-image) | GIF frame vs evaluation render | splat · GPU · **writes files** |
| [GIF3](gif.md#exercise-gif3-read-back-what-was-saved) | GIF frames, size and timing | a GIF · Pillow |
| [GIF4](gif.md#exercise-gif4-find-the-frames-for-a-time-range) | Video time → `--start`/`--end` | frames + video file · opencv |
| [GIF5](gif.md#exercise-gif5-see-the-bias) | Training-view bias in the GIF | splat · GPU · **writes files** |

---

## Folder contents

```
README.md                  this file
knowledge.md               cameras and geometry, 3D representations, optimization basics
gaussians.md               3D Gaussians and rendering
evaluation.md              held-out views and image-quality scores
glossary.md                every term, with links
reference.md               layout, outputs, defaults, code locations
gif.md                     make_gifs.py walkthrough
full_pipeline/             00_overview … 08_explaining_the_pipeline
own_data/                  00_start_here … 04_use_with_the_walkthroughs
```
