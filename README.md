# MSDS688 Case Study: 3D Scene Reconstruction from Video

A case study for Regis University class MSDS688: Artificial Intelligence.

The pipeline in `scripts_unified/` turns a smartphone video into two 3D results from the same
set of frames, so the two methods can be compared:

- a **photogrammetry mesh** (Screened Poisson surface reconstruction)
- a **3D Gaussian Splatting** scene

## Pipeline overview

```
video ─► frames ─► SfM ─┬─► sparse points ──────────► Poisson mesh
                        ├─► dense (optional) ───────► Poisson mesh
                        └─► Gaussian splat training ─► splat + evaluation
```

| Stage | What it does | Main library | Needs |
|---|---|---|---|
| 0: frames | Keeps the sharpest frame from each of N equal time windows | OpenCV | CPU |
| 1: sfm | Solves camera poses and a sparse point cloud | pycolmap | CPU (uses a GPU on Colab) |
| dense | Multi-view stereo point cloud (off by default) | pycolmap / COLMAP | NVIDIA GPU |
| 2A: mesh | Cleans the points and builds a Poisson mesh | Open3D | CPU |
| 2B: splat | Trains Gaussians and scores held-out views | PyTorch, gsplat | NVIDIA GPU |

## What's in `scripts_unified/`

| File | Purpose |
|---|---|
| `full_pipeline_local.ipynb` | Run the pipeline on your own machine |
| `full_pipeline_colab.ipynb` | Run the pipeline on Google Colab, or only the GPU stages handed off from a local run |
| `visualize.ipynb` | View and compare results |
| `stage0_frames.py`, `stage1_sfm.py`, `stage_dense.py`, `stage2a_mesh.py`, `stage2b_splat.py` | Stage code |
| `paths.py`, `run_control.py`, `env_check.py`, `viz.py` | Folder layout, run planning, environment checks, plotting |
| `SETUP.md` | Detailed setup and usage reference |

You only need to edit the **CONFIG** cell of a notebook. The `.py` files are shared by the
notebooks.

## Quick start (local)

The tested local setup is Windows 11, Python 3.10 and an NVIDIA RTX 3070 Laptop GPU (8 GB).

1. Create a Python 3.10 environment. The prebuilt gsplat wheel used here requires 3.10.

   ```
   py -3.10 -m venv C:\path\to\envs\pipeline
   C:\path\to\envs\pipeline\Scripts\python.exe -m pip install --upgrade pip ipykernel
   ```

2. Open `scripts_unified/full_pipeline_local.ipynb` and select that environment as the kernel.
3. In the install cell near the top, uncomment the lines, run the cell once, then restart the
   kernel. Comment them out again afterwards. The first group of packages covers frames, SfM,
   mesh and most visualization. The second group is needed for splat training.
4. Create `source/videos/` in the project root and add your video (`.mp4`, `.mov`, `.avi`,
   `.mkv` or `.m4v`).
5. For a first check, set `QUICK_TEST = True` in the CONFIG cell and choose **Run All**.
6. Set `QUICK_TEST = False` and run again for real results.

The notebook may ask three questions: whether the Python environment is correct, where to run
the GPU stages (`local` or `external`), and what to do with existing outputs. Each can be preset
in the CONFIG cell.

## Quick start (Google Colab)

1. Copy the project folder, including `scripts_unified/` and `source/videos/`, to Google Drive.
2. Open `scripts_unified/full_pipeline_colab.ipynb` in Colab.
3. Set `PROJECT_ROOT` in the CONFIG cell to the folder's Drive path. Replace the value that is
   already there.
4. Pick a runtime type. A **GPU** runtime is needed for dense and splat. On a CPU runtime those
   two stages are skipped.
5. Choose **Run All**. The notebook installs its own packages. If it asks you to restart the
   session, restart and run all again.

Colab has no fixed gsplat wheel. The notebook reuses a wheel saved in
`data_unified/_colab_wheels/` if one matches the runtime, and otherwise builds one and saves it.

## Project layout

```
<project root>/
├── scripts_unified/     pipeline code and notebooks
├── source/videos/       input videos (not committed)
└── data_unified/        all outputs, created by the pipeline (not committed)
```

Output folders are named after the video file, so two videos can't share a name (for example
`a.mp4` and `a.mov`).

## Configuration

### Run control

| Setting | Default | Meaning |
|---|---|---|
| `VIDEOS` | `"all"` | `"all"`, one video name, or a list (no file extension needed) |
| `QUICK_TEST` | `False` | Small, fast run to check the setup |
| `EXISTING_DATA` | `"ask"` | `"reuse"`, `"overwrite"`, `"new_run"` or `"stop"` |
| `RUN_NAME` | `None` | Write to, or continue, a named run |
| `ENVIRONMENT` | `"ask"` | Python environment check (local only) |
| `HANDOFF_ONLY` | `False` | Run only handed-off stages (Colab only) |

### Stage settings

Each stage has its own block with an `enabled` switch. Every setting is commented in the
notebook. These are the ones most likely to need changing:

| Setting | Default | Effect |
|---|---|---|
| `FRAMES["n_windows"]` | 200 | Number of frames kept |
| `FRAMES["max_side"]` | 1920 | Longest side of saved frames, in pixels |
| `SFM["overlap"]` | 20 | How many following frames each frame is matched against |
| `DENSE["enabled"]` | `False` | Turn on to build a dense point cloud |
| `DENSE["max_image_size"]` | 1000 | Image size used for depth maps |
| `MESH["source"]` | `"sparse"` | `"sparse"` is fast and rough; `"dense"` needs the dense stage |
| `MESH["sparse"]["depth"]` / `MESH["dense"]["depth"]` | 6 / 10 | Poisson octree depth (detail) |
| `SPLAT["max_steps"]` | 30000 | Training steps |
| `SPLAT["factor"]` | 2 | Training image downscale; raise it if the GPU runs out of memory |
| `SPLAT["packed"]` | `False` | Lower GPU memory use, somewhat slower |

To build a dense mesh, set `DENSE["enabled"] = True` and `MESH["source"] = "dense"`.

### Quick test

`QUICK_TEST = True` uses 960 px frames, the first 30 frames for SfM, 400 px depth maps and 1,000
splat steps. Outputs go to `data_unified/_quick_test/`. Use it to check the setup, not to judge
quality.

## Running GPU stages on another machine (handoff)

If your machine has no suitable GPU, run the CPU stages locally and send dense or splat to
Colab:

1. In the local notebook, choose `external` for the stage. The notebook runs what it can, then
   stops and lists the files to copy.
2. Copy those files into `data_unified/` in the Drive project folder, keeping the same paths.
3. In the Colab notebook, set `HANDOFF_ONLY = True`, match `QUICK_TEST` to the local run, and
   run all on a GPU runtime.
4. Copy the result folders back to the same paths on your machine.
5. Re-run the local notebook with the same settings and choose `reuse`. The returned files are
   checked before they're used. For a named run, also set `RUN_NAME`.

## Outputs

```
data_unified/<video>/<stage>/                  default settings
data_unified/<video>/runs/<label>/<stage>/     changed settings or a named run
data_unified/_quick_test/<video>/...           quick tests
```

Changing a setting that affects results creates a new labelled folder, so earlier results are
kept. For example, a dense mesh is saved under `runs/mesh-dense/mesh/`.

| Stage | Main files |
|---|---|
| frames | `frame_0000.jpg` …, `frames_log.csv` |
| sfm | `sparse_best/`, `sparse_points.ply`, `undistorted/`, `metrics.json`, `camera_path.csv` |
| dense | `fused.ply` |
| mesh | `mesh.ply`, `mesh.obj`, `summary.json` |
| splat | `splat.ply`, `ckpt.pt`, `log.json`, `eval/metrics.json`, `eval/gt/`, `eval/splat/` |

Each stage folder also has a `settings.json` recording its status, settings, inputs, package
versions and results.

### Re-running and resuming

- `reuse` keeps finished stages and runs what's missing.
- `overwrite` deletes and re-runs the enabled stages.
- `new_run` keeps everything and saves under a new name.
- Interrupted splat training resumes from its last checkpoint (saved every 2,000 steps by
  default) when you re-run and choose `reuse`.

## Viewing results

Open `scripts_unified/visualize.ipynb` locally and run all. It shows a summary table, frames,
camera path, point clouds, mesh, splat training curves, held-out PSNR / SSIM / LPIPS, and photo
vs. render comparisons. It never runs a stage or changes pipeline outputs. Set
`SAVE_REPORT = True` to save the figures.

The interactive splat viewer needs an NVIDIA GPU. Without one, open `splat.ply` in a splat viewer
such as SuperSplat, and open `mesh.ply` or `fused.ply` in MeshLab or Blender.

## Example full-size run

One video (`IMG_9176`, 5,477 video frames) with default settings. Frames, SfM, dense and the
dense mesh ran on a Linux GPU runtime; the sparse mesh ran on Windows.

| Stage | Result | Approximate time |
|---|---|---|
| frames | 200 frames kept | 10 min |
| sfm | 200 of 200 registered, 94,681 points, 0.44 px mean reprojection error | 8 min |
| dense | 1,900,675 points | 73 min |
| mesh (sparse) | 5,602 vertices, 10,982 triangles | under 1 min |
| mesh (dense) | 1,243,402 vertices, 2,453,984 triangles | 8 min |

Splat results will be added once a full-length training run finishes.

## Testing status and limitations

- **Quick tests** on Windows covered frames, SfM, the sparse mesh, splat training and resume,
  the existing-data choices, and a simulated handoff.
- **Colab:** the pipeline, including dense, has been run on a GPU runtime. Full-size splat
  training started but hit Colab's resource limits before finishing (not a pipeline error).
- **Not tested:** the handoff on real Colab and the Colab CPU runtime.
- **Local dense** with the COLMAP 4.2.1 Windows CUDA build is written but has not been run. Use
  Colab for dense. To try it locally, see `SETUP.md`.
- **macOS and Linux** local setups are untested. macOS has no CUDA, so dense and splat must be
  handed off.
- Meshes are not necessarily watertight, and neither example mesh above is.
- Held-out splat metrics are somewhat optimistic in one respect: camera poses are solved using
  all frames, including the held-out ones.

## More detail

See [scripts_unified/SETUP.md](scripts_unified/SETUP.md) for package versions, memory settings,
the run plan messages and notes on other platforms.
