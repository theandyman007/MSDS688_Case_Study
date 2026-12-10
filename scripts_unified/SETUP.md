# Setup and use: video → photogrammetry mesh and Gaussian splat

This folder turns a smartphone video into two 3D results:

| Stage | What it does | Runs on |
|---|---|---|
| 0 frames | keeps the sharpest frame from each of N time windows (OpenCV) | CPU |
| 1 sfm | camera poses and sparse points (pycolmap) | CPU (GPU on Colab) |
| dense | dense multi-view stereo point cloud (only needed for a dense mesh) | NVIDIA GPU |
| 2A mesh | Poisson surface mesh from the sparse or dense points (Open3D) | CPU |
| 2B splat | 3D Gaussian Splatting training and held-out evaluation (gsplat) | NVIDIA GPU |

Files:

| File | Use |
|---|---|
| `full_pipeline_local.ipynb` | Run the whole pipeline on your own machine (tested on Windows + NVIDIA GPU). |
| `full_pipeline_colab.ipynb` | Run the whole pipeline on Colab, or only the heavy stages handed off by the local notebook. |
| `visualize.ipynb` | View and compare results (runs locally, reads `data_unified/`). |
| `*.py` | Shared stage code used by all three notebooks. Edit settings in the notebooks, not here. |

---

## 1. Project folder

The notebooks expect this layout. The project root is the folder that contains
`scripts_unified/`. The local notebooks find it automatically; on Colab you set it once.

```
<project root>/
  scripts_unified/          this folder
  source/videos/            your videos (.mp4 .mov .avi .mkv .m4v)
  data_unified/             created by the pipeline; all outputs go here
```

Output folders are named after the video file without its extension, so two videos may not
share a name (for example `a.mp4` and `a.mov`).

---

## 2. Local setup (Windows + NVIDIA GPU, the tested setup)

Tested with:

- Windows 11, RTX 3070 Laptop GPU (8 GB), NVIDIA driver 596.47
- Python 3.10.11 in a virtual environment
- numpy 2.2.6, opencv-python 5.1.0.95, pycolmap 4.2.1, open3d 0.20.0, plotly 7.2.0,
  torch 2.4.1+cu124, torchvision 0.19.1+cu124, gsplat 1.5.3+pt24cu124, torchmetrics 1.9.0,
  scikit-learn 1.7.2, matplotlib 3.10.9, pandas 2.3.3, ipywidgets 8.1.9, pillow 12.3.0

The notebook compares installed versions with these and warns when they differ.

**Use Python 3.10.** The prebuilt gsplat wheel used here (`1.5.3+pt24cu124`) is built for
Python 3.10 (cp310) and torch 2.4 with CUDA 12.4. Another Python or torch version needs a
different wheel, or gsplat compiled from source (needs the CUDA toolkit and a C++ compiler; not
covered or tested here).

### Steps

1. Install Python 3.10 and create an environment (any folder you like):

   ```
   py -3.10 -m venv C:\path\to\envs\pipeline
   C:\path\to\envs\pipeline\Scripts\python.exe -m pip install --upgrade pip ipykernel
   ```

2. Open `full_pipeline_local.ipynb` in VS Code and pick that environment as the kernel (kernel
   picker, top right).
3. The second cell of the notebook is a commented-out install cell. Uncomment the lines you need,
   run the cell once, then **restart the kernel**. It contains:

   ```
   %pip install numpy==2.2.6 opencv-python==5.1.0.95 pycolmap==4.2.1 open3d==0.20.0 scikit-learn==1.7.2 plotly==7.2.0 pandas==2.3.3 matplotlib==3.10.9 pillow==12.3.0 ipywidgets==8.1.9
   %pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
   %pip install ninja jaxtyping rich torchmetrics==1.9.0
   %pip install gsplat==1.5.3+pt24cu124 --index-url https://docs.gsplat.studio/whl
   ```

   The first line is enough for frames, SfM, the mesh and most of `visualize.ipynb`. The other
   three are for splat training and the interactive splat viewer.
4. Put a video in `source/videos/` and run the notebook (section 4).

Before any stage runs, the notebook checks:

- **Environment:** asks you to confirm the Python environment. Set `ENVIRONMENT` to `"current"`
  or to the path of your `python.exe` to skip the question.
- **Packages:** that the packages for the enabled stages are installed. It stops and lists them if
  any are missing.
- **Local splat:** that torch can see a CUDA GPU, and runs a tiny gsplat render to confirm the
  compiled GPU code loads.
- **Local dense:** that an NVIDIA GPU and a usable COLMAP binary are present (see section 6).

### Smaller GPUs and less memory

These settings in the CONFIG cell reduce memory use:

| Setting | Effect |
|---|---|
| `SPLAT["factor"]` | Downscales the training images (2 = half size). Raise it to 4 if the GPU runs out of memory. The result is blurrier. |
| `SPLAT["packed"]` | `True` lowers GPU memory at some cost in speed. Try it together with a larger `factor` on cards with less than 8 GB. |
| `DENSE["max_image_size"]` | Longest image side used for depth maps. Lower it to save GPU memory and time, at the cost of detail. |
| `DENSE["cache_gb"]` | Cache for patch match and fusion. Lower it if system RAM is short. This affects speed only. |
| `FRAMES["max_side"]` | Size of the saved frames. Smaller frames make every later stage faster and lighter, but lose detail. |

Changing `factor`, `max_image_size` or `max_side` changes the results, so those runs are saved in
a separate labelled folder (section 5). `packed` and `cache_gb` don't change the folder.

---

## 3. Colab setup

1. Copy the project folder to Google Drive. Include `scripts_unified/`, plus `source/videos/` if
   you'll run the full pipeline there.
2. Open `scripts_unified/full_pipeline_colab.ipynb` in Colab.
3. In the CONFIG cell, set `PROJECT_ROOT` to the project folder's path on Drive, for example
   `/content/drive/MyDrive/<your folder>`. This is the only path you need to set.
4. Choose the runtime type (Runtime → Change runtime type):
   - **CPU** (Colab's default) is enough for frames, SfM and the sparse mesh. On a CPU runtime,
     dense and splat are skipped and listed at the end.
   - **GPU** is needed for dense and splat.
5. Run all. The first cell installs what the runtime needs and skips packages that are already at
   the right version. `COLAB_GPU = "auto"` installs `pycolmap-cuda12` 4.2.1 on a GPU runtime and
   `pycolmap` 4.2.1 (CPU) otherwise. Set it to `True` or `False` to force one set. If the install
   changes numpy, the cell stops and asks you to restart the session and run all again.

### gsplat on Colab

Colab's torch version is set by Google and changes over time, so there's no single prebuilt
gsplat wheel for it. When splat training runs on Colab:

1. If gsplat 1.5.3 is already installed in the runtime, it's used.
2. Otherwise the notebook looks for a wheel saved earlier for exactly this torch version, CUDA
   version, Python version and GPU type, in `data_unified/_colab_wheels/<tag>/`.
3. If there's no saved wheel, it builds gsplat 1.5.3 from source and saves the wheel there for
   next time. The build takes a while.

The build applies two patches that a previous working Colab build needed: C++20 instead of C++17
for nvcc, and 2 parallel compile jobs instead of 10 so the build doesn't run out of memory. If
the build fails, the notebook prints the first distinct errors and the path of the full log
(`/content/gsplat_build.log`).

On Colab, frames and SfM are computed on the VM disk (`/content/work`) and then copied to Drive,
because COLMAP's SQLite database is unreliable on Drive. Dense depth maps (`/content/dense_ws`)
and the splat training copy (`/content/splat_data`) also stay on the VM disk.

---

## 4. Running the pipeline

Edit only the **CONFIG** cell, then run all. Every setting has a comment saying what it controls.

### Main settings

| Setting | Values |
|---|---|
| `VIDEOS` | `"all"` (default), one name such as `"my_video"`, or a list of names |
| `QUICK_TEST` | `False` (default). `True` runs a tiny version to check the setup (see below). |
| `FRAMES`, `SFM`, `DENSE`, `MESH`, `SPLAT` | Each has `enabled` plus its own parameters. |
| `MESH["source"]` | `"sparse"` (default; SfM points, fast and rough) or `"dense"` (needs dense output). Each source has its own parameter block. |
| `DENSE["enabled"]` | `False` by default. It's only needed for a dense mesh. |
| `DENSE["delete_workspace"]` | `True` (default) deletes the several-GB depth and normal maps after a successful fusion and keeps `fused.ply`. |
| `MESH["show_previews"]` | `False` (default). `True` shows interactive views of each mesh step (makes the notebook file large). |

### Questions the notebook may ask (each can be preset)

| Question | Preset in CONFIG | Choices |
|---|---|---|
| Is this the right Python environment? | `ENVIRONMENT` | `"ask"`, `"current"`, or a `python.exe` path |
| Where should dense or splat run? (local notebook only) | `DENSE["where"]`, `SPLAT["where"]` | `"ask"`, `"local"`, `"external"` |
| Outputs already exist: what now? | `EXISTING_DATA` | `"ask"`, `"reuse"`, `"overwrite"`, `"new_run"`, `"stop"` |

The existing-data question appears whenever any output exists for a selected video:

- `reuse` keeps finished stages and runs only what's missing.
- `overwrite` deletes and re-runs the enabled stages. It's the only choice that deletes outputs.
- `new_run` saves everything under a new name (`NEW_RUN_NAME`, or you're asked).
- `stop` ends the run without changes.

Before anything runs, the notebook prints a plan for each video and stage:

| Action | Meaning |
|---|---|
| run | the stage runs |
| reuse | a finished output is kept |
| resume | an interrupted splat training continues from its checkpoint |
| external | the stage is handed off |
| returned | a handed-off result was copied back |
| blocked | an input is missing, so the stage can't run |
| off | the stage is disabled |

The plan also warns when a kept output is out of date because an earlier stage was re-run or its
settings changed. If a required input is missing (for example `sfm` for the mesh, or `dense`
output for a dense mesh), the stage is blocked and the reason is printed, and nothing runs.
The same happens when an input folder is marked complete but lacks the files the stage reads.
For example, the SfM copy made for a handoff holds only `undistorted/`, so it can't be used for
the mesh. It also happens when a reused output fails its file check.

### Quick test

`QUICK_TEST = True` uses smaller settings:

- frames saved at 960 px (`max_side`)
- SfM on the first 30 frames
- 400 px depth maps
- 1,000 splat steps

They're set in `QUICK_TEST_OVERRIDES` in the CONFIG cell. Outputs go to
`data_unified/_quick_test/` and never mix with real results. Quick-test numbers say nothing
about real quality.

Measured on the tested laptop, quick test on one video:

- frames: 5.3 to 6.4 minutes over two runs (every frame of the video is still read)
- SfM: 71 to 79 s for 30 frames
- splat: about 30 s for 1,000 steps, including evaluation

---

## 5. Where results go

```
data_unified/<video>/<stage>/                    all result-affecting settings at their defaults
data_unified/<video>/runs/<label>/<stage>/       a run name is set, or a setting differs from its default
data_unified/_quick_test/<video>/...             the same rules, for quick tests
data_unified/[_quick_test/]_handoff/manifest.json   stages handed off to another machine
data_unified/<video>/report/                     figures saved by visualize.ipynb (if SAVE_REPORT = True)
```

`<label>` is the run name (if any) plus one token for each stage whose settings differ from the
defaults. For example, `frames-n100_mesh-depth8` means 100 frame windows and Poisson depth 8. A
stage's label includes the settings of every stage it reads from:

- If you change only the mesh settings, you get a new mesh folder and reuse the existing frames
  and SfM.
- If you change frames, every later stage gets a new folder.

Settings that affect only speed or memory never create a new folder: `cache_gb`, `ckpt_every`,
`packed` and `show_previews`.

Every stage folder contains a `settings.json` record with:

- the status (running or complete)
- the settings used
- fingerprints of the inputs it was built from
- package versions
- the main results

These records are how the notebook detects out-of-date outputs and validates returned handoffs.

Main outputs per stage:

| Stage | Files |
|---|---|
| frames | `frame_0000.jpg ...`, `frames_log.csv` |
| sfm | `sparse_best/` (COLMAP model), `sparse_points.ply`, `undistorted/` (input for dense and splat), `metrics.json`, `summary.txt`, `camera_path.csv` |
| dense | `fused.ply` |
| mesh | `mesh.ply`, `mesh.obj`, `summary.json` |
| splat | `splat.ply`, `ckpt.pt`, `config.json`, `log.json`, `eval/metrics.json`, `eval/gt/`, `eval/splat/` |

---

## 6. Heavy stages: local or handed off

Dense and splat need an NVIDIA GPU. In the local notebook, each can run `"local"` or
`"external"`.

### Handoff workflow

1. Run the local notebook with the heavy stage set to `"external"` (or answer the question that
   way). It first runs every stage it can for every selected video, then stops once and prints:
   - the files to copy
   - where to put them
   - what to run
   - where the results go

   It also writes `data_unified/[_quick_test/]_handoff/manifest.json`.
2. Copy the listed files into `data_unified/` of the Drive project folder, keeping the same paths.
3. In `full_pipeline_colab.ipynb`, set `HANDOFF_ONLY = True`, and set `QUICK_TEST` to the same
   value as the local run. Use a GPU runtime and run all. Only the handed-off stages run.
4. Copy each result folder back to the same path on your machine.
5. Re-run the local notebook with the same config and choose `reuse`. Returned results are
   validated (files present, settings match) before later stages use them.

If the run used a run name, set `RUN_NAME` to that name before step 5. The handoff message
reminds you.

A fully local run never depends on Colab output: with `"local"`, everything runs on your
machine.

### Local dense with COLMAP: written, not tested

pip's pycolmap for Windows has no CUDA, so local dense reconstruction uses the official COLMAP
4.2.1 Windows CUDA build. COLMAP is not a pip package.

1. Download `colmap-x64-windows-cuda.zip` from the COLMAP 4.2.1 release on GitHub
   (github.com/colmap/colmap/releases) and unzip it.
2. Either set `DENSE["colmap_exe"]` to the unzipped folder or to its `COLMAP.bat`, or put that
   folder on `PATH`.

Before running, the notebook checks that `COLMAP.bat patch_match_stereo -h` and
`stereo_fusion -h` list the options it uses. **This route has not been run.** The tested way to
get a dense cloud is to hand dense off to a Colab GPU runtime, where `pycolmap-cuda12` is used.
The dense stage has been run successfully on Colab (see section 9).

---

## 7. Other platforms (not tested)

- **No NVIDIA GPU (any OS):** frames, SfM and the sparse mesh need only the CPU packages. Set
  dense and splat to `"external"` and hand them off to Colab. In `visualize.ipynb` everything
  except the interactive splat viewer works on the CPU.
- **macOS:** no CUDA, so dense and splat can't run locally. Check that pip wheels exist for your
  Python version and chip before installing the core packages.
- **Linux with an NVIDIA GPU:** the core packages and torch install the same way. Pick a gsplat
  wheel matching your torch, CUDA and Python versions from https://docs.gsplat.studio/whl, or
  build gsplat from source. For local dense, `find_colmap` also finds a `colmap` binary on
  `PATH`, but it must be a CUDA build.
- **Other Python versions:** the version pins may not all have wheels. The notebook warns when
  the Python version isn't 3.10.

---

## 8. Visualization

Open `visualize.ipynb` locally with the same environment and run all. It never runs a stage and
never changes pipeline outputs.

- **CONFIG cell:**
  - choose the videos, whether to include quick tests, and which runs to show
  - use `SHOW` to turn sections on and off
  - `SAVE_REPORT = True` also saves figures and a `summary.csv` to
    `data_unified/[_quick_test/]<video>/report/`
- **Sections:** a summary table across videos and runs, frames, SfM, dense cloud, mesh, splat
  training and metrics, and photo vs splat. Missing stages are skipped with a note.
- **Interactive splat viewer:** needs an NVIDIA GPU with CUDA torch and gsplat. Without one it's
  skipped. Instead:
  - open `splat/splat.ply` in an external Gaussian-splat viewer, such as the SuperSplat web
    editor
  - open `mesh/mesh.ply` or `dense/fused.ply` in MeshLab or Blender

---

## 9. What has been tested

### On Colab

The pipeline, including dense, has been run on a Colab GPU runtime. Every stage before splat
training completed. The full-size splat training ran but stopped before finishing because of
Colab's resource limits, not a pipeline error.

A full-size run on one video (`IMG_9176`) recorded these results with default settings, with dense
enabled:

| Stage | Result | Approximate time |
|---|---|---|
| Frames | 200 frames kept | 10 min |
| SfM | 200 of 200 frames registered, 94,681 points | 8 min |
| Dense | 1,900,675 points | 73 min |
| Dense mesh | 1,243,402 vertices, 2,453,984 triangles | 8 min |

That runtime had Python 3.13.16, numpy 2.4.6, opencv-python 5.1.0.95, pycolmap-cuda12 4.2.1,
open3d 0.20.0 and torch 2.14.1+cu130. Colab changes its versions over time.

### On Windows

These tests ran on the laptop described in section 2, using quick tests on one video. The sparse
mesh has also run on the full-size SfM output above.

| Tested | Result |
|---|---|
| Frames | identical frame selection to the earlier standalone script |
| SfM | 30 of 30 frames registered |
| Sparse mesh | ran |
| Local splat training (300 and 1,000 steps) | ran, with evaluation |
| Existing-data prompt (`reuse`, `overwrite`) | worked; `overwrite` replaced only the default run's folders and left the named run's files unchanged |
| Existing-data prompt (`stop`, `new_run` with a typed name) | `stop` changed nothing; `new_run` wrote only to `runs/<name>/` and read the stages it didn't run from the default run |
| Keep-stale (`reuse` while an earlier stage re-runs) | the kept output was listed as keep-stale with an out-of-date warning |
| Splat resume after an interrupted training run (stop button) | resumed from the last checkpoint (step 200) and finished; an interruption before the first checkpoint starts training over |
| Local notebook top to bottom on a fresh kernel (frames, SfM, sparse mesh, splat) | all cells ran |
| Stage blocked by a missing input | worked |
| Stage blocked by an input marked complete but lacking files (the SfM copy left on Drive after a handoff, reused for the mesh) | stopped at the plan with the reason; nothing ran |
| Colab notebook full-pipeline mode, run *off Colab* on a simulated project folder (frames, SfM, sparse mesh, splat) | all cells ran |
| Dense handoff | stopped cleanly and wrote the manifest |
| Full splat handoff cycle | worked: local stop, then `HANDOFF_ONLY` run of the Colab notebook *off Colab* on a simulated Drive folder, copy back, validated resume; corrupted returns were rejected |
| `visualize.ipynb` | ran with all stages and with missing stages |

**Not tested yet:**

- The handoff workflow on real Colab (it was tested off Colab on a simulated Drive folder).
- The Colab CPU runtime.
- Local dense reconstruction with COLMAP.
- A full-size splat run from start to finish, including its evaluation, on any machine.
- Platforms other than Windows + NVIDIA and Colab.

**Known minor issues:**

- After a splat resume, the `sec` values in `log.json` restart from 0 (they count time within each
  session).
- The run summary prints `done` for reused stages instead of `reused`.
