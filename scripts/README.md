# Stage-by-stage scripts (Alec Naughton)

Part of the [MSDS688 case study](../README.md). Each stage of the pipeline is a separate command-line script in this folder. For the all-in-one notebook version, see Andy's [unified pipeline](../scripts_unified/README.md).

## Pipeline overview

1. **Stage 0: Frame extraction** (`auto_extraction.py`): video → sharp frames in `source/frames/<video_name>/`
2. **Stage 1: Structure-from-Motion** (`run_sfm.py`): frames → camera poses + sparse points in `data/colmap/<scene>/`
3. Then either:
   - **Stage 2A: Photogrammetry mesh** (`photogrammetry.py`): `data/colmap/<scene>` → `data/mesh/<scene>/`
   - **Stage 2B: Gaussian Splatting** (`gaussian_splat.py`): `data/colmap/<scene>` → `data/splats/<scene>/`

Run all scripts from the project root. `source/` and `data/` are both in
`.gitignore`, so videos, frames and results are not committed to the repo.


## Stage 0: Frame Extraction using auto_extraction.py
`scripts/auto_extraction.py` pulls the sharpest frame from evenly spaced time
windows of each video. It is a wrapper around `extract_sharp_frames` in
`scripts/extract_frames.py`.

### Setup

1. Install Python 3 and the dependency:

        pip install opencv-python

2. Put your videos in `source/videos/`. The script creates this folder on its
first run if it doesn't exist. Supported formats: `.mp4`, `.mov`, `.avi`,
`.mkv`, `.m4v`.

### Usage

    python scripts/auto_extraction.py                   # every video in source/videos
    python scripts/auto_extraction.py --skip-existing   # resume after an interruption
    python scripts/auto_extraction.py my_video.mp4      # a single video
    python scripts/auto_extraction.py --n 100 --max-side 1280

| Option | Default | Description |
|---|---|---|
| `video` | all videos | Single video: a filename in `source/videos/` or a full path |
| `--n` | 200 | Number of windows, so the number of frames saved per video |
| `--max-side` | 1920 | Resize so the longest side is this many pixels (`0` = full resolution) |
| `--skip-existing` | off | Skip videos whose output folder already has `frames_log.csv` |

You can also run `scripts/extract_frames.py` directly on one video. It takes the
same `--n` and `--max-side` options, plus `--out` (default `data/frames`):

    python scripts/extract_frames.py path/to/video.mp4 --out source/frames/my_video

### Output

Each video gets its own folder, `source/frames/<video_name>/`, containing:

- `frame_0000.jpg`, `frame_0001.jpg`, ...: the sharpest frame from each window
- `frames_log.csv`: one row per saved frame (`file`, `window`, `source_frame`,
  `sharpness`)

### How it works

Each video is split into `--n` equal windows. Every frame is scored for
sharpness (variance of the Laplacian), and only the highest-scoring frame in
each window is saved. This avoids blurry frames and near-duplicates.

If a video can't be opened or reports 0 frames, the script prints `FAILED`,
continues with the remaining videos, and lists the failures at the end.


## Stage 1: Structure-from-Motion using run_sfm.py
`scripts/run_sfm.py` uses COLMAP (through pycolmap) to work out where the camera
was for each frame and builds a sparse 3D point cloud of the scene.

### Setup

    pip install pycolmap

Run Stage 0 first so you have a folder of `.jpg` frames.

### Usage

    python scripts/run_sfm.py source/frames/<video_name>
    python scripts/run_sfm.py source/frames/<video_name> --matcher exhaustive
    python scripts/run_sfm.py source/frames/<video_name> --threads 2 --max-image-size 1200   # less RAM

The scene name is the frames folder's name, so the output goes to
`data/colmap/<video_name>/`.

| Option | Default | Description |
|---|---|---|
| `images` | required | Folder of frames (only `.jpg` files are used) |
| `--out` | `data/colmap/<scene>` | Output folder |
| `--matcher` | `sequential` | `sequential` (video order, fast) or `exhaustive` (every pair, slow but more robust) |
| `--overlap` | 20 | Number of neighbouring frames each frame is matched against (sequential only) |
| `--camera-model` | `OPENCV` | COLMAP camera model |
| `--threads` | 4 | Feature extraction threads (more = faster but more RAM) |
| `--max-image-size` | 1600 | Downscale the long side to this for SIFT (`-1` = full size) |

### Output

`data/colmap/<scene>/` contains:

- `database.db`: COLMAP features and matches
- `sparse/`: all reconstructed models
- `sparse_best/`: the largest model (`cameras.bin`, `images.bin`, `points3D.bin`)
- `sparse_points.ply`: sparse point cloud, used by Stage 2A
- `undistorted/`: undistorted images and pinhole cameras (`images/` + `sparse/`), used by Stage 2B and by `--source dense` in Stage 2A

### How it works

SIFT features are extracted with one shared camera (same phone and lens) and
matched between frames. Incremental mapping then estimates the camera poses
and 3D points, and bundle adjustment refines them. If COLMAP splits the scene
into several models, the one with the most registered images is kept. The
script prints how many frames were registered.

`database.db` and `sparse/` are deleted at the start of every run, so each run
starts clean. If the process is killed for running out of memory, lower
`--threads` or `--max-image-size`.


## Stage 2A: Photogrammetry Mesh using photogrammetry.py
`scripts/photogrammetry.py` turns the Stage 1 COLMAP points into a polygon mesh
using open3d.

### Setup

    pip install open3d

Run `scripts/run_sfm.py` first. It writes the `data/colmap/<scene>/` folder this
script reads.

### Usage

    python scripts/photogrammetry.py data/colmap/<scene>                  # sparse points
    python scripts/photogrammetry.py data/colmap/<scene> --source dense   # dense MVS (CUDA only)
    python scripts/photogrammetry.py data/colmap/<scene> --depth 10 --view

| Option | Default | Description |
|---|---|---|
| `colmap_dir` | required | Stage 1 output folder |
| `--out` | `data/mesh/<scene>` | Output folder |
| `--source` | `sparse` | `sparse` uses `sparse_points.ply`; `dense` runs pycolmap MVS (needs CUDA) |
| `--voxel` | 0 | Voxel downsample size (`0` = off) |
| `--nb-neighbors` / `--std-ratio` | 20 / 2.0 | Statistical outlier removal settings |
| `--depth` | 9 | Poisson octree depth (higher = more detail, slower) |
| `--density-quantile` | 0.05 | Removes this fraction of the least-supported vertices |
| `--no-crop` | off | Keep the mesh outside the point cloud's bounding box |
| `--view` | off | Open a 3D viewer when finished |

### Output

`data/mesh/<scene>/` contains `cleaned_points.ply`, `mesh.ply`, and `mesh.obj`.
With `--source dense`, the dense cloud is also saved as
`data/colmap/<scene>/dense_points.ply` and reused on later runs.

### How it works

Outlier points are removed, surface normals are estimated and oriented
consistently, and Screened Poisson Surface Reconstruction builds a watertight
mesh. Poisson also creates a "balloon" surface far from the real data, so the
lowest-density vertices are removed and the mesh is cropped to the point
cloud's bounding box.

### Things to know

- Check your Python version for open3d. As far as I know, open3d's prebuilt packages only go up to Python 3.12. Your .venv is 3.13 and .venv-mac is 3.14, so pip install open3d may fail on both. If it does, make a 3.12 virtual environment for this stage.
- Expect a rough mesh from sparse points. The sparse cloud has only a few thousand points, so the mesh will be blobby. --source dense gives much better results but needs an NVIDIA GPU with a CUDA build of pycolmap, so it won't work on a Mac.
- The pycolmap dense-stereo calls (patch_match_stereo and stereo_fusion) haven't been tested. I wrote them from my knowledge of pycolmap's API. If they error on your version, check the signatures in the docs.


## Stage 2B: Gaussian Splatting using gaussian_splat.py
`scripts/gaussian_splat.py` trains a 3D Gaussian Splatting model with gsplat,
starting from the Stage 1 camera poses and sparse points.

### Setup

An NVIDIA GPU with CUDA is required. Install PyTorch with CUDA support for
your system, then:

    pip install gsplat lpips pillow pycolmap

Run `scripts/run_sfm.py` first. This script reads `data/colmap/<scene>/undistorted/`.

### Usage

    python scripts/gaussian_splat.py data/colmap/<scene>                    # 30k steps, half resolution
    python scripts/gaussian_splat.py data/colmap/<scene> --resume           # continue after a crash / Ctrl+C
    python scripts/gaussian_splat.py data/colmap/<scene> --steps 7000       # quick preview
    python scripts/gaussian_splat.py data/colmap/<scene> --data-factor 1    # full resolution (more VRAM)
    python scripts/gaussian_splat.py data/colmap/<scene> --test-every 0     # train on every frame
    python scripts/gaussian_splat.py data/colmap/<scene> --export-only      # re-export from checkpoint
    python scripts/gaussian_splat.py data/colmap/<scene> --aniso-weight 0.01 --exposure-comp

| Option | Default | Description |
|---|---|---|
| `colmap_dir` | required | Stage 1 output folder |
| `--out` | `data/splats/<scene>` | Output folder |
| `--steps` | 30000 | Training steps |
| `--data-factor` | 2 | Downscale images by this factor (`1` = full size, more VRAM and slower) |
| `--sh-degree` | 3 | Spherical-harmonic degree for view-dependent colour |
| `--ssim-lambda` | 0.2 | Weight of the D-SSIM term in the loss (the rest is L1) |
| `--grow-grad2d` | 0.0008 | Densification threshold (higher = fewer Gaussians, less VRAM) |
| `--test-every` | 8 | Hold out every Nth frame for evaluation (`0` = train on all) |
| `--white-bg` | off | White background for evaluation renders (helps with open sky) |
| `--ckpt-every` | 5000 | Save a checkpoint every N steps (`0` = off) |
| `--resume` | off | Continue from `<out>/checkpoint.pt` |
| `--export-only` | off | No training: write `splats.ply` and metrics from `<out>/checkpoint.pt` |
| `--vram-soft` | 6.5 | GB: stop densifying above this (training continues) |
| `--vram-hard` | 7.5 | GB: save a checkpoint and stop above this |
| `--aniso-weight` | 0.0 | Needle-shaped splat penalty weight (`0` = off; try `0.01`) |
| `--aniso-max` | 5.0 | Longest/middle axis ratio allowed before the penalty applies |
| `--exposure-comp` | off | Learn a per-image colour correction during training (handles exposure drift) |

### Output

`data/splats/<scene>/` contains:

- `splats.ply`: the trained Gaussians in the standard 3DGS `.ply` format
- `checkpoint.pt`: the latest checkpoint, used by `--resume` and `--export-only`
- `metrics.txt`: mean PSNR / SSIM / LPIPS on the held-out views
- `renders/`: each held-out view, with the ground truth on the left and the render on the right
- `renders_up/`, `renders_down/`: the same views tilted 35° up and down (no ground truth; for checking by eye)
- `exposure.csv`: the per-image gain and bias (only with `--exposure-comp`)

### How it works

One Gaussian is created per sparse point, coloured by that point and sized by
the distance to its nearest neighbours. Each step renders a random training
view and optimizes an L1 + D-SSIM loss. The background is random each step, so
half-transparent "fog" gets penalized. A spherical-harmonic band is added every
1000 steps. gsplat's default strategy clones and splits Gaussians with large
gradients, prunes transparent or oversized ones, and stops densifying halfway
through training. The position learning rate decays 100x over the run.

- **VRAM guard:** above `--vram-soft`, densification is frozen and training
  continues. Above `--vram-hard`, a checkpoint is saved and training stops.
- **Ctrl+C:** the first press finishes the current step, saves a checkpoint and
  stops. Rerun with `--resume` to continue. A second press quits immediately.
- **Needle penalty** (`--aniso-weight`): penalizes splats whose longest axis is
  much longer than their middle axis. Flat discs are not penalized.
- **Exposure compensation** (`--exposure-comp`): learns a colour matrix and
  offset for each image during training, so brightness changes between frames
  don't get baked into the splats. Evaluation renders don't use it.

### Things to know

- `--export-only` reads `data_factor`, `sh_degree` and `test_every` from the
  checkpoint, so the evaluation matches how the model was trained.
- If you change settings on a `--resume` run, the script warns you about any
  settings that differ from the checkpoint.
- The script imports PIL before pycolmap on purpose. With pycolmap 4.2.1 and
  Pillow 13, the other order corrupts the heap when saving PNGs.
- Website to look at final splats.ply:
    https://superspl.at/editor