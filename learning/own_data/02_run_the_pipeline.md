# 02 · Run the pipeline on your videos

A guided path through running the pipeline. The full instructions are in `scripts_unified/SETUP.md`;
this page tells you which parts you need, in which order, and what to expect. Section numbers below
(SETUP §2 and so on) refer to `SETUP.md`.

**You need:** your videos in `source/videos/` ([01_capture_videos.md §5](01_capture_videos.md#5-put-the-videos-where-the-pipeline-looks)).

---

## 1. Choose where to run

The splat (and the optional dense stage) needs an NVIDIA GPU. The other stages run on a CPU.

| Your machine | Route | Notes |
|---|---|---|
| Windows with an NVIDIA GPU | **All local** (`full_pipeline_local.ipynb`) | The tested setup: SETUP §2. |
| Any machine without an NVIDIA GPU | **All on Colab** (`full_pipeline_colab.ipynb`, GPU runtime) | SETUP §3. The Colab notebook has run in full only for the reference IMG_9176. |
| Any machine without an NVIDIA GPU, preferring to keep light stages local | **Local + handoff**: frames, SfM and mesh locally; splat on Colab | SETUP §6. Tested end to end only off Colab, on a simulated Drive folder. |
| Mac or Linux | See SETUP §7 | Not tested. |

---

## 2. Set up the environment

- **Local:** follow SETUP §2. In short: Python **3.10**, a virtual environment, open
  `scripts_unified/full_pipeline_local.ipynb` in VS Code with that environment as the kernel,
  uncomment and run the install cell once, then restart the kernel.
- **Colab:** follow SETUP §3. In short: copy the project (including `scripts_unified/` and
  `source/videos/`) to Google Drive, open `scripts_unified/full_pipeline_colab.ipynb`, set
  `PROJECT_ROOT` in the CONFIG cell to the project's path on Drive, pick a GPU runtime, run all.
  The first splat run on a new Colab runtime builds gsplat from source, which takes a while (SETUP
  §3, "gsplat on Colab").

Keep package versions the same on both sides if you mix local and Colab work. The notebook warns
when installed versions differ from the tested ones.

---

## 3. Run a quick test first

In the CONFIG cell, set `QUICK_TEST = True` and `VIDEOS` to one of your videos, then run all
(SETUP §4, "Quick test"). The quick test uses 960 px frames, 30 frames for SfM, and 1,000 splat
steps, and writes to `data_unified/_quick_test/`, separate from real results.

It checks that the environment, GPU and folders work. Its numbers say nothing about quality. On
the tested laptop it took about 6 minutes for frames (every frame of the video is still read),
about 75 s for SfM, and about 30 s for the splat.

---

## 4. Run the full pipeline

Set `QUICK_TEST = False` and run all. Leave the other settings at their defaults for a first run,
except:

- **A room filmed outward** (outward perimeter loop): set `MESH["sparse"]["roi_scale"]` to about 3
  ([01_capture_videos.md §1](01_capture_videos.md#1-choose-a-subject-and-a-filming-pattern)).
- **A dense mesh** (optional): set `DENSE["enabled"] = True` and `MESH["source"] = "dense"`. It
  needs an NVIDIA GPU and took about 1.2 hours for one reference video on Colab. Locally it needs
  the COLMAP program (SETUP §6), a route that hasn't been tested.

The notebook may ask questions (which environment, where to run heavy stages, what to do with
existing outputs). Each can be preset in CONFIG (SETUP §4). It prints a plan before running
anything; read it.

**How long it takes** (reference runs, per video, on a laptop RTX 3070):

| Stage | Short clip (15–20 s) | Long clip (2–3 min) |
|---|---|---|
| frames | under 1 min | 5–10 min |
| sfm (CPU) | 11–20 min | about 24 min (about 7.5 min on Colab GPU) |
| mesh (sparse) | seconds | seconds |
| splat | 20–23 min | 35–79 min |

---

## 5. If you used Colab: bring the results back

Copy each finished `data_unified/<video>/` folder from Drive into `data_unified/` in your local
project, keeping the structure. Google Drive's "Download" on a folder gives zip files; unzip them
so that the stage folders end up at `data_unified/<video>/<stage>/`.

For the handoff route, follow SETUP §6 steps 4–5 instead: copy the result folders back to the same
paths, then re-run the local notebook with `reuse` so the returned results are validated.

---

## 6. Optional: make a GIF

Once a video has a splat, from the project root:

```
python scripts_unified/make_gifs.py --video <your video name> --labels
```

This needs the local NVIDIA GPU environment. See [gif.md](../gif.md) for what it does and how to
choose `--start`, `--end`, `--step` and `--fps`.

---

## 7. View the results

`scripts_unified/visualize.ipynb` shows every run's frames, SfM, mesh and splat results (SETUP §8).
For 3D, open `mesh/mesh.ply` in MeshLab or Blender, and `splat/splat.ply` in a Gaussian-splat viewer
such as SuperSplat.

Next: [03_check_your_data.md](03_check_your_data.md).
