# 06 · Run control: how a run is managed

Files 01–05 cover the 3D reconstruction. This file covers the software around it, which decides
what runs, where results go, and how to avoid redoing or mixing up work. It also covers what runs
locally and what runs on Colab.

**Code:** `scripts_unified/run_control.py`, `scripts_unified/paths.py`, `scripts_unified/env_check.py`,
and the notebooks `full_pipeline_local.ipynb` and `full_pipeline_colab.ipynb`.

**How to install and run the pipeline** isn't covered here: see `scripts_unified/SETUP.md`, or
[own_data/02_run_the_pipeline.md](../own_data/02_run_the_pipeline.md) for a guided path.

---

## Contents

1. [The notebook, cell by cell](#1-the-notebook-cell-by-cell)
2. [Deciding what will happen](#2-deciding-what-will-happen)
3. [Running a stage and the settings.json record](#3-running-a-stage-and-the-settingsjson-record)
4. [Where results go: folder labels](#4-where-results-go-folder-labels)
5. [Handing heavy stages to Colab](#5-handing-heavy-stages-to-colab)
6. [Local vs Colab](#6-local-vs-colab)
7. [Viewing results](#7-viewing-results)
8. [Explain it back](#8-explain-it-back)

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

## 1. The notebook, cell by cell

`full_pipeline_local.ipynb`:

| Cell | What it does |
|---|---|
| Install (commented out) | `%pip install` lines for the pinned versions. Run once per environment. |
| Setup | Finds `scripts_unified/`, adds it to `sys.path`, imports and reloads every module, finds the project root. Sets `sys.dont_write_bytecode` so no `__pycache__` appears. |
| CONFIG | Every setting: `VIDEOS`, `QUICK_TEST`, `EXISTING_DATA`, `RUN_NAME`, and one block per stage (`FRAMES`, `SFM`, `DENSE`, `MESH`, `SPLAT`), each with `enabled` and its parameters. |
| Environment check | Asks you to confirm the Python environment, and lists the NVIDIA GPU (`env_check.confirm_environment`, `nvidia_smi`). |
| Plan | Builds a `Session` and calls `prepare()` (§2), then checks packages for the stages that will run, plus the GPU and gsplat or COLMAP if needed. |
| One cell per stage | `session.run_stage("frames")`, `("sfm")`, `("dense")`, `("mesh")`, `("splat")`. |
| Finish | `session.finish()`: prints the summary, or stops with handoff instructions. |

The notebook connects each stage name to its function, for example `"frames": stage0_frames.run`.
The local notebook uses `backend="colmap"` for dense; the Colab notebook uses `"pycolmap"`.

---

## 2. Deciding what will happen

`Session.prepare()`:

1. `build_settings` checks the CONFIG and, if `QUICK_TEST`, applies the small overrides
   (`paths.QUICK_TEST_OVERRIDES`): 960 px frames, 30 frames for SfM, 400 px depth maps, 1,000
   splat steps.
2. Lists `source/videos/`, picks the requested ones, and builds a `Layout` (§4).
3. Warns if an earlier handoff is still waiting for results.
4. `decide_where`: for dense and splat, run `local` or `external` (hand off to Colab).
5. `decide_existing`: if a video already has outputs, choose `reuse`, `overwrite`, `new_run` or
   `stop`. Only `overwrite` deletes anything.
6. `build_plan` picks one action per stage and video:

| Action | Meaning |
|---|---|
| `run` | Run the stage (its folder is cleared first). |
| `reuse` | A complete output with the same settings exists; keep it. |
| `keep-stale` | You chose reuse, but an input is being re-run, so the kept output will be out of date. |
| `resume` | An interrupted splat with a checkpoint: continue it. |
| `external` | Hand off this stage. |
| `returned` | A handed-off result was copied back; validate it before use. |
| `blocked` | An input is missing, incomplete, or made with different settings. The reason is printed and nothing runs. |
| `off` | Disabled in CONFIG. |

The plan is printed before anything runs. If any stage is blocked for a missing input, the run
stops there with the reasons.

---

## 3. Running a stage and the settings.json record

`_run_one`:

1. Clear the output folder. `safe_clear` refuses to delete anything that isn't a stage folder
   inside `data_unified/`.
2. Write `settings.json` with `status: "running"`.
3. Call the stage's `run(ctx)`. `ctx` carries the video, the output folder, the input folders and
   the settings.
4. On success, rewrite `settings.json` with `status: "complete"`, the finish time and the results.
   On an error, print it, mark the stage `failed`, and skip that video's later stages. Other videos
   carry on.

Because the record says `running` until the very end, an interrupted stage is recognized as
incomplete next time.

A record (`write_record`) holds:

| Field | Contents |
|---|---|
| `stage`, `video`, `status`, `quick_test` | what this is, and whether it finished |
| `settings`, `result_settings` | the settings used; the subset that affects results |
| `inputs` | for each input stage: its folder and a **fingerprint** (below) |
| `versions`, `platform` | package versions and the machine |
| `started_at`, `finished_at` | timestamps |
| `results` | the stage's main numbers (for example `registered`, `points3D`, `mean_reproj_px` for SfM) |

The **fingerprint** (`fingerprint`):

$$
\text{fingerprint}(\text{folder}) = \text{first 16 hex digits of } \operatorname{SHA\text{-}256}\big(\texttt{folder/settings.json}\big)
$$

In plain English: a short code computed from the input stage's record. Every time a stage runs,
its record changes (new times at least), so the code changes. If the SfM folder is re-run, the
mesh's stored SfM fingerprint no longer matches, and `stale_reasons` reports the mesh as **out of
date**. That's how the pipeline notices that a later result was built from an older version of an
earlier one.

### Exercise 6.A: check that nothing is out of date

**Needs:** setup block · any pipeline output · reads only

```python
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "scripts_unified"))
import paths, run_control
L = paths.Layout(ROOT, paths.DEFAULTS)
for st in paths.STAGES:
    d = L.stage_dir(VIDEO, st)
    if d.exists():
        print(f"{st:6s} fingerprint {run_control.fingerprint(d)}  "
              f"out of date: {run_control.stale_reasons(L, d) or 'no'}")
```

Question: open `data_unified/<video>/mesh/settings.json` and find the `sfm` fingerprint inside
`inputs`. Which line of the output above should it match?

<details><summary>Example result (reference run IMG_9176) and answer</summary>

All five IMG_9176 stages reported "no". The mesh record's `inputs.sfm.fingerprint` matches the
`sfm` line, because the mesh was built from that exact SfM run.
</details>

---

## 4. Where results go: folder labels

`Layout.stage_dir` decides each stage's folder. Every setting that changes results has a default
(`paths.DEFAULTS`). If all of a stage's settings, and the settings of every stage it reads from
(`lineage`), are at their defaults, the output goes to `data_unified/<video>/<stage>/`. Otherwise
it goes to `data_unified/<video>/runs/<label>/<stage>/`, where the label lists the differences with
short names (`stage_token`).

| Change | mesh goes to | splat goes to |
|---|---|---|
| none | `<video>/mesh` | `<video>/splat` |
| `MESH sparse roi_scale = 3` | `<video>/runs/mesh-roi3.0/mesh` | `<video>/splat` (unaffected) |
| also `FRAMES n_windows = 100` | `<video>/runs/frames-n100_mesh-roi3.0/mesh` | `<video>/runs/frames-n100/splat` |

That's why the reference IMG_9176 dense mesh is in `runs/mesh-dense/`: `source = "dense"` isn't the
default, and the dense stage's own settings are at their defaults, so the label is just
`mesh-dense`. Settings that only affect speed or memory (`cache_gb`, `ckpt_every`, `packed`,
`show_previews`) never change the folder.

### Exercise 6.B: predict a folder name

**Needs:** setup block · nothing else (pure path logic; works without any data, as long as
`scripts_unified/` is present)

```python
import sys, copy
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "scripts_unified"))
import paths
s = copy.deepcopy(paths.DEFAULTS)
s["mesh"]["sparse"]["roi_scale"] = 3.0
print(paths.Layout(ROOT, s).stage_dir("myvideo", "mesh").relative_to(ROOT))
s["frames"]["n_windows"] = 100
L = paths.Layout(ROOT, s)
print(L.stage_dir("myvideo", "mesh").relative_to(ROOT), "|",
      L.stage_dir("myvideo", "splat").relative_to(ROOT))
```

Question: change `s["splat"]["max_steps"]` instead. Which stages get a new folder, and why doesn't
the mesh?

<details><summary>Result and answer</summary>

The first two prints match the table above (with `myvideo` as the video). Changing only
`max_steps` gives the splat a new `runs/splat-steps…/splat` folder; the mesh doesn't read from the
splat, so its lineage is unchanged and it stays in the default folder.
</details>

---

## 5. Handing heavy stages to Colab

When dense or splat is set to `external`:

1. The local notebook runs everything else, then `finish` calls `write_handoff`. That writes
   `data_unified/[_quick_test/]_handoff/manifest.json` and prints exactly which files to copy to
   Drive (`sfm/undistorted/` and `sfm/settings.json`).
2. On Colab, `HANDOFF_ONLY = True` makes the notebook call `run_handoff`, which runs only the listed
   items.
3. You copy the result folders back and re-run locally with `reuse`. `validate_returned` checks
   that the result is complete, made with the same settings and made **from the same input** (the
   fingerprints match), and that its files pass the stage's own check.

The reference IMG_9176 run didn't use the handoff process. The whole video went through the Colab
notebook (frames, SfM, dense, dense mesh), and the results were brought back to the local machine.

**The Colab notebook's extras.** `full_pipeline_colab.ipynb` uses the same stage code, with these
changes:

- **Install cell:** installs `pycolmap-cuda12` on a GPU runtime (or CPU `pycolmap`), skipping
  anything already at the right version.
- **Local VM disk:** frames and SfM are computed on the VM's own disk (`/content/work`) and then
  copied to Drive, because COLMAP's SQLite database is unreliable on Drive. The dense workspace
  and the splat's copy of the training data also live on the VM disk.
- **gsplat:** Colab's torch version changes over time, so gsplat is built from source once and the
  wheel is cached in `data_unified/_colab_wheels/<tag>/` (`env_check.ensure_gsplat_colab`).

---

## 6. Local vs Colab

**What runs where (as designed):**

| Stage | Local (Windows, NVIDIA GPU) | Colab |
|---|---|---|
| frames | CPU | CPU |
| sfm | CPU pycolmap (pip's Windows build has no CUDA) | GPU with `pycolmap-cuda12` |
| dense | COLMAP CUDA binary, **untested** | GPU, `pycolmap-cuda12`: ran for the reference IMG_9176 |
| mesh | CPU | CPU |
| splat | GPU, the prebuilt gsplat 1.5.3 wheel | GPU, gsplat built from source once |

**What moved in the reference runs:** IMG_9176's frames, SfM, dense and dense mesh were made on
Colab and brought to the laptop. The default sparse mesh and the splat for IMG_9176 were then made
locally **from the Colab SfM output**. The other three videos ran entirely locally.

**Version differences recorded in `settings.json`:**

| | Local runs | IMG_9176 Colab runs |
|---|---|---|
| Python | 3.10.11 | 3.13.16 |
| numpy | 2.2.6 | 2.4.6 |
| pycolmap | 4.2.1 (CPU) | 4.2.1 (`pycolmap-cuda12`) |
| open3d | 0.20.0 | 0.20.0 |
| opencv-python | 5.1.0.95 | 5.1.0.95 |
| torch | 2.4.1+cu124 | 2.14.1+cu130 |

The libraries that shape the reconstruction (pycolmap, open3d, opencv) had the same versions on
both. The main source of difference is that Colab's SfM ran with CUDA, so feature extraction
probably used GPU SIFT, whose keypoints can differ slightly from CPU SIFT. A local re-run of
IMG_9176's SfM therefore wouldn't be bit-identical. torch differs a lot, but it isn't used by
frames, SfM, dense or mesh, and the IMG_9176 splat trained locally with the local torch.

---

## 7. Viewing results

- `scripts_unified/visualize.ipynb` with `viz.py` finds every run in `data_unified/` and shows
  frames, SfM, dense, mesh and splat results. It never runs a stage.
- `scripts_unified/make_gifs.py` renders the splat from each camera pose and writes a GIF next to
  the original frames ([gif.md](../gif.md)).
- External viewers: `splat/splat.ply` in a Gaussian-splat viewer such as SuperSplat;
  `mesh/mesh.ply` or `dense/fused.ply` in MeshLab or Blender.

---

## 8. Explain it back

Without looking, explain how the pipeline avoids redoing or mixing up work. Then check whether you
mentioned:

- the plan printed before anything runs, with one action per stage and video
- `settings.json` written as `running` first and `complete` last, so interruptions are detected
- fingerprints of input records, used to spot out-of-date outputs
- default folders vs `runs/<label>/` for non-default settings, including the settings of earlier
  stages
- only `overwrite` deletes anything
- handing dense or splat to Colab, and validating what comes back
