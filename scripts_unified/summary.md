# Unified pipeline: summary of the work

This merges the separate stage scripts and notebooks under `scripts/` into one pipeline that other
people can run on their own machine or Colab account:

video → sharp frames → SfM → (dense) → Poisson mesh, and → Gaussian splat

The task came from `data/prompt.md`. Setup and usage instructions for new users are in
`SETUP.md`.

## What was built (all in `scripts_unified/`)

| File | Purpose |
|---|---|
| `full_pipeline_local.ipynb` | Whole pipeline on a local machine. It has a commented-out install cell, one CONFIG cell, an environment check, the run plan, one cell per stage, and a finish cell. |
| `full_pipeline_colab.ipynb` | Same stages and settings on Colab. It has an active install cell that skips packages already installed, a marked `PROJECT_ROOT`, and `HANDOFF_ONLY` mode for running stages handed off by the local notebook. |
| `visualize.ipynb` | Views of every stage, a summary table across videos and runs, and an optional saved report. Runs locally and skips missing stages with a note. |
| `paths.py` | Folder layout and run labels, defaults, quick-test values, and the files each stage needs from its inputs. |
| `run_control.py` | Settings checks, prompts, `settings.json` records, out-of-date detection, the run plan, execution, and handoff and resume. |
| `env_check.py` | Python, package, GPU and CUDA checks; the gsplat test render; and the Colab gsplat wheel lookup and build. |
| `stage0_frames.py`, `stage1_sfm.py`, `stage_dense.py`, `stage2a_mesh.py`, `stage2b_splat.py` | The stages. Each uses the same method as the original scripts, with inputs and outputs listed in its docstring. |
| `viz.py` | Plotting and viewer code for `visualize.ipynb`. |
| `SETUP.md` | Setup, use, the folder layout, memory settings, other platforms, and what is and isn't tested. |

## Decisions made along the way (by the user)

- **Notebook setup:**
  - Ask which Python environment to use.
  - Put a commented-out install cell at the top of the local notebook. The Colab install cell is active and skips packages already at the right version.
  - All settings, including the mesh parameters, live in the CONFIG cell, each with a short comment.
- **Folder names:** a setting that differs from its default goes into the folder name, as high in the hierarchy as possible: `data_unified/<video>/runs/<label>/<stage>/`.
- **Mesh:** handles both sparse and dense points and defaults to **sparse**. The sparse defaults are the depth-6 parameters (voxel 0, nb 20, std 2.0, knn 30, depth 6, q 0.05, min cluster 0.01, roi 1.0). The dense defaults are those of `mesh_local` (voxel 0.005, std 3.0, depth 10, q 0.1).
- **Dense stage:** off by default. The dense workspace is deleted after a successful fusion (switchable). A missing required input stops the run and is reported. Mesh previews are off by default.
- **Colab hardware:** defaults to a CPU runtime with pycolmap; `COLAB_GPU = "auto"` switches to `pycolmap-cuda12` on a GPU runtime. gsplat on Colab uses a saved wheel that matches the runtime, or builds and saves one.
- **Local dense:** uses the COLMAP 4.2.1 CUDA binary. The code is written but untested; it wasn't downloaded.
- **Prompts and tests:**
  - The existing-data prompt always appears when outputs exist.
  - Quick-test splat runs use 1,000 steps.
  - No test runs without the user's approval.
- **Local environment:** the local environment `MSDS688_splat` was extended with open3d 0.20.0, plotly 7.2.0 and pandas 2.3.3. Only new packages were added.

## Main features

- **Videos:** `"all"`, one name, or a list.
- **Stage toggles:** every stage can be turned on or off. Results go to `data_unified/<video>/<stage>/`, or to a labelled run folder when settings differ from the defaults.
- **Quick test:** `QUICK_TEST` is a tiny run kept in `data_unified/_quick_test/`.
- **Records:** every stage folder has a `settings.json` record with its status, settings, input fingerprints, versions and results.
- **Existing outputs:** the prompt offers `reuse`, `overwrite`, `new_run` or `stop`, and can be preset. A run can be named with `RUN_NAME` and continued later.
- **Run plan:** printed before anything runs. A stage is blocked with a reason when:
  - an input is missing or lacks the files the stage reads
  - a reused output was made with different settings
  - a reused output fails its file check

  It also warns when outputs will go out of date.
- **Heavy stages:** dense and splat can run locally or be handed off. A handoff finishes everything else first, stops once, lists exactly what to copy, and validates the returned results.
- **Resume:** interrupted splat training resumes from its last checkpoint.

## Problems found and fixed during testing

1. **Notebook generator:** editing through a shell heredoc broke string escapes, causing a SyntaxError. All edits now go through the editor.
2. **Duplicate output:** the version table printed twice. The package table was empty when no stage ran locally; it now says so.
3. **Silent stage cells:** cells for external or blocked stages printed nothing. They now print a reason.
4. **Pin warning:** gsplat `1.5.3+pt24cu124` was wrongly reported as different from the `1.5.3` pin.
5. **Handoff note:** it listed items that had already been returned.
6. **Named runs:** they couldn't be continued across sessions. Added `RUN_NAME`.
7. **Resume:** an interrupted splat would have been cleared instead of resumed. Added the `resume` action.
8. **Reuse and settings:** `reuse` accepted an output made with different settings (a 300-step splat when 1,000 were requested). It now blocks and suggests `overwrite` or `new_run`.
9. **Colab default runtime:** the notebook defaulted to a GPU runtime. Removed that metadata, so it opens as CPU.
10. **Reuse gap:** a folder marked complete but missing files was treated as usable. Example: the SfM copy left on Drive by a handoff has only `undistorted/`, so a later mesh run would fail. Inputs and reused outputs are now checked at the plan stage.

## Tests run (Windows 11, RTX 3070 Laptop 8 GB, Python 3.10.11, quick-test mode, video IMG_9175)

All numbers below were printed or saved by the runs. Quick-test values say nothing about
real quality.

| Test | Result |
|---|---|
| Imports and folder labels | OK |
| Frames only | 200 frames; `frames_log.csv` byte-identical to the original `source/frames/IMG_9175` (checked again in two later runs) |
| `reuse` + SfM | 30/30 registered, 11,371 points, 0.30 px, 79 s |
| Dense handoff stop | clean stop, manifest written, dense mesh blocked while waiting |
| Sparse mesh | 4,499 vertices, 8,802 triangles, 3 pieces |
| Local splat, 300 steps | PSNR 20.33, SSIM 0.556, LPIPS 0.559 |
| Full splat handoff cycle (Colab notebook run off Colab on a simulated Drive folder) | 1,000 steps, 11,371 → 43,892 Gaussians, PSNR 22.82, SSIM 0.698, LPIPS 0.301; copied back and validated; corrupted returns rejected |
| `visualize.ipynb` | all cells ran with all stages present and with missing stages; no report folder written with `SAVE_REPORT = False` |
| Local notebook top to bottom, `overwrite` | frames 319.5 s; SfM 30/30, 11,357 points, 71.3 s; mesh 4,866 vertices / 9,532 triangles; splat PSNR 22.58, SSIM 0.682, LPIPS 0.309; the named run `handoff-test` left untouched |
| Colab notebook full-pipeline mode, off Colab, fresh simulated project | all stages ran; SfM 11,358 points; mesh 4,611 / 9,021; splat PSNR 22.69, SSIM 0.682, LPIPS 0.313 |
| Reuse-gap fix | the mesh on the partial SfM copy was blocked at the plan stage with the reason; a full `reuse` run reused all 4 stages, and all 320 data files were unchanged |
| `stop` | nothing changed |
| `new_run` | wrote only to `runs/newrun-test/` |
| keep-stale | listed as keep-stale with the out-of-date warning |
| Splat resume | interrupted during step 300, resumed at step 200 from the checkpoint and finished; losses at steps 200–500 matched the uninterrupted run |

SfM point counts varied slightly between identical runs (11,357 to 11,376), so later mesh and
splat numbers vary a little too.

## Not tested

- **Real Colab:** the Colab notebook on real Colab (installs, gsplat wheel build and reuse, Drive mounting, CPU and GPU runtimes).
- **Dense:** dense reconstruction by either route (Colab `pycolmap-cuda12` or local COLMAP), and therefore the dense mesh.
- **Full size:** full-size (non-quick) runs of the unified pipeline.
- **Other platforms:** anything other than Windows with an NVIDIA GPU.
- **Visuals:** the visuals of `visualize.ipynb` were produced but not checked by eye.

## Minor open items (not changed)

- After a splat resume, the `sec` values in `log.json` restart from 0 (they count time within each session).
- The run summary prints `done` for reused stages instead of `reused`.

## Current data in `data_unified/_quick_test/IMG_9175/`

- `frames/`, `sfm/`, `mesh/`, `splat/`: the default quick-test run from the top-to-bottom local test.
- `runs/handoff-test/splat/`: the splat returned in the handoff test. It's marked out of date, because the SfM it was built from was re-run.
- `../_handoff/manifest.json`: the manifest from the handoff tests.

The other test run folders (`newrun-test`, `resume-test`, `resume-test2`) were deleted on request.
