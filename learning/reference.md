# Reference

Look-up tables: the project layout, what each output file is, default settings, and where each step
lives in the code. For explanations, follow the links.

**Paths** are relative to the project root (the folder that contains `scripts_unified/`).

---

## 1. Project layout

```
<project root>/
  scripts_unified/           the pipeline code and notebooks (part of the repository)
    SETUP.md                 installing and running the pipeline
    full_pipeline_local.ipynb, full_pipeline_colab.ipynb, visualize.ipynb
    stage0_frames.py, stage1_sfm.py, stage_dense.py, stage2a_mesh.py, stage2b_splat.py
    run_control.py, paths.py, env_check.py, viz.py, make_gifs.py
  source/videos/             your videos (not in the repository)
  data_unified/              everything the pipeline writes (not in the repository)
```

---

## 2. Inside data_unified/

One full video folder (reference IMG_9205, with sizes):

```
data_unified/
  <video>/
    frames/                      65 MB   200 JPEGs, frames_log.csv, settings.json
    sfm/
      images/                    65 MB   copies of the frames for COLMAP
      database.db               121 MB   features and matches (SQLite)
      sparse/0/                  21 MB   raw mapper model
      sparse_best/               21 MB   the chosen model (same as sparse/0 when there's one model)
      sparse_points.ply         440 KB   sparse colored points
      undistorted/              157 MB   PINHOLE images + model; stereo/ is unused and empty
      camera_path.csv, metrics.json, summary.txt, settings.json
    dense/                               fused.ply, fused.ply.vis, settings.json (only if run)
    mesh/
      mesh.ply 144 KB, mesh.obj 280 KB, summary.json, settings.json
    splat/
      ckpt.pt                   250 MB   checkpoint (Gaussians + optimizer state)
      splat.ply                  83 MB   exported Gaussians for viewers
      eval/                      25 MB   metrics.json, gt/*.png, splat/*.png (25 each)
      config.json, log.json, settings.json
    gif/
      side_by_side.gif           19 MB   from make_gifs.py (not a pipeline stage)
    runs/<label>/<stage>/                outputs made with non-default settings
    report/                              figures saved by visualize.ipynb (if SAVE_REPORT = True)
  _quick_test/<video>/...                quick-test outputs, never mixed with real results
  [_quick_test/]_handoff/manifest.json   stages handed off to another machine
  _colab_wheels/<tag>/                   cached gsplat wheel for Colab
```

Sizes grow with the video: the reference IMG_9175 splat was 2.03 GB (`ckpt.pt`) and 669 MB
(`splat.ply`).

---

## 3. Output files by stage

| Stage | File | Contents | Explained in |
|---|---|---|---|
| frames | `frame_XXXX.jpg` | the kept frames | [01](full_pipeline/01_sharp_frames.md) |
| frames | `frames_log.csv` | `file`, `window`, `source_frame`, `sharpness` | [01 §1](full_pipeline/01_sharp_frames.md#1-what-the-code-does) |
| sfm | `sparse_best/*.bin` | cameras, poses, 2D features, 3D points with tracks | [02 §6](full_pipeline/02_structure_from_motion.md#6-whats-in-the-sfm-folder) |
| sfm | `undistorted/` | PINHOLE images and model, read by dense and splat | [02 §5](full_pipeline/02_structure_from_motion.md#5-undistortion) |
| sfm | `camera_path.csv` | `name`, `x`, `y`, `z` of each camera center | [knowledge.md §4](knowledge.md#4-camera-pose-where-the-camera-is-and-which-way-it-points) |
| sfm | `database.db` | keypoints, descriptors, matches, verified pairs | [02 §3](full_pipeline/02_structure_from_motion.md#3-matching-and-geometric-verification) |
| dense | `fused.ply` | dense points with colors and normals | [03 §3](full_pipeline/03_dense_reconstruction.md#3-fusion) |
| mesh | `mesh.ply`, `mesh.obj` | the trimmed Poisson mesh | [04](full_pipeline/04_poisson_mesh.md) |
| mesh | `summary.json` | point counts per step, mesh statistics | [04 §8](full_pipeline/04_poisson_mesh.md#8-reference-results) |
| splat | `ckpt.pt` | Gaussians, optimizer state, `cfg`, log | [05 §6](full_pipeline/05_gaussian_splatting.md#6-checkpoints-and-resuming) |
| splat | `splat.ply` | Gaussians in the standard 3DGS format | [05 §7](full_pipeline/05_gaussian_splatting.md#7-export-and-evaluation) |
| splat | `config.json` | training and densification settings, versions, GPU | [05 §5](full_pipeline/05_gaussian_splatting.md#5-densify-and-prune) |
| splat | `log.json` | `step`, `loss`, `n` (Gaussians), `peak_gb`, `sec` every 100 steps | [05 §5](full_pipeline/05_gaussian_splatting.md#5-densify-and-prune) |
| splat | `eval/` | held-out photos, renders, `metrics.json` | [evaluation.md §5](evaluation.md#5-what-gets-saved) |
| every stage | `settings.json` | the run record: status, settings, input fingerprints, versions, results | [06 §3](full_pipeline/06_run_control.md#3-running-a-stage-and-the-settingsjson-record) |

---

## 4. Default settings

From `scripts_unified/paths.py` (`DEFAULTS`). Changing any of these sends results to a
`runs/<label>/` folder.

| Stage | Setting: default |
|---|---|
| frames | `n_windows` 200, `max_side` 1920, `jpg_quality` 95, `work_width` 960 |
| sfm | `n_frames` all, `camera_model` OPENCV, `overlap` 20 |
| dense | `max_image_size` 1000, `geom_consistency` True (the stage is off by default) |
| mesh | `source` sparse |
| mesh (sparse) | `roi_scale` 1.0, `voxel` 0, `nb_neighbors` 20, `std_ratio` 2.0, `normal_knn` 30, `depth` 6, `density_quantile` 0.05, `min_cluster_frac` 0.01 |
| mesh (dense) | `roi_scale` 1.0, `voxel` 0.005, `nb_neighbors` 20, `std_ratio` 3.0, `normal_knn` 30, `depth` 10, `density_quantile` 0.1, `min_cluster_frac` 0.01 |
| splat | `max_steps` 30,000, `factor` 2, `bg` white, `ssim_lambda` 0.2, `seed` 42, `test_every` 8 |

**Quick test** (`QUICK_TEST_OVERRIDES`): `max_side` 960, `n_frames` 30, `max_image_size` 400,
`max_steps` 1,000.

Settings that only affect speed or memory, and never change the folder: `cache_gb`, `ckpt_every`,
`packed`, `show_previews`.

---

## 5. Where things happen in the code

Search the file for `def <name>` to find each one.

| What | File | Function |
|---|---|---|
| Sharpness score | `stage0_frames.py` | `sharpness` |
| Window loop | `stage0_frames.py` | `extract_sharp_frames` |
| SIFT features | `stage1_sfm.py` | `extract` |
| Sequential matching | `stage1_sfm.py` | `match` |
| Incremental mapping | `stage1_sfm.py` | `map_incremental` |
| Choosing the model | `stage1_sfm.py` | `pick_best` |
| Undistortion and outputs | `stage1_sfm.py` | `save_outputs` |
| Dense stage | `stage_dense.py` | `run` |
| Load points | `stage2a_mesh.py` | `load_points` |
| Crop to subject | `stage2a_mesh.py` | `crop_to_subject` |
| Outlier removal | `stage2a_mesh.py` | `remove_outliers` |
| Normal orientation | `stage2a_mesh.py` | `orient_normals` |
| Poisson | `stage2a_mesh.py` | `poisson` |
| Trim and clean | `stage2a_mesh.py` | `trim` |
| Load scene and test split | `stage2b_splat.py` | `load_scene` |
| Gaussian initialization | `stage2b_splat.py` | `init_params` |
| Learning rates | `stage2b_splat.py` | `make_optimizers` |
| Training loop | `stage2b_splat.py` | `train` |
| Export and metrics | `stage2b_splat.py` | `export_and_evaluate` |
| Defaults and quick-test values | `paths.py` | `DEFAULTS`, `QUICK_TEST_OVERRIDES` |
| Folder labels | `paths.py` | `Layout.stage_dir`, `stage_token`, `lineage` |
| Run plan | `run_control.py` | `Session.prepare`, `build_plan` |
| Stage execution and records | `run_control.py` | `_run_one`, `write_record` |
| Out-of-date check | `run_control.py` | `fingerprint`, `stale_reasons` |
| Handoff | `run_control.py` | `write_handoff`, `run_handoff`, `validate_returned` |
| GIF rendering | `make_gifs.py` | `load_gaussians`, `load_cameras`, `render`, `save_gif` |
| Viewing results | `viz.py` | `discover`, `show_*`, `splat_viewer` |
