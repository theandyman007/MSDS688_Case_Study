# 03 · Check your data

Confirm that your outputs are where the walkthroughs expect them, that every stage finished, and
that the results look sensible. Everything on this page only reads files.

Run the code in a Python session (for example a scratch notebook) using the pipeline's environment,
from anywhere inside the project folder.

---

## 1. Status of every video and stage

```python
import json
from pathlib import Path
ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "scripts_unified").is_dir())
DATA = ROOT / "data_unified"
STAGES = ["frames", "sfm", "dense", "mesh", "splat"]
EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}

vdir = ROOT / "source" / "videos"
videos = sorted(f.stem for f in vdir.iterdir() if f.suffix.lower() in EXTS) if vdir.is_dir() else []
outputs = sorted(p.name for p in DATA.iterdir()
                 if p.is_dir() and not p.name.startswith("_")) if DATA.is_dir() else []
print("project root:", ROOT)
print("videos in source/videos/:", videos or "none")
print("videos with outputs in data_unified/:", outputs or "none")
print("videos not processed yet:", sorted(set(videos) - set(outputs)) or "none")

def runs(video_dir):
    """The default folders, plus every labelled run under runs/."""
    yield "(default)", video_dir
    if (video_dir / "runs").is_dir():
        for r in sorted((video_dir / "runs").iterdir()):
            yield f"runs/{r.name}", r

for v in outputs:
    for label, base in runs(DATA / v):
        cells = []
        for st in STAGES:
            rec = base / st / "settings.json"
            status = json.loads(rec.read_text()).get("status", "?") if rec.exists() else "-"
            cells.append(f"{st} {status}")
        if any(not c.endswith(" -") for c in cells):
            print(f"{v:12s} {label:22s} " + " | ".join(cells))
    gif = DATA / v / "gif" / "side_by_side.gif"
    print(f"{'':12s} gif: {'yes' if gif.exists() else 'no'}")
```

**What to look for:**

- Every stage you ran says `complete`. `-` means the stage wasn't run (normal for `dense`, which is
  off by default).
- `running` means the stage was interrupted: re-run the pipeline with `reuse` and it will redo (or,
  for the splat, resume) it.
- A video listed under "not processed yet" needs [02_run_the_pipeline.md](02_run_the_pipeline.md).
- If `data_unified/` has no video folders but you ran the pipeline on Colab, copy the results back
  first ([02_run_the_pipeline.md §5](02_run_the_pipeline.md#5-if-you-used-colab-bring-the-results-back)).
- Outputs under `runs/<label>/` were made with non-default settings
  ([06_run_control.md §4](../full_pipeline/06_run_control.md#4-where-results-go-folder-labels)).
  Most exercises read the default folders, so make sure the stages you want to study are in the
  default folders too.

---

## 2. Key numbers per video

```python
def results(v, st):
    p = DATA / v / st / "settings.json"
    return json.loads(p.read_text()).get("results") if p.exists() else None

for v in outputs:
    print(f"\n{v}")
    f = results(v, "frames")
    if f:
        print(f"  frames: {f['frames_saved']} saved of {f['frames_read']} read")
    s = results(v, "sfm")
    if s:
        print(f"  sfm:    {s['registered']}/{s['total']} registered, {s['n_models']} model(s), "
              f"{s['points3D']:,} points, mean error {s['mean_reproj_px']:.3f} px")
    d = results(v, "dense")
    if d:
        print(f"  dense:  {d['points']:,} points")
    m = results(v, "mesh")
    if m:
        p = m["points"]
        print(f"  mesh:   points {p['loaded']:,} -> crop {p['cropped']:,} -> clean "
              f"{p['after_outliers']:,}; {m['mesh']['vertices']:,} vertices, "
              f"{m['mesh']['connected_pieces']} piece(s)")
    g = results(v, "splat")
    if g:
        mm = g["mean"]
        print(f"  splat:  {g['steps']:,} steps, {g['num_gaussians']:,} Gaussians, PSNR "
              f"{mm['psnr']:.2f}, SSIM {mm['ssim']:.3f}, LPIPS {mm['lpips']:.3f}")
```

---

## 3. Does each stage look right?

Compare the numbers from §2 with these checks. The reference values are what the four reference
videos gave.

**frames**
- [ ] `frames_saved` is 200 (or your `n_windows`), and `frames_read` matches the video's length.
- [ ] Looking at a few `frames/frame_*.jpg`: sharp, and they cover the whole walk.

**sfm**
- [ ] All or nearly all frames registered (reference: 200/200 every time).
- [ ] One model (`n_models` = 1). Several models means matching broke somewhere, and only the
      largest is used.
- [ ] Mean reprojection error under about 1 px (reference: 0.44–0.64 px).
- [ ] The camera path matches how you filmed
      ([02_structure_from_motion.md Exercise 2.B](../full_pipeline/02_structure_from_motion.md#exercise-2b-plot-the-camera-path)).

**dense** (if run)
- [ ] Many times more points than SfM (reference: 1.9 million vs 95 thousand).

**mesh**
- [ ] The crop kept most of the points. If `crop` is a small fraction of `loaded` (reference
      IMG_9205: 153 of 29,949), the subject was probably outside the ring of cameras: re-run the mesh
      with a larger `roi_scale`
      ([04_poisson_mesh.md §3](../full_pipeline/04_poisson_mesh.md#3-crop-to-the-subject)).
- [ ] Opening `mesh/mesh.ply` shows a recognizable rough shape (a sparse mesh is coarse by design).

**splat**
- [ ] `steps` equals the setting (30,000 by default).
- [ ] The renders in `splat/eval/splat/` resemble the photos in `splat/eval/gt/`.
- [ ] If the scores look very high, check the video's length first
      ([evaluation.md §6](../evaluation.md#6-why-the-scores-can-mislead)).

---

## 4. When something is wrong

| Symptom | Likely cause | What to try |
|---|---|---|
| SfM registered only part of the video | Too little overlap or texture in part of the walk; blur | Check that stretch of the video; refilm more slowly, or with more texture in view |
| SfM made several models | Matching broke between parts of the walk | As above; check which pairs were matched ([Exercise 2.A](../full_pipeline/02_structure_from_motion.md#exercise-2a-which-pairs-were-matched)) |
| Mean reprojection error well above 1 px | Moving objects, zooming, or a poor lens solution | Refilm without zooming and with a still scene |
| Mesh crop kept very few points | Subject outside the ring of cameras (outward filming) | Larger `roi_scale` |
| Mesh is a blob with no detail | Expected for a sparse mesh at depth 6 | A dense mesh, or a higher `depth` |
| Splat is hazy, with floating blobs | Areas seen from few angles, or things that moved | Film more viewpoints; keep the scene still |
| A stage says `running` | Interrupted | Re-run with `reuse` |
| A stage is `blocked` in the plan | A required input is missing or incomplete | Read the printed reason (`scripts_unified/SETUP.md` §4) |

Next: [04_use_with_the_walkthroughs.md](04_use_with_the_walkthroughs.md).
