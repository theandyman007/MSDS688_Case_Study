# 07 · Results and limitations

The reference runs side by side, how to read them, and the pipeline's known limits.

**Before this:** files 01–05; [evaluation.md](../evaluation.md).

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

## 1. Results across the reference videos

| | IMG_9175 | IMG_9176 | IMG_9205 | IMG_9207 |
|---|---|---|---|---|
| Filming | inward orbit | inward orbit | outward perimeter loop | 180° arc |
| Video | 123 s, 60 fps | 183 s, 4K 30 fps | 20 s, 30 fps | 14 s, 30 fps |
| Frames per window | 36.8 | 27.4 | 3.0 | 2.1 |
| SfM registered | 200/200 | 200/200 | 200/200 | 200/200 |
| SfM points | 94,773 | 94,681 | 29,949 | 45,535 |
| Mean reproj. error | 0.465 px | 0.441 px | 0.580 px | 0.635 px |
| Dense points | – | 1,900,675 | – | – |
| Sparse mesh vertices | 6,225 | 5,602 | 1,926 (crop failed) | 4,514 |
| Dense mesh vertices | – | 1,243,402 | – | – |
| Final Gaussians | 2,836,043 | 2,449,994 | 365,113 | 424,738 |
| Splat PSNR / SSIM / LPIPS | 25.58 / 0.843 / 0.096 | 27.34 / 0.896 / 0.077 | 38.39 / 0.970 / 0.124 | 35.72 / 0.975 / 0.053 |

How to read it:

- **SfM worked everywhere:** every frame registered, with sub-pixel error.
- **The long videos have more points and Gaussians** because their frames are spread over more of
  the scene, and their textures give more features.
- **The IMG_9205 mesh doesn't count:** the crop removed the walls
  ([04_poisson_mesh.md §3](04_poisson_mesh.md#3-crop-to-the-subject)).
- **Splat scores aren't comparable between short and long videos**
  ([evaluation.md §6](../evaluation.md#6-why-the-scores-can-mislead)). Among the long videos,
  IMG_9176 scores better than IMG_9175 on all three metrics. Among the short ones, IMG_9207 is
  perceptually better (LPIPS) despite its lower PSNR.

### Exercise 7.A: build this table from the records

**Needs:** setup block · `sfm`, `mesh` and `splat` outputs · reads only

```python
import json
def results(v, st):
    p = DATA / v / st / "settings.json"
    return json.loads(p.read_text())["results"] if p.exists() else None
for v in VIDEOS:
    sfm, mesh, splat = results(v, "sfm"), results(v, "mesh"), results(v, "splat")
    if not (sfm and mesh and splat):
        print(v, "is missing a stage; skipped")
        continue
    print(v, sfm["registered"], sfm["points3D"], round(sfm["mean_reproj_px"], 3),
          mesh["mesh"]["vertices"], splat["num_gaussians"],
          {k: round(x, 3) for k, x in splat["mean"].items()})
```

Every number in the table above comes from these records (`settings.json` → `results`).

---

## 2. Limitations and caveats

1. **The crop assumes an inward orbit.** It removes the subject when filming outward (IMG_9205). A
   larger `roi_scale` keeps the walls, but that mesh hasn't been run.
2. **Fixed window count.** 200 windows over a 14 s video gives near-duplicate frames. That's fine
   for SfM but inflates splat test scores and wastes training views.
3. **Held-out views aren't fully independent.** Their poses came from SfM on all frames.
4. **Sequential matching used only gaps that are powers of two**, not the 20 neighbors the setting
   suggests ([02_structure_from_motion.md §3](02_structure_from_motion.md#3-matching-and-geometric-verification)).
   That didn't cause failures; the reason in pycolmap 4.2.1 hasn't been confirmed.
5. **Scale is arbitrary.** No measurement in meters is possible without a known reference in the
   scene.
6. **Meshes aren't watertight,** by design of the trim step. Sparse depth-6 meshes are coarse.
7. **The scene must hold still.** Moving people, objects or changing light break the matching
   assumptions and produce floaters in the splat.
8. **Untested routes:** local dense with the COLMAP binary, the dense mesh for any video but
   IMG_9176, and Colab runs other than the IMG_9176 run.
9. **Out-of-date docs:** `scripts_unified/SETUP.md` §9 and `scripts_unified/summary.md` still list
   dense as untested, although the IMG_9176 run used it.
10. **Timing noise:** each train time was measured once, so they aren't benchmarks.

---

## 3. Explain it back

Without looking, answer each of these. Then check against §1 and §2.

- Which numbers show that SfM worked, and what were they?
- Why does the IMG_9205 mesh not count?
- Why can't you conclude that the short videos produced better splats?
- Name three limitations, and for each, what would fix or test it.
