# 01 · Capture your videos

How to film a video that this pipeline can reconstruct well, and how to hand it to the pipeline.

The advice comes from how the pipeline works (explained in [full_pipeline/](../full_pipeline/00_overview.md))
and from what happened with the four reference videos. Where something hasn't been tested, it says
so.

---

## 1. Choose a subject and a filming pattern

The pipeline works best on a **still** scene with **plenty of texture** (patterns, objects, edges),
filmed from many overlapping viewpoints. Pick the pattern that suits the subject:

| Pattern | How | Good for | In the reference runs |
|---|---|---|---|
| **Inward orbit** | Stand 5–10 ft from the subject and walk full circles around it, keeping the camera pointed at it the whole time. The reference videos did three circles. | A single object or centerpiece you can walk all the way around | IMG_9175, IMG_9176: everything worked as designed |
| **180° arc** | Walk a half circle around the scene while filming it. | A scene you can only see from one side (a storefront, a patio, a wall display) | IMG_9207: worked; the mesh crop kept 97% of the points |
| **Outward perimeter loop** | Walk along the walls of a room, pointing across it at the opposite wall. | A room | IMG_9205: SfM and the splat worked, but the **default mesh crop removed the walls**. A mesh needs a larger `roi_scale` (see below). |

**Why the pattern matters for the mesh:** the mesh stage keeps only the points within a sphere
around the spot all cameras look at, with a radius equal to the typical camera distance
([04_poisson_mesh.md §3](../full_pipeline/04_poisson_mesh.md#3-crop-to-the-subject)). That fits
a subject *inside* the ring of cameras. For a room filmed outward, set `MESH["sparse"]["roi_scale"]`
to about 3 in the notebook's CONFIG cell. For the reference room, that kept 27,453 of 29,949 points
instead of 153; the resulting mesh itself hasn't been tested.

---

## 2. How long to film

The frame stage always keeps **200 frames**, however long the video is.

| Reference video | Length | Time between kept frames | Effect |
|---|---|---|---|
| IMG_9175 | 123 s | about 0.6 s | good |
| IMG_9176 | 183 s | about 0.9 s | good |
| IMG_9205 | 20 s | about 0.1 s | near-duplicate frames; inflated splat test scores |
| IMG_9207 | 14 s | about 0.07 s | near-duplicate frames; inflated splat test scores |

All four reconstructed, but the short clips wasted most of their 200 frames on near-copies and made
the splat's held-out scores look much better than they are
([evaluation.md §6](../evaluation.md#6-why-the-scores-can-mislead)). The reference runs suggest
filming for **a couple of minutes** for an orbit. Lengths between 20 s and 2 minutes weren't tried.

Longer and higher-resolution videos take longer in the frame stage, because every frame is decoded:
about 5.5 minutes for the 2-minute 1080p reference video, and about 10 minutes for the 3-minute 4K
one (on Colab).

---

## 3. While filming

These follow from how the stages work:

- **Move slowly and smoothly; turn gently.** Fast motion blurs frames. The frame stage picks the
  sharpest frame in each window, but if a whole stretch is blurred, it has nothing good to choose
  ([01_sharp_frames.md §3](../full_pipeline/01_sharp_frames.md#3-how-sharpness-is-measured)).
- **Keep neighboring views overlapping.** SfM links frames by matching features between them. A
  sudden jump in view leaves frames with nothing to match.
- **Don't zoom.** SfM solves **one** shared set of lens parameters for the whole video
  (`CameraMode.SINGLE`), which assumes the focal length never changes.
- **Keep the scene still.** People walking through, moving cars, swaying branches or your own
  shadow break the matching assumptions and appear as blur or "floaters" in the splat.
- **Prefer texture.** Plain walls, glass, mirrors and shiny surfaces give few reliable features. A
  room of plain walls (reference IMG_9205) averaged 3,650 features per frame, against 12,363 for a
  textured scene (IMG_9175).
- **Keep lighting steady.** Even, unchanging light helps matching. (Whether to lock the phone's
  exposure wasn't tested; locking it keeps brightness consistent between frames.)
- **Resolution:** 1080p is enough. Frames are shrunk to at most 1920 px on their longest side
  anyway; 4K only makes the frame stage slower.

---

## 4. Check a video you already have

Before running the pipeline on a video, check:

- [ ] The scene is mostly still.
- [ ] The camera moves around the subject (an orbit or arc), not just turning on the spot. SfM
      needs the camera to change *position* to triangulate.
- [ ] No zooming.
- [ ] Not mostly blurred, and no long stretches pointed at a plain surface.
- [ ] Long enough that 200 frames aren't near-copies (§2).

---

## 5. Put the videos where the pipeline looks

1. Create the folder `source/videos/` in the project root if it doesn't exist.
2. Copy your videos into it. Accepted extensions: `.mp4`, `.mov`, `.avi`, `.mkv`, `.m4v`.
3. Give each video a unique name. Output folders are named after the file name without its
   extension (`patio.mov` → `data_unified/patio/`), so two files can't share a name, even with
   different extensions. Letters, digits, `-`, `_` and `.` are safest.

Video files are large (the 3-minute 4K reference video is about 1 GB), and `source/` isn't part of
the shared repository, so keep your own backup.

Next: [02_run_the_pipeline.md](02_run_the_pipeline.md).
