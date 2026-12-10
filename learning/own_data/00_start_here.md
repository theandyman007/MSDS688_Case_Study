# Using your own data: start here

The walkthroughs work without any data: they explain every idea and show the reference runs'
numbers as examples. To **run the exercises**, you need pipeline outputs of your own. This short
guide gets you there, starting from wherever you are.

**Paths** are relative to the project root: the folder that contains `scripts_unified/`.

---

## Before you start

- You need a copy of this project with `scripts_unified/` in it.
- `source/` and `data_unified/` aren't part of the shared repository, so a fresh copy won't have
  your videos or any outputs. The pipeline creates `data_unified/` itself; you create
  `source/videos/`.
- Running the pipeline needs the environment described in `scripts_unified/SETUP.md` (Python 3.10
  locally, or Google Colab).

---

## Which describes you?

**1. I already have pipeline outputs in `data_unified/<video>/`.**
For example, you ran `full_pipeline_local.ipynb` or `full_pipeline_colab.ipynb` before.
→ Go to [03_check_your_data.md](03_check_your_data.md) to confirm they're complete and usable.

**2. I have pipeline outputs, but somewhere else** (for example still on Google Drive after a Colab
run).
→ Copy the whole `data_unified/<video>/` folder into `data_unified/` in your local project,
keeping the folder structure exactly as it is. Then go to
[03_check_your_data.md](03_check_your_data.md).

**3. I have videos, but haven't run the pipeline.**
→ Check them against the list in [01_capture_videos.md §4](01_capture_videos.md#4-check-a-video-you-already-have),
put them in `source/videos/`, then go to [02_run_the_pipeline.md](02_run_the_pipeline.md).

**4. I have no videos yet.**
→ Start at [01_capture_videos.md](01_capture_videos.md).

---

## The whole path

```
 01_capture_videos.md          film, check, copy into source/videos/
          │
          ▼
 02_run_the_pipeline.md        quick test, then the full run (local, Colab, or both)
          │
          ▼
 03_check_your_data.md         confirm every stage finished and looks right
          │
          ▼
 04_use_with_the_walkthroughs.md   point the exercises at your videos
```
