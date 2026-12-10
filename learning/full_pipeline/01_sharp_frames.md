# 01 · Stage 0: sharp frames

**Purpose:** pick 200 sharp, evenly spread frames from the video.
**Code:** `scripts_unified/stage0_frames.py`. **Runs:** CPU (OpenCV).
**Input:** `source/videos/<video>.<ext>`.
**Output:** `data_unified/<video>/frames/frame_0000.jpg … frame_0199.jpg`, `frames_log.csv`,
`settings.json`.

**Before this:** [00_overview.md](00_overview.md); [knowledge.md §1](../knowledge.md#1-an-image-is-an-array-of-numbers)
(images as arrays).

---

## Contents

1. [What the code does](#1-what-the-code-does)
2. [The window formula](#2-the-window-formula)
3. [How sharpness is measured](#3-how-sharpness-is-measured)
4. [Settings](#4-settings)
5. [Reference results](#5-reference-results)
6. [Explain it back](#6-explain-it-back)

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

## 1. What the code does

Why not use every frame? Neighboring video frames are nearly identical, and the later stages slow
down with every extra image. A few hundred well-spread, sharp frames give SfM enough overlap
between neighbors while keeping everything manageable.

`extract_sharp_frames` reads the video **once**, frame by frame, and never holds more than two
frames in memory:

1. Read the frame count $T$ from the video header and split the video into $N = 200$ equal time
   windows.
2. For every frame, work out which window it belongs to (§2) and score its sharpness (§3).
3. Keep the best-scoring frame of the current window. When the next window starts, save the
   winner: shrink it so its longest side is at most `max_side` = 1920 (`resize_max_side`) and
   write it as a JPEG at quality 95.
4. After the last frame, save the last window's winner and write `frames_log.csv` with one row per
   saved frame: `file`, `window`, `source_frame` (its frame number in the video) and `sharpness`.

---

## 2. The window formula

$$
w(i) = \min\!\left(\left\lfloor \frac{i \cdot N}{T} \right\rfloor,\; N - 1\right)
$$

In plain English: frame number $i$ goes into window $w$ by its position in the video. The first
$T/N$ frames go into window 0, the next $T/N$ into window 1, and so on. The `min` catches the last
frame if the header's frame count is slightly off.

So each window holds about $T/N$ frames, and that number depends heavily on the video's length.
Reference runs:

| Video | Frames $T$ | Frames per window $T/200$ | Median gap between saved frames |
|---|---|---|---|
| IMG_9175 | 7,359 | 36.8 | 38 frames (0.63 s) |
| IMG_9176 | 5,477 | 27.4 | 28 frames (0.93 s) |
| IMG_9205 | 606 | 3.0 | 3 frames (0.10 s) |
| IMG_9207 | 425 | 2.1 | 2 frames (0.07 s) |

For the two short videos there's hardly any choice: each window holds 2–3 frames, and neighboring
saved frames are almost identical. That doesn't hurt SfM, but it makes the splat's test scores too
easy ([evaluation.md §6](../evaluation.md#6-why-the-scores-can-mislead)).

The gaps between saved frames aren't all equal even though the windows are: each window keeps its
sharpest frame, wherever in the window that falls.

### Exercise 1.A: how far apart are the saved frames?

**Needs:** setup block · opencv · a `frames` output and its video in `source/videos/` · reads only

```python
import csv, cv2
for v in VIDEOS:
    src = next((ROOT / "source" / "videos").glob(v + ".*"), None)
    log = DATA / v / "frames" / "frames_log.csv"
    if src is None or not log.exists():
        continue
    fps = cv2.VideoCapture(str(src)).get(cv2.CAP_PROP_FPS)
    frames = [int(r["source_frame"]) for r in csv.DictReader(open(log))]
    gaps = [(b - a) / fps for a, b in zip(frames, frames[1:])]
    print(f"{v}: {len(frames)} frames, mean gap {sum(gaps)/len(gaps):.3f} s, "
          f"min {min(gaps):.3f} s, max {max(gaps):.3f} s")
```

Question: the smallest gap can be just one video frame. How can two neighboring windows' winners
be that close?

<details><summary>Answer</summary>

If the sharpest frame of one window is its last frame and the sharpest of the next window is its
first frame, the two saved frames are adjacent in the video.
</details>

---

## 3. How sharpness is measured

`sharpness` converts the frame to grayscale, shrinks it to 960 pixels wide (`work_width`) and
applies the **Laplacian** filter. With OpenCV's default aperture, the Laplacian is this 3 × 3
kernel:

$$
\nabla^2 I(x, y) \approx I(x{+}1, y) + I(x{-}1, y) + I(x, y{+}1) + I(x, y{-}1) - 4\,I(x, y)
$$

In plain English: for every pixel, compare it with its four neighbors. In a flat area the result
is near 0; at an edge it's large (positive on one side, negative on the other).

The sharpness score is the variance of that response over all $P$ pixels:

$$
S = \frac{1}{P} \sum_{x,y} \left(\nabla^2 I(x,y) - \overline{\nabla^2 I}\right)^2
$$

In plain English: a sharp image has many strong edges, so the Laplacian swings far from its
average and the variance is high. Motion blur smears edges out, the Laplacian stays near 0
everywhere, and the variance drops.

**Why shrink to 960 px first?** It makes the score faster to compute and less sensitive to sensor
noise. It also puts 1080p and 4K frames on the same pixel scale. The score still depends heavily on
how much texture the scene has, so compare scores **within** one video, not between videos. The
reference runs' median scores were 728 (IMG_9175), 1,741 (IMG_9176), 40 (IMG_9205) and 74
(IMG_9207).

### Exercise 1.B: watch the sharpness score fall with blur

**Needs:** setup block · opencv · a `frames` output · reads only

```python
import csv, cv2
img = cv2.imread(str(DATA / VIDEO / "frames" / "frame_0050.jpg"))
def sharp(bgr, work_width=960):                 # same as stage0_frames.sharpness
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    s = work_width / g.shape[1]
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.Laplacian(g, cv2.CV_64F).var()
for k in (1, 5, 11, 21):
    b = img if k == 1 else cv2.GaussianBlur(img, (k, k), 0)
    print(f"blur kernel {k:2d}: sharpness {sharp(b):6.1f}")
print([r for r in csv.DictReader(open(DATA / VIDEO / "frames" / "frames_log.csv"))
       if r["file"] == "frame_0050.jpg"])
```

Question: the saved JPEG scores almost exactly what the log recorded for the original, uncompressed
video frame. Why does JPEG at quality 95 barely change the score, when a mild blur cuts it by three
quarters?

<details><summary>Example result (reference run IMG_9205) and answer</summary>

53.9 unblurred (the log recorded 53.85 for the original video frame), then 12.3, 3.5 and 1.7.

JPEG at quality 95 keeps edges almost intact: its losses are small and spread out. A blur, by
design, spreads every edge over several pixels, which is exactly what the Laplacian measures.
</details>

### Exercise 1.C: sharpness over time

**Needs:** setup block · matplotlib · a `frames` output · reads only

```python
import csv, matplotlib.pyplot as plt
vids = [v for v in VIDEOS if (DATA / v / "frames" / "frames_log.csv").exists()]
fig, ax = plt.subplots(len(vids), 1, figsize=(9, 2 * len(vids)), squeeze=False)
for a, v in zip(ax[:, 0], vids):
    rows = list(csv.DictReader(open(DATA / v / "frames" / "frames_log.csv")))
    a.plot([int(r["window"]) for r in rows], [float(r["sharpness"]) for r in rows])
    a.set_title(v); a.set_ylabel("sharpness")
ax[-1, 0].set_xlabel("window")
plt.tight_layout(); plt.show()
```

Question: where do the dips happen? Compare them with what you know of the filming (fast turns,
walking, changes in lighting).

---

## 4. Settings

| Setting | Default | Effect |
|---|---|---|
| `n_windows` | 200 | How many frames are kept. More frames give SfM more overlap but make every later stage slower. |
| `max_side` | 1920 | Longest side of the saved JPEGs. 4K frames are shrunk to 1080 × 1920 here. |
| `jpg_quality` | 95 | JPEG quality. |
| `work_width` | 960 | Width at which sharpness is measured. Affects which frame wins, not the saved image. |

---

## 5. Reference results

All four saved 200 frames, and the number of frames read matched the header every time.

| Video | Time | Note |
|---|---|---|
| IMG_9175 | 5 min 29 s | Mostly video decoding: every one of the 7,359 frames is read. |
| IMG_9176 | 9 min 53 s (Colab) | 4K frames take longer to decode. |
| IMG_9205 | 43 s | |
| IMG_9207 | 30 s | |

---

## 6. Explain it back

Without looking, explain this stage in under a minute. Then check whether you mentioned:

- why not every frame (near-duplicates, cost of later stages)
- 200 equal time windows, and how a frame's window is found from its position
- the Laplacian: compare each pixel with its neighbors; large at edges
- the score: the variance of the Laplacian, which blur lowers
- why sharpness is measured at 960 px, and why scores only compare within one video
- that short videos leave only 2–3 frames per window, and what that does later
