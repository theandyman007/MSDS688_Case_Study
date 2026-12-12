# How much footage does Gaussian splatting need?

[![Combined 3D model of the roosters](images/showpiece.png)](https://theandyman007.github.io/MSDS688_Case_Study/roosters/)

**[Open the interactive 3D viewer](https://theandyman007.github.io/MSDS688_Case_Study/roosters/)**

## 3D viewer walkthrough

A screen recording of the combined 3D model in the interactive viewer.

https://github.com/user-attachments/assets/d5e90499-31cc-4355-93ae-08cb2fee5a54

[Download the video](results/final_results.mp4)

## Overview

This experiment looks at two roosters, two bird salt shakers, and a flower vase. Three videos were taken from three different angles, and Gaussian splatting was used to turn them into 3D models. The main question is whether training with less data makes a difference in how well the 3D model renders, and if so, how much.

200 frames were taken from each video, and every 8th frame (25 total) was held out for testing. Each video was then trained three times, with 175, 75, and 25 training frames, and every version was tested on the same 25 held-out frames. Camera positions were calculated with COLMAP, and the models were trained in Brush for 7,000 steps with seed 42. Quality was measured with PSNR and SSIM on the test frames.

**Short answer:** cutting the footage by more than half (175 to 75 frames) barely changed the quality, but going down to 25 frames roughly doubled the pixel error. This pattern held for all three angles.

## What is Gaussian splatting?

Gaussian splatting is an AI technique that builds a 3D scene from regular photos or video. The scene is made of hundreds of thousands of small, fuzzy, colored blobs ("splats"). During training, the model renders the scene from the same camera positions as the real frames, compares its render to the real frame, and adjusts the blobs to reduce the difference. This repeats for thousands of steps until the renders closely match the real footage.

Before training, the model needs to know where the camera was for every frame. That step is done with COLMAP, which matches details across frames and calculates each camera position.

## Method

### 1. Capture
Three videos of the same scene were filmed from three different angles by walking slowly around the table. The scene stayed in one spot for all three videos.

### 2. Frame extraction
`scripts/extract_frames.py` splits each video into 200 equal time windows and keeps the sharpest frame from each window. Sharpness is measured with the variance of the Laplacian, a standard blur check. Frames are saved at up to 1920 pixels on the long side. `scripts/auto_extraction.py` runs this on every video in `source/videos`.

| Video | Frames in video | Frames kept |
|---|---|---|
| IMG_7439 | 493 | 200 |
| IMG_7440 | 626 | 200 |
| IMG_7441 | 710 | 200 |

### 3. Camera positions (COLMAP)
Each video was processed separately with COLMAP (feature extraction, sequential matching, and mapping). All 200 frames were placed for every video.

| Video | Frames placed | Mean reprojection error |
|---|---|---|
| IMG_7439 | 200 of 200 | 0.53 px |
| IMG_7440 | 200 of 200 | 0.58 px |
| IMG_7441 | 200 of 200 | 0.60 px |

### 4. Training (Brush)
All runs used the same settings: 7,000 steps, spherical harmonics degree 3, max image resolution 1920, seed 42, and an evaluation every 1,000 steps.

### 5. Keeping the test set fixed

Every run was tested on the same 25 frames (every 8th frame), and only the number of training frames changed. Think of the test frames as an exam the model never studies for. All three versions take the same exam, so any difference in score comes from how much footage they trained on.

![Which frames each run trained and tested on](images/same_test_frames.png)

The orange frames are the test frames, the same in every run. The green frames are what each model trained on. As the footage is cut, the nearest training frame moves from 1 frame away, to 2, then 4, which is the likely reason quality held up at 75 frames but dropped at 25.

Brush cuts the frames first and then picks the test frames, so the evaluation split was changed along with the frame count to keep the same 25 test frames in every run:

| Subsample frames | Evaluation split | Training frames | Test frames | Distance to nearest training frame |
|---|---|---|---|---|
| off | 1 out of 8 | 175 | 25 | 1 frame |
| every 2nd | 1 out of 4 | 75 | 25 | 2 frames |
| every 4th | 1 out of 2 | 25 | 25 | 4 frames |


## Results

| Training frames | IMG_7439 (PSNR / SSIM) | IMG_7440 (PSNR / SSIM) | IMG_7441 (PSNR / SSIM) |
|---|---|---|---|
| 175 | 31.36 / 0.930 | 32.61 / 0.917 | 28.94 / 0.929 |
| 75 | 30.89 / 0.926 | 32.59 / 0.914 | 28.36 / 0.924 |
| 25 | 28.73 / 0.908 | 30.56 / 0.892 | 25.03 / 0.897 |

Higher is better for both. Each video was tested on its own 25 frames from its own angle, so the raw scores should not be compared across videos. What can be compared is how much each video changes from its own 175-frame score:

![PSNR change vs training frames](results/psnr_change_vs_frames.png)

| Training frames | Average PSNR change | Average SSIM change | Pixel error vs 175 frames |
|---|---|---|---|
| 75 | -0.36 dB (range -0.02 to -0.58) | -0.004 | about 1.09x |
| 25 | -2.86 dB (range -2.05 to -3.91) | -0.026 | about 1.97x |

Raw scores for each angle:

![PSNR and SSIM vs training frames](results/quality_vs_frames.png)

## Main finding

With these numbers we can conclude that less data does make a difference, but only after a certain point. Cutting the frames by more than half (going from 175 to 75 frames) lowered PSNR by only 0.36 dB on average, which is about 9% more pixel error. Going down to 25 frames, PSNR dropped by 2.86 dB on average compared with 175 frames, which means about double the pixel error. This was true for all three angles, although the size of the drop varied from 2.05 dB to 3.91 dB depending on the angle. SSIM showed the same pattern, dropping by 0.004 at 75 frames and 0.026 at 25 frames.

A likely reason is how close each test frame is to the frames the model trained on. The videos were filmed with a slow, steady walk around the scene, so frames next to each other look almost the same. With 175 training frames, each test frame had a training frame right next to it (1 frame away). With 75 frames, the closest training frame was 2 frames away, which still looks almost identical, so the model could recreate the test view nearly as well. With 25 frames, the closest training frame was 4 frames away, so the camera had moved enough that the model had to fill in more of the view on its own, and that is where the errors showed up.

The takeaway is that more footage only helps up to a point. In this setup, about 75 frames per pass gave almost the same quality as 175, so the extra 100 frames added very little quality. What matters most is how far the camera moves between the training frames, so filming slowly and keeping the views close together is more important than collecting as many frames as possible.

## Limitations

- **Each setting was only run once per angle.** There were 9 runs in total (3 per video), and each took around 25 minutes to train, so it would have taken too much time to repeat them. Because of this, small differences, like the 0.02 dB change for IMG_7440, could just be random variation between runs.
- **The test frames come from the same videos as the training frames.** This means the scores measure how well the model fills in views between frames that were filmed, not how the model looks from angles that were never filmed, like directly above the scene.
- **The videos were filmed by hand.** It's hard to keep a steady hand and a steady speed, so the distance between frames wasn't always the same, and some frames may have small amounts of motion blur.
- **Things in the background moved during filming.** Gaussian splatting assumes nothing in the scene moves, so moving objects (for example, Camilo, my dog lying in the background of IMG_7440) can cause blurry or "ghost" spots and may lower the scores for that video.
- **Only three frame counts were tested.** Quality held up at 75 frames and dropped at 25, but the exact point where it starts to drop is somewhere in between and wasn't tested.
- **This was one scene filmed with one camera.** The "75 frames" result may not apply to other objects, cameras, or ways of filming.

## The combined 3D model

For the final model, every 3rd frame from all three videos (201 frames total) was combined into one COLMAP run using exhaustive matching, so the three angles connect into a single scene. All 201 frames were placed with a mean reprojection error of 0.76 px. The model was trained in Brush for 15,000 steps on all frames (no test split).

## Lessons learned

- **Exposure matters.** In a practice run, washed-out photos in bright sun lost the surface detail the software needs to match frames.
- **Keep the subject in one place.** Practice photos taken in two different spots split into two separate scenes that COLMAP could not connect.
- **Moving subjects cause ghosting.** A practice scan my dog, Camilo, came out soft and streaky, partly because Camilo moved between shots and Gaussian splatting assumes a still scene.
- **On a Mac, COLMAP was more stable on the CPU.** The GPU versions of feature extraction and matching crashed, while the CPU versions worked every time.


## Repository layout

```
README.md                         this write-up
images/
  showpiece.png                   combined 3D model
  same_test_frames.png            which frames each run trained and tested on
notebooks/
  analysis.ipynb                  loads the results, makes the tables and charts
results/
  results_log.csv                 one row per training run
  quality_vs_frames.png
  psnr_change_vs_frames.png
  final_results.mp4               screen recording of the 3D viewer
```

Videos, extracted frames, COLMAP outputs, and the trained `.ply` models are too large for GitHub. They're available in this [Google Drive folder](https://drive.google.com/drive/folders/1dbeEzHxFBNJ7KpcQ_e3JjYQz1yuwlzTf).

## How to reproduce

Tested on a MacBook Air (Apple M4). Training took about 22 to 28 minutes per run.

**Requirements:** Python with OpenCV, pandas, and matplotlib; [COLMAP](https://colmap.github.io/) (installed with Homebrew); the [Brush](https://github.com/ArthurBrussee/brush) desktop app; and optionally [SuperSplat](https://superspl.at/editor) for viewing and cleanup.

**1. Extract frames** (videos go in `source/videos`):
```
python scripts/auto_extraction.py
```

**2. Find camera positions for each video** (from the project folder):
```
for v in source/frames/*/; do
  name=$(basename "$v"); run="runs/$name"
  mkdir -p "$run/images" "$run/sparse"
  cp "$v"*.jpg "$run/images/"
  colmap feature_extractor --database_path "$run/database.db" --image_path "$run/images" --ImageReader.single_camera 1 --FeatureExtraction.use_gpu 0
  colmap sequential_matcher --database_path "$run/database.db" --FeatureMatching.use_gpu 0
  colmap mapper --database_path "$run/database.db" --image_path "$run/images" --output_path "$run/sparse"
done
```

**3. Train in Brush:** load a folder from `runs/`, use the settings in the Method section, and record PSNR, SSIM, splat count, and training time at step 7,000 in `results/results_log.csv`.

**4. Analyze:** run `notebooks/analysis.ipynb`.

## Tools

- [COLMAP](https://colmap.github.io/) for camera positions
- [Brush](https://github.com/ArthurBrussee/brush) for Gaussian splatting training
- [SuperSplat](https://superspl.at/editor) for viewing and cleaning the 3D models
- OpenCV, pandas, and matplotlib for frame extraction and analysis


