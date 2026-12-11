# 3D Scene Reconstruction from Video

**A case study for Regis University class MSDS688: Artificial Intelligence**

Alec Naughton, Andrew Richardson, and Tania Aguilar

<table>
  <tr>
    <td align="center"><img src="images/office_alec.jpg" width="160" alt="Gaussian splat of an office"><br><sub><b>Office</b> (Alec)</sub></td>
    <td align="center"><img src="images/living_room_andy.jpg" width="160" alt="Gaussian splat of a living room"><br><sub><b>Living room</b> (Andy)</sub></td>
    <td align="center"><img src="images/patio_andy.jpg" width="160" alt="Gaussian splat of a patio"><br><sub><b>Patio</b> (Andy)</sub></td>
    <td align="center"><a href="https://theandyman007.github.io/MSDS688_Case_Study/roosters/"><img src="images/tabletop_tania.jpg" width="160" alt="Gaussian splat of a tabletop scene"></a><br><sub><b>Tabletop</b> (Tania)</sub></td>
  </tr>
</table>

Gaussian splats of the four scenes we reconstructed. **[Open the tabletop scene in the interactive 3D viewer](https://theandyman007.github.io/MSDS688_Case_Study/roosters/)** and drag to look around.

## Purpose

Turn an ordinary video into a 3D scene you can explore from any angle. Our goals were to:

- **Build it:** a pipeline that takes a video to a finished 3D model in a few steps (frames → camera positions → mesh or Gaussian splat)
- **Test it on real places:** an office, a living room, a patio, and a tabletop scene
- **Find what affects quality:** like the camera lens and how much footage the model needs

## What is Gaussian splatting?

Gaussian splatting is an AI technique from 2023 that builds a realistic 3D scene from regular photos or video. The scene is made of hundreds of thousands to millions of small, fuzzy, colored blobs ("splats"). During training, the model renders the scene from each camera position, compares the render to the real frame, and adjusts the splats to shrink the difference. This repeats thousands of times until the renders closely match the real footage.

We also built meshes with **photogrammetry**, the older approach, which connects matched points into a solid polygon surface. A mesh gives solid, measurable geometry, while a splat captures appearance much better, including reflections, fine detail, and backgrounds. The [project guide](3D%20Reconstruction%20Project%20%26%20Capture%20Guide.md) explains both methods in more depth.

## The pipeline

```
video ─► frames ─► camera positions ─┬─► mesh (photogrammetry)
                                      └─► Gaussian splat
```

| Stage | What it does | Main library | Needs |
|---|---|---|---|
| 0: Frames | Keeps the sharpest frame from each of 200 equal time windows | OpenCV | CPU |
| 1: Camera positions | Works out where the camera was for each frame and builds a sparse 3D point cloud (Structure from Motion) | COLMAP (pycolmap) | CPU |
| 2A: Mesh | Cleans the points and builds a Poisson surface mesh, from the sparse points or an optional dense point cloud | Open3D | CPU (dense: NVIDIA GPU) |
| 2B: Gaussian splat | Trains the splats and scores them on held-out frames | PyTorch, gsplat | NVIDIA GPU |

There are two ways to run it:

- **Unified pipeline (recommended):** the notebooks in [`scripts_unified/`](scripts_unified/) run every stage in order, pass each stage's output to the next automatically, use one shared settings cell, and resume after a crash or interruption. They run locally or on Google Colab. See [Andy's unified pipeline README](scripts_unified/README.md).
- **Stage by stage:** one command-line script per stage in [`scripts/`](scripts/). See [Alec's stage-by-stage README](scripts/README.md) for every option.

Install the Python packages with `pip install -r requirements.txt`. Splat training with gsplat needs an NVIDIA GPU. On a Mac, the frame count experiment used the [Brush](https://github.com/ArthurBrussee/brush) app for training instead.

## Results

Each of us tested a different question. PSNR and SSIM (higher is better) and LPIPS (lower is better) compare renders against real frames the model never trained on. Each scene, camera, and tool was different, so scores can only be compared within one person's experiment, not between people.

### Alec: office scene and camera lens

| Run | PSNR | SSIM | LPIPS |
|---|---|---|---|
| First office run | 7.27 | 0.5997 | 0.3502 |
| Wide-lens office run | 14.17 | 0.8775 | 0.1779 |

- A wide-angle lens drastically improved the results.
- Capturing the ceiling and floor in the camera path helps reconstruct those surfaces.
- Flat surfaces and light sources are the hardest to reconstruct, so the video needs good views of them.
- Extra settings such as `--aniso-weight`, a penalty on needle-shaped splats, help smooth out surfaces. In the tuning runs logged in [`logging_info.txt`](logging_info.txt), it cut needle-shaped splats from 30.3% to 0.3% with only a small change in scores.

Showcase video: [`results/gaussing splatting results showcase.mkv`](results/gaussing%20splatting%20results%20showcase.mkv) (download to watch)

### Andy: living room, patio, and mesh comparison

Andy ran the unified pipeline on a living room and a patio and compared each original video with its Gaussian splat. He also compared meshes built from the sparse and dense point clouds:

| Example run (IMG_9176, default settings) | Result |
|---|---|
| Frames | 200 frames kept |
| Camera positions | 200 of 200 frames placed, 94,681 points, 0.44 px mean reprojection error |
| Dense point cloud | 1,900,675 points |
| Mesh from sparse points | 5,602 vertices |
| Mesh from dense points | 1,243,402 vertices |

The dense mesh has over 200 times more vertices and far more detail, but the dense stage needs an NVIDIA GPU and took about 73 minutes. The sparse mesh takes under a minute but comes out rough.

<!-- Andy: add the living room and patio comparison GIFs here -->

### Tania: how much footage does Gaussian splatting need?

One tabletop scene was filmed from 3 angles. Each video was trained on 175, 75, and 25 frames (9 models in total), and every model was tested on the same 25 held-out frames.

| Training frames | Average PSNR change vs. 175 frames | Pixel error vs. 175 frames |
|---|---|---|
| 75 | -0.36 dB | about 9% more |
| 25 | -2.86 dB | about double |

Cutting the footage by more than half barely changed the quality, but going down to 25 frames roughly doubled the error, and this held for all three angles. What mattered most was how far the camera moved between training frames. Frames from all three videos were also combined into one model, which is the interactive 3D viewer at the top of this page.

Full write-up, charts, and a video walkthrough: [Tania's frame count experiment README](tania_frame_experiment/README.md)

## What we learned

- **The lens matters.** A wide-angle lens gave much better results.
- **More footage only helps up to a point.** 75 frames gave nearly the same quality as 175. How far the camera moves between frames matters more than the total number of frames.
- **Some surfaces are harder than others.** Matte objects with simple colors and features turned out best. Flat surfaces, shiny surfaces, and light sources were the hardest.
- **Outdoors is tougher.** Open sky has no real depth, so the model struggles to place it.
- **Film the whole space.** Including the ceiling and floor in the camera path helps reconstruct them.
- **Keep the scene still.** Gaussian splatting assumes nothing moves, so people or pets moving in the background leave blurry "ghost" spots.

For filming tips, see the capture guide in the [project guide](3D%20Reconstruction%20Project%20%26%20Capture%20Guide.md).

## Next steps

- Combine multiple scenes to make a walk-through 3D reconstruction.
- Try more complex environments with moving targets or detailed geometry.

## Repository layout

```
README.md                         this overview
3D Reconstruction Project & Capture Guide.md
                                  background on both methods and how to film
requirements.txt                  Python packages for the scripts
images/                           scene images for this page
logging_info.txt                  office scene tuning runs
scripts/                          stage-by-stage scripts (Stages 0, 1, 2A, 2B) and Alec's README
scripts_unified/                  unified pipeline notebooks and code, Andy's README, and SETUP.md
tania_frame_experiment/           Tania's frame count experiment and README
docs/roosters/                    interactive 3D viewer (published with GitHub Pages)
results/                          office scene showcase video
```

Videos, extracted frames, and model outputs (`source/`, `data/`, `data_unified/`) are too large for GitHub and are not committed.

## Tools and sources

- [COLMAP](https://github.com/colmap/colmap) and pycolmap for camera positions
- [gsplat](https://github.com/nerfstudio-project/gsplat) for Gaussian splat training in the pipeline
- [Brush](https://github.com/ArthurBrussee/brush) for Gaussian splat training on a Mac (frame count experiment)
- [Open3D](https://github.com/isl-org/Open3D) for meshes
- [SuperSplat](https://superspl.at/editor) ([source](https://github.com/playcanvas/supersplat)) for viewing and editing splats
- [Original 3D Gaussian Splatting code](https://github.com/graphdeco-inria/gaussian-splatting) from Inria

Papers:

- Kerbl, B., Kopanas, G., Leimkühler, T., & Drettakis, G. (2023). 3D Gaussian splatting for real-time radiance field rendering. *ACM Transactions on Graphics, 42*(4).
- Schönberger, J. L., & Frahm, J.-M. (2016). Structure-from-motion revisited. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.
- Kazhdan, M., & Hoppe, H. (2013). Screened Poisson surface reconstruction. *ACM Transactions on Graphics, 32*(3).
- Ye, V., Li, R., Kerr, J., et al. (2025). gsplat: An open-source library for Gaussian splatting. *Journal of Machine Learning Research, 26*.

## AI assistance

AI was used to assist in code generation, documentation, and idea generation. All code was reviewed, tested, and approved by the participants in this project.
