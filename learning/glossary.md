# Glossary

Terms used across the walkthroughs, in alphabetical order. The last column says where each is
explained in full.

| Term | Meaning | Explained in |
|---|---|---|
| **Adam** | A gradient-descent optimizer that adapts the step size for each unknown using running averages of the gradient and its square. | [knowledge.md §8.6](knowledge.md#86-adam) |
| **Alpha / opacity** | How much a Gaussian blocks what's behind it (0 = invisible, 1 = solid). | [gaussians.md §3](gaussians.md#3-how-rendering-rasterization-works) |
| **Backpropagation** | Computing the gradient of the loss for every unknown by applying the chain rule backwards through the computation. | [knowledge.md §8.5](knowledge.md#85-gradient-descent-and-backpropagation) |
| **Bundle adjustment (BA)** | Jointly refining all camera poses, 3D points and lens parameters to minimize reprojection error. | [02 §4](full_pipeline/02_structure_from_motion.md#4-incremental-mapping-and-bundle-adjustment) |
| **Camera center** | The camera's position in the world, $\mathbf C = -R^\top \mathbf t$. | [knowledge.md §4](knowledge.md#4-camera-pose-where-the-camera-is-and-which-way-it-points) |
| **Checkpoint (`ckpt.pt`)** | Everything needed to resume splat training: Gaussians, optimizer state, schedule, random state, log. | [05 §6](full_pipeline/05_gaussian_splatting.md#6-checkpoints-and-resuming) |
| **COLMAP / pycolmap** | The SfM and multi-view stereo software used here, and its Python bindings. | [02](full_pipeline/02_structure_from_motion.md) |
| **Covariance (Σ)** | The matrix that sets a Gaussian's shape and orientation. | [gaussians.md §1](gaussians.md#1-what-one-gaussian-is) |
| **Densify / prune** | Adding Gaussians where detail is missing (duplicate or split), and removing faint or oversized ones. | [05 §5](full_pipeline/05_gaussian_splatting.md#5-densify-and-prune) |
| **Dense reconstruction** | Estimating a depth for (nearly) every pixel and fusing them into a dense point cloud. | [03](full_pipeline/03_dense_reconstruction.md) |
| **Descriptor** | A vector (128 numbers for SIFT) describing the patch around a keypoint, used for matching. | [02 §2](full_pipeline/02_structure_from_motion.md#2-features-sift) |
| **Epipolar constraint / fundamental matrix** | The rule that a point in one image must lie on a specific line in another image; $F$ encodes it. | [02 §3](full_pipeline/02_structure_from_motion.md#3-matching-and-geometric-verification) |
| **Extrinsics / pose / w2c** | Where the camera is and which way it points, as a world-to-camera transform. | [knowledge.md §4](knowledge.md#4-camera-pose-where-the-camera-is-and-which-way-it-points) |
| **Fingerprint** | Short hash of a stage's `settings.json`, used to detect out-of-date outputs. | [06 §3](full_pipeline/06_run_control.md#3-running-a-stage-and-the-settingsjson-record) |
| **Fusion** | Merging depth maps from many views into one point cloud. | [03 §3](full_pipeline/03_dense_reconstruction.md#3-fusion) |
| **Gaussian (3DGS)** | A soft 3D ellipsoid with position, scale, rotation, opacity and view-dependent color. | [gaussians.md §1](gaussians.md#1-what-one-gaussian-is) |
| **Geometric verification** | Keeping only feature matches consistent with one camera motion, using RANSAC. | [02 §3](full_pipeline/02_structure_from_motion.md#3-matching-and-geometric-verification) |
| **Gradient descent** | Repeatedly stepping every unknown a little against the gradient of the loss. | [knowledge.md §8.5](knowledge.md#85-gradient-descent-and-backpropagation) |
| **Handoff** | Running a heavy stage on another machine (Colab) and copying the result back. | [06 §5](full_pipeline/06_run_control.md#5-handing-heavy-stages-to-colab) |
| **Held-out view** | A frame excluded from training and used only for scoring. | [evaluation.md §1](evaluation.md#1-training-views-and-held-out-views) |
| **Intrinsics (K)** | Focal length and principal point, in pixels. | [knowledge.md §2](knowledge.md#2-the-pinhole-camera-and-the-matrix-k) |
| **Keypoint** | A distinctive image spot (corner, blob) found by a feature detector such as SIFT. | [02 §2](full_pipeline/02_structure_from_motion.md#2-features-sift) |
| **LANCZOS** | A high-quality image-resizing filter. | [gif.md §3.6](gif.md#36-the-main-loop-picking-frames-resizing-pairing) |
| **Laplacian** | A filter that compares each pixel with its neighbors; large at edges. Its variance is the sharpness score. | [01 §3](full_pipeline/01_sharp_frames.md#3-how-sharpness-is-measured) |
| **Learning rate** | The step size in gradient descent. | [knowledge.md §8.5](knowledge.md#85-gradient-descent-and-backpropagation) |
| **Least squares** | Minimizing a sum of squared errors. | [knowledge.md §8.2](knowledge.md#82-least-squares) |
| **Loss / objective** | A single number measuring how wrong the current guess is. | [knowledge.md §8.1](knowledge.md#81-objective-and-loss) |
| **Mesh** | Vertices joined into triangles to form a surface. | [knowledge.md §7](knowledge.md#7-point-clouds-normals-and-meshes) |
| **NCC** | Normalized cross-correlation: brightness-invariant patch similarity. | [03 §2](full_pipeline/03_dense_reconstruction.md#2-patch-match-stereo) |
| **Normal** | A unit vector perpendicular to the surface at a point. | [knowledge.md §7](knowledge.md#7-point-clouds-normals-and-meshes) |
| **Octree depth** | How many times space is halved in Poisson reconstruction; sets the finest mesh detail. | [04 §6](full_pipeline/04_poisson_mesh.md#6-screened-poisson-surface-reconstruction) |
| **Opacity reset** | Periodically lowering all opacities so useless Gaussians can be pruned. | [05 §5](full_pipeline/05_gaussian_splatting.md#5-densify-and-prune) |
| **OPENCV / PINHOLE** | Camera models with and without lens distortion. | [knowledge.md §3](knowledge.md#3-lens-distortion-and-undistortion) |
| **Palette** | The (at most) 256 colors a GIF frame can use. | [gif.md §5.1](gif.md#51-256-colors-per-frame) |
| **Patch-match stereo** | Per-pixel depth and normal estimation by random guesses, propagation and refinement. | [03 §2](full_pipeline/03_dense_reconstruction.md#2-patch-match-stereo) |
| **PnP** | Solving a camera's pose from known 3D points and their 2D positions in the image. | [02 §4](full_pipeline/02_structure_from_motion.md#4-incremental-mapping-and-bundle-adjustment) |
| **Point cloud** | A list of 3D positions, usually with colors; sparse (SfM) or dense. | [knowledge.md §7](knowledge.md#7-point-clouds-normals-and-meshes) |
| **Principal point** | The pixel where the lens's center axis meets the image, $(c_x, c_y)$. | [knowledge.md §2](knowledge.md#2-the-pinhole-camera-and-the-matrix-k) |
| **PSNR / SSIM / LPIPS** | Pixel-error, structural, and learned perceptual image-similarity scores. | [evaluation.md §2–4](evaluation.md#2-psnr) |
| **RANSAC** | Fitting a model to small random samples and keeping the one most measurements agree with. | [knowledge.md §8.4](knowledge.md#84-ransac) |
| **Rasterization** | Turning 3D primitives into pixels by projecting and blending them. | [gaussians.md §3](gaussians.md#3-how-rendering-rasterization-works) |
| **Reference runs** | The four videos (IMG_9175, IMG_9176, IMG_9205, IMG_9207) used as worked examples. | [00 §3](full_pipeline/00_overview.md#3-the-reference-dataset) |
| **Reprojection error** | Pixel distance between a projected 3D point and where its feature was detected. | [knowledge.md §5](knowledge.md#5-triangulation-and-reprojection-error) |
| **Robust loss (ρ)** | A loss that grows slowly for large errors, so outliers don't dominate. | [knowledge.md §8.3](knowledge.md#83-outliers-and-robust-losses) |
| **Scene scale** | The camera spread around its average position, used to size splat learning rates and thresholds. | [05 §2](full_pipeline/05_gaussian_splatting.md#2-load-the-scene-and-hold-out-test-views) |
| **Screened Poisson** | Surface reconstruction that solves for an inside/outside function from oriented points. | [04 §6](full_pipeline/04_poisson_mesh.md#6-screened-poisson-surface-reconstruction) |
| **SfM** (structure from motion) | Recovering camera poses and sparse 3D points from overlapping photos. | [02](full_pipeline/02_structure_from_motion.md) |
| **Sigmoid / logit** | $\sigma(x) = 1/(1+e^{-x})$ squashes any number into 0–1; the logit is its inverse. | [knowledge.md §8.8](knowledge.md#88-storing-values-that-must-stay-in-a-range) |
| **SIFT** | A detector and descriptor for distinctive image spots that tolerates scale, rotation and lighting changes. | [02 §2](full_pipeline/02_structure_from_motion.md#2-features-sift) |
| **Spherical harmonics (SH)** | Smooth functions over direction, used for color that changes with viewing angle. | [gaussians.md §2](gaussians.md#2-color-that-changes-with-viewing-angle) |
| **Statistical outlier removal** | Dropping points whose neighbors are unusually far away. | [04 §4](full_pipeline/04_poisson_mesh.md#4-remove-outliers) |
| **Track** | The list of images that saw one 3D point. | [knowledge.md §5](knowledge.md#5-triangulation-and-reprojection-error) |
| **Transmittance (T)** | How much light still gets through all the Gaussians in front. | [gaussians.md §3](gaussians.md#3-how-rendering-rasterization-works) |
| **Triangulation** | Computing a 3D point from its 2D positions in two or more posed images. | [knowledge.md §5](knowledge.md#5-triangulation-and-reprojection-error) |
| **Undistortion** | Resampling images so they behave like PINHOLE images. | [knowledge.md §3](knowledge.md#3-lens-distortion-and-undistortion) |
| **Voxel downsampling** | Replacing all points in each small cube of space by their average. | [04 §4](full_pipeline/04_poisson_mesh.md#4-remove-outliers) |
| **Watertight** | A closed mesh with no holes or open edges. | [knowledge.md §7](knowledge.md#7-point-clouds-normals-and-meshes) |
