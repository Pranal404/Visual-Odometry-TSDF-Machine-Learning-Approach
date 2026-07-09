# Method Notes

## DF-VO Pose

The pose stage uses DF-VO as the main learning-assisted visual odometry system.
The project-specific adapters allow recorded Astra RGB-D data or rectified
stereo-derived depth to be used in a consistent offline workflow. The exported
pose dump stores image names, intrinsics and camera-to-world poses so that the
same pose sequence can be reused by TSDF fusion and metrics.

## Depth Variants

The repository keeps scripts for four depth routes:

- direct Astra depth;
- Plane Sweep;
- COLMAP PatchMatch;
- Astra-trained Monodepth2.

The README evidence focuses on Astra depth and Astra-trained Monodepth2 depth
because they represent the sensor-depth and learned-depth routes used in the
final comparison.

## Monodepth2 Fine-Tuning

Monodepth2 is fine-tuned using Astra depth as a practical metric reference.
The training script records validation MAE, RMSE, absolute-relative difference
and delta-one accuracy so that the model improvement can be inspected without
uploading the model checkpoints.

## TSDF Fusion

The fusion script combines RGB images, depth maps, intrinsics and estimated
camera poses in an Open3D TSDF volume. Meshes are generated locally but ignored
by Git because they are large generated artefacts.

