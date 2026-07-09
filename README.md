# Learning-Assisted Visual Odometry and TSDF Reconstruction

This repository contains the machine-learning-assisted part of my indoor
visual odometry and reconstruction work. It is organised around DF-VO pose
estimation, learned or sensor depth, Monodepth2 fine-tuning with Astra depth,
and TSDF reconstruction.

The repository does not vendor the full upstream DF-VO, FoundationStereo or
Monodepth2 repositories. Instead, it stores the project-specific wrappers,
depth-estimation scripts, TSDF fusion code, metrics and lightweight result
evidence used to connect those tools into one reproducible pipeline.

## Pipeline

```text
RGB-D sequence
    |
    v
DF-VO with tuned optical-flow configuration
    |
    v
Pose dump: image names, intrinsics and camera-to-world poses
    |
    +------------------------------+
    |                              |
    v                              v
Astra metric depth          Astra-trained Monodepth2 depth
    |                              |
    v                              v
TSDF fusion                  TSDF fusion
    |
    v
Pose, depth and reconstruction metrics
```

## External Repositories

Clone and install these separately when running the full pipeline:

- DF-VO: `https://github.com/Huangying-Zhan/DF-VO`
- Monodepth2: `https://github.com/nianticlabs/monodepth2`
- FoundationStereo: `https://github.com/NVlabs/FoundationStereo`
- COLMAP: `https://colmap.github.io/`

This repository provides adapters, wrappers and evaluation scripts around
those tools. It does not redistribute their full source code, pretrained
weights or datasets.

## Repository Layout

```text
src/
  dfvo_wrappers/          Astra and stereo data adapters for DF-VO-style runs
  depth/
    planesweep/           Plane-sweep depth implementation
    colmap/               COLMAP PatchMatch export and scale-alignment wrapper
    monodepth/            Monodepth2 Astra fine-tuning and inference scripts
    foundationstereo/     FoundationStereo wrapper for rectified stereo pairs
  fusion/                 Pose-depth TSDF fusion script
  tdreconstruct/          Local Open3D TSDF wrapper
  metrics/                Pose, depth, TSDF and fine-tuning metric scripts

configs/                  Template configs with placeholder paths
scripts/                  Example command wrappers
figures/                  Lightweight result evidence for README
outputs_sample/           Small metric CSV/JSON summaries
docs/                     Method and dependency notes
```

## Visual Evidence

The examples below use Sequence 06. They show the estimated pose line and the
corresponding TSDF reconstruction for the two routes emphasised in the report.

| Route | Estimated pose line | TSDF reconstruction |
| --- | --- | --- |
| Tuned DF-VO with Astra depth | ![Sequence 06 tuned DF-VO Astra pose](figures/pose/seq06dfvoastrapose.png) | ![Sequence 06 Astra-depth TSDF](figures/tsdf/seq06dfvoastratsdf.png) |
| Tuned DF-VO with Astra-trained Monodepth2 depth | ![Sequence 06 tuned DF-VO Monodepth2 pose](figures/pose/seq06dfvomonodepth2pose.png) | ![Sequence 06 Astra-trained Monodepth2 TSDF](figures/tsdf/seq06dfvomonodepth2trainedtsdf.png) |

## Monodepth2 Astra Fine-Tuning Evidence

The Monodepth2 route was fine-tuned using Astra depth as the practical metric
sensor reference. The plots below show the training and validation trend; model
weights are not included in this repository.

| Training loss | Validation metrics |
| --- | --- |
| ![Monodepth2 Astra fine-tuning loss](figures/training/monodepthtrainingloss.png) | ![Monodepth2 Astra validation metrics](figures/training/monodepthvalidationmetrics.png) |

The included metric summaries show the final validation behaviour without
uploading the checkpoint files:

- `outputs_sample/monodepth_history.csv`
- `outputs_sample/monodepth_bestmetrics.json`
- `outputs_sample/seq06_pose_summarytable.csv`
- `outputs_sample/seq06_depth_globalmetrics.csv`
- `outputs_sample/seq06_depth_localmetrics.csv`

## Running With Your Own Data

Place your RGB-D sequence outside Git, or under an ignored `data/` folder:

```text
data/sequence01/
  rgb/
    color_0000.png
    color_0001.png
  depth/
    depth_0000.png
    depth_0001.png
```

Then copy and edit the templates under `configs/`. The important paths are:

- RGB image folder;
- depth folder;
- DF-VO output folder;
- `posesdump.npz` or `poses_dump.npz`;
- TSDF mesh output path;
- Monodepth2 training and inference output paths.

## What Is Not Included

This repository intentionally excludes:

- raw RGB-D or stereo recordings;
- full external repositories;
- pretrained or fine-tuned model weights;
- large `.npz`, `.npy`, `.ply`, video and checkpoint outputs;
- private thesis build files.

The goal is to show the implemented wrappers, training scripts, evaluation
scripts and enough lightweight visual evidence for review.

