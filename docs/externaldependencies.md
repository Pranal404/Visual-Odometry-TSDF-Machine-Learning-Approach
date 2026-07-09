# External Dependencies

The full experiment depends on external projects that should be installed from
their original sources.

## DF-VO

DF-VO provides the learning-assisted visual odometry pipeline. This repository
stores project-specific dataset adapters and evaluation scripts, not the full
DF-VO source tree.

Recommended layout:

```text
external/
  DF-VO/
```

## Monodepth2

Monodepth2 is used as the learned depth model. The project scripts fine-tune
Monodepth2 against Astra depth and then export metric depth maps for TSDF
fusion.

## FoundationStereo

FoundationStereo is kept as a separate upstream dependency. The wrapper in
this repository shows how rectified stereo pairs are passed through the model
and converted into metric depth.

## COLMAP

COLMAP is used for the PatchMatch depth route. It must be installed separately
and available from the command line.

