# DF-VO Configuration Notes

DF-VO is installed from its upstream repository and configured there. This
repository stores the project adapters and downstream scripts that consume the
DF-VO outputs.

Expected DF-VO output for this repository:

```text
outputs/sequence01/dfvo/
  posesdump.npz
  map.png
```

The pose dump must contain:

- image names;
- camera-to-world pose matrices;
- camera intrinsics;
- image width and height.

The downstream TSDF fusion and metrics scripts use this pose dump together
with RGB images and depth maps.

