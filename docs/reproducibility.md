# Reproducibility Notes

Recommended workflow:

1. Clone and install the upstream repositories under `external/`.
2. Keep raw RGB-D or stereo data outside Git.
3. Run DF-VO and export a pose dump.
4. Generate or select a depth source.
5. Fuse RGB-D frames into TSDF using `src/fusion/posedepthfuse.py`.
6. Run metrics from `src/metrics/`.
7. Save only lightweight figures and CSV summaries in Git.

Large generated files such as model checkpoints, pose dumps, depth arrays,
meshes and videos are ignored by `.gitignore`.

