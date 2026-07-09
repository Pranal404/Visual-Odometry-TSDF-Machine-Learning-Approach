#!/usr/bin/env bash
set -euo pipefail

python src/depth/monodepth/runmonodepth.py --config configs/depth/monodepthrun.template.yml

