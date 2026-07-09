#!/usr/bin/env bash
set -euo pipefail

python src/depth/monodepth/Monodepthtrain.py --config configs/depth/monodepthtrain.template.yml

