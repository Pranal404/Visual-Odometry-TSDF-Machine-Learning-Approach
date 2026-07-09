#!/usr/bin/env bash
set -euo pipefail

python src/metrics/depthtsdfmetrics.py --config configs/metrics/depthtsdf.template.yml

