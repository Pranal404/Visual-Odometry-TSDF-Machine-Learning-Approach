#!/usr/bin/env bash
set -euo pipefail

python src/metrics/posemetricsadv.py configs/metrics/posemetrics.template.yml

