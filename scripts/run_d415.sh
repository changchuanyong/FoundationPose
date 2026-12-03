#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

FDPOSE_PYTHON="${FDPOSE_PYTHON:-$HOME/robot_stack/envs/fdpose-spark/bin/python}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
exec "$FDPOSE_PYTHON" -u -B src/fdpose_perception/fdpose_perception/live_pose.py \
  --part "${FDPOSE_PART:-dn110_u031}" \
  --serial 349222063070 \
  --output "artifacts/d415-live-$(date +%Y%m%d-%H%M%S)" \
  --show --frames 0 "$@"
