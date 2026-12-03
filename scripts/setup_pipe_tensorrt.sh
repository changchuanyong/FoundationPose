#!/usr/bin/env bash
# Link TensorRT Python bindings into .runtime/pipe-tensorrt so the fdpose
# interpreter can import them without installing into its own environment.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

source_site=${1:-${FDPOSE_TENSORRT_SITE:-}}
if [[ -z "$source_site" ]]; then
  echo "usage: bash scripts/setup_pipe_tensorrt.sh <site-packages containing tensorrt>" >&2
  echo "  Spark: /home/zentek/robot_stack/apps/yolo11_spark_deploy/.venv/lib/python3.12/site-packages" >&2
  echo "  Jetson: /usr/lib/python3/dist-packages" >&2
  exit 2
fi
[[ -d "$source_site" ]] || { echo "not a directory: $source_site" >&2; exit 1; }

runtime=.runtime/pipe-tensorrt
mkdir -p "$runtime"
linked=0
for name in tensorrt tensorrt_bindings tensorrt_libs; do
  if [[ -e "$source_site/$name" ]]; then
    ln -sfn "$source_site/$name" "$runtime/$name"
    linked=$((linked + 1))
  fi
done
[[ "$linked" -gt 0 ]] || { echo "no tensorrt packages under $source_site" >&2; exit 1; }

python=${FDPOSE_PYTHON:-python3}
"$python" -c 'import tensorrt; print("tensorrt", tensorrt.__version__)'
