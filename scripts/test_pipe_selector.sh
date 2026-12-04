#!/usr/bin/env bash
# Selector regression tests; no camera, GPU, or engine required.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python=${FDPOSE_PYTHON:-python3}
PYTHONPATH=src/fdpose_perception "$python" -m unittest discover -s tests -p 'test_pipe_selector.py' -v
