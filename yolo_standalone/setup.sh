#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
"${PYTHON_BIN:-python3}" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,12), "Please use Python 3.10-3.12"'
"${PYTHON_BIN:-python3}" -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-camera.txt
.venv/bin/python -m pip check
echo '安装完成：bash run.sh --list-cameras'
