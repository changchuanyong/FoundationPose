#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
if [[ ! -x .venv/bin/python ]]; then
    echo '请先运行 bash setup.sh' >&2
    exit 1
fi
exec .venv/bin/python detect_depth.py "$@"
