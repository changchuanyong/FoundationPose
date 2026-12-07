#!/usr/bin/env bash
set -euo pipefail

tool_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$tool_dir/../.." && pwd)
python=${FDPOSE_YOLO_PYTHON:-${FDPOSE_PYTHON:-python3}}
export PYTHONPATH="$root/src/fdpose_perception${PYTHONPATH:+:$PYTHONPATH}"

for option in "$@"; do
    case "$option" in
        -h|--help|--list-cameras) exec "$python" -u -B "$tool_dir/detect.py" "$@" ;;
    esac
done
exec "$python" -B -m fdpose_perception.run_log --label yolo -- "$python" -u -B "$tool_dir/detect.py" "$@"
