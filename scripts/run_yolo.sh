#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
tool_dir="$root/src/yolo_standalone"
python=${FDPOSE_YOLO_PYTHON:-${FDPOSE_PYTHON:-python3}}
export PYTHONPATH="$root/src/fdpose_perception${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z ${ORBBEC_SERIAL:-} && -r "$root/var/camera.serial" ]]; then
  export ORBBEC_SERIAL="$(<"$root/var/camera.serial")"
fi

for option in "$@"; do
    case "$option" in
        -h|--help|--list-cameras) exec "$python" -u -B "$tool_dir/detect.py" "$@" ;;
    esac
done
exec "$python" -B -m fdpose_perception.run_log --label yolo -- "$python" -u -B "$tool_dir/detect.py" "$@"
