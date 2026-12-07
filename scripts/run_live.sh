#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python=${FDPOSE_PYTHON:-python3}
export PYTHONNOUSERSITE=1
export PYTHONPATH="$root/src/fdpose_perception${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z ${ORBBEC_SERIAL:-} && -r "$root/var/camera.serial" ]]; then
  export ORBBEC_SERIAL="$(<"$root/var/camera.serial")"
fi

for option in "$@"; do
  case "$option" in
    --help|-h|--check)
      exec "$python" -B -m fdpose_perception.launch_live "$@"
      ;;
  esac
done
exec "$python" -B -m fdpose_perception.run_log --label pose -- \
  "$python" -u -B -m fdpose_perception.launch_live "$@"
