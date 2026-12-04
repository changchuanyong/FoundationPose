#!/usr/bin/env bash
# Desktop 8-class selector; switches pipe targets without reloading the engine.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  cat <<'HELP'
Usage: bash scripts/run_pipe_selector.sh [live_pose.py options]
Desktop 8-class selector. Part profiles and geometry come from config/parts/.
Set the initial class with --class-id (0-7). Requires DISPLAY and the Gemini camera.
HELP
  exit 0
fi
if [[ -z ${DISPLAY:-} ]]; then
  echo 'Run from the Spark desktop (DISPLAY is not set).' >&2
  exit 2
fi
exec bash scripts/run_330s.sh --select-pipe --orientation-mode raw "$@"
