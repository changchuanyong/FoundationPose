#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export FDPOSE_ROOT="$PWD"

usage() {
  cat <<'HELP'
Usage: bash scripts/run_330s.sh [--camera-test | --headless] [live_pose.py options]
  --camera-test  Check device identity and receive 10 aligned RGB-D pairs; no model needed.
  --headless     Run pose estimation without a desktop window (also default without DISPLAY).
Overrides: ROS_DISTRO, FDPOSE_PYTHON, FDPOSE_PART, ORBBEC_SERIAL, ORBBEC_WIDTH, ORBBEC_HEIGHT.
HELP
}

camera_test=false
headless=false
case ${1:-} in
  --help|-h) usage; exit 0 ;;
  --camera-test) camera_test=true; shift ;;
  --headless) headless=true; shift ;;
esac
if $camera_test && (( $# )); then usage >&2; exit 2; fi

spark_python="$HOME/robot_stack/envs/fdpose-spark/bin/python"
ros_distro=${ROS_DISTRO:-}
if [[ -z "$ros_distro" ]]; then
  if [[ -r /opt/ros/jazzy/setup.bash ]]; then ros_distro=jazzy; else ros_distro=humble; fi
fi
case "$ros_distro" in
  jazzy)
    serial=${ORBBEC_SERIAL:-CP2C5630002S}
    python=${FDPOSE_PYTHON:-$spark_python}
    width=${ORBBEC_WIDTH:-640}
    height=${ORBBEC_HEIGHT:-480}
    export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
    export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.1}"
    ;;
  humble)
    serial=${ORBBEC_SERIAL:-CPCD7530009J}
    python=${FDPOSE_PYTHON:-$HOME/miniforge3/envs/fdpose/bin/python}
    width=${ORBBEC_WIDTH:-1280}
    height=${ORBBEC_HEIGHT:-720}
    export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
    ;;
  *) echo "Unsupported ROS distribution: $ros_distro (expected jazzy or humble)" >&2; exit 2 ;;
esac

ros_setup="/opt/ros/$ros_distro/setup.bash"
[[ -r "$ros_setup" ]] || { echo "ROS setup not found: $ros_setup" >&2; exit 1; }
source "$ros_setup"
if [[ "$ros_distro" == jazzy && -r .runtime/orbbec-jazzy-setup.bash ]]; then
  source .runtime/orbbec-jazzy-setup.bash
fi
[[ ! -r install/local_setup.bash ]] || source install/local_setup.bash
set -u
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-117}"
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export MAX_JOBS="${MAX_JOBS:-4}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
if [[ -n ${CUDA_HOME:-} ]]; then export PATH="$CUDA_HOME/bin:$PATH"; fi

[[ -x "$python" ]] || { echo "FoundationPose Python not found: $python (set FDPOSE_PYTHON)." >&2; exit 1; }
ros2 pkg prefix orbbec_camera >/dev/null || {
  echo "Orbbec driver missing for ROS $ros_distro. Install ros-$ros_distro-orbbec-camera or source a matching workspace." >&2
  exit 1
}
"$python" -c 'import rclpy; from orbbec_camera_msgs.srv import GetDeviceInfo'

mkdir -p artifacts
run_dir=$(mktemp -d "artifacts/gemini-$(date +%Y%m%d-%H%M%S).XXXXXX")
live=${FDPOSE_ENTRY:-src/fdpose_perception/fdpose_perception/live_pose.py}
part=${FDPOSE_PART:-dn110_u031}
pose_args=(--camera orbbec-ros --camera-namespace /gemini --serial "$serial"
  --part "$part" --orientation-mode axis-stable --mask-backend sam2
  --frames 0 --output "$run_dir/poses")
if ! $headless && [[ -n ${DISPLAY:-} ]]; then pose_args+=(--show); fi
pose_args+=("$@")
if ! $camera_test; then
  # Use the same parser as live_pose so CLI overrides are checked, without starting CUDA or ROS.
  "$python" -B -c 'import runpy, sys; runpy.run_path(sys.argv[1])["parse_args"](sys.argv[2:])' "$live" "${pose_args[@]}"
fi

# A USB replug changes the device number and removes a temporary ACL. Resolve by serial.
if [[ "$ros_distro" == jazzy ]]; then
  for usb in /sys/bus/usb/devices/*; do
    [[ -r "$usb/idVendor" && -r "$usb/serial" && -r "$usb/busnum" && -r "$usb/devnum" ]] || continue
    [[ $(<"$usb/idVendor") == 2bc5 && $(<"$usb/serial") == "$serial" ]] || continue
    printf -v usb_node '/dev/bus/usb/%03d/%03d' "$(<"$usb/busnum")" "$(<"$usb/devnum")"
    if [[ ! -r "$usb_node" || ! -w "$usb_node" ]]; then
      printf 'Gemini %s USB permission denied. On the Spark, run:\n  sudo setfacl -m u:%s:rw %q\n' \
        "$serial" "$(id -un)" "$usb_node" >&2
      exit 1
    fi
    break
  done
fi

printf 'ROS %s | Gemini %s | %sx%s @ 30 FPS | logs: %s\n' "$ros_distro" "$serial" "$width" "$height" "$run_dir"

setsid ros2 launch orbbec_camera gemini_330_series.launch.py \
  camera_name:=gemini serial_number:="$serial" \
  color_width:="$width" color_height:="$height" color_fps:=30 \
  depth_width:="$width" depth_height:="$height" depth_fps:=30 \
  depth_registration:=true align_mode:=SW enable_frame_sync:=true \
  frame_aggregate_mode:=full_frame enable_depth_scale:=true \
  enable_point_cloud:=false publish_tf:=false trigger_out_enabled:=false \
  >"$run_dir/camera.log" 2>&1 &
camera_pid=$!

stop_camera() {
  kill -INT -- "-$camera_pid" 2>/dev/null || true
  for ((i=0; i<50; i++)); do
    kill -0 -- "-$camera_pid" 2>/dev/null || break
    sleep 0.1
  done
  kill -TERM -- "-$camera_pid" 2>/dev/null || true
  wait "$camera_pid" 2>/dev/null || true
}
trap stop_camera EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ready=false
deadline=$((SECONDS + 45))
while (( SECONDS < deadline )); do
  if ! kill -0 "$camera_pid" 2>/dev/null; then
    echo "Orbbec camera launch exited; see $run_dir/camera.log" >&2
    exit 1
  fi
  if timeout 6s ros2 service list --no-daemon --spin-time 2 2>/dev/null \
    | grep -Fx /gemini/get_device_info >/dev/null; then
    ready=true
    break
  fi
  sleep 1
done
if [[ "$ready" != true ]]; then
  echo "Timed out waiting for /gemini/get_device_info; see $run_dir/camera.log" >&2
  exit 1
fi

if $camera_test; then
  PYTHONPATH="$PWD/src/fdpose_perception${PYTHONPATH:+:$PYTHONPATH}" \
    "$python" -u -B scripts/smoke_gemini_ros.py "$serial" | tee "$run_dir/rgbd.json"
else
  "$python" -u -B "$live" "${pose_args[@]}" 2>&1 | tee "$run_dir/pose.log"
fi
