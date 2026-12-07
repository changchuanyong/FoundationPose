"""Launch the FoundationPose live pose app against the Orbbec Gemini, desktop or headless."""

import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration


def _pose_process(context):
    def option(name):
        return LaunchConfiguration(name).perform(context)

    root = Path(option("project_root")).resolve()
    package = root / "src/fdpose_perception"
    entry = package / "fdpose_perception/live_pose.py"
    logger = package / "fdpose_perception/run_log.py"
    if not entry.is_file():
        raise RuntimeError(f"Set project_root to the fdpose checkout (live_pose.py missing under {root}).")
    python = option("python")
    flags = ["--camera-namespace", option("camera_namespace"), "--serial", option("serial"),
             "--part", option("part"), "--orientation-mode", option("orientation_mode"),
             "--ros-pose-topic", option("pose_topic"), "--frames", option("frames")]
    if output := option("output"):
        flags.extend(("--output", output))
    return [ExecuteProcess(
        cmd=[python, "-B", str(logger), "--label", "pose", "--",
             python, "-u", "-B", str(entry), *flags],
        cwd=str(root),
        additional_env={"FDPOSE_ROOT": str(root), "PYTHONNOUSERSITE": "1"},
        output="screen",
    )]


def generate_launch_description():
    project_root = os.environ.get("FDPOSE_ROOT")
    project_arg = (DeclareLaunchArgument("project_root", default_value=project_root)
                   if project_root else DeclareLaunchArgument("project_root"))
    return LaunchDescription([
        project_arg,
        DeclareLaunchArgument("python", default_value=os.environ.get("FDPOSE_PYTHON", "python3")),
        DeclareLaunchArgument("camera_namespace", default_value="/gemini"),
        DeclareLaunchArgument("serial"),
        DeclareLaunchArgument("part", default_value="dn110_u031"),
        DeclareLaunchArgument("orientation_mode", default_value="raw",
                              description="axis-stable for pipe axes; roll is unobserved"),
        DeclareLaunchArgument("output", default_value=""),
        DeclareLaunchArgument("pose_topic", default_value="/fdpose_dn110/pose"),
        DeclareLaunchArgument("frames", default_value="60"),
        OpaqueFunction(function=_pose_process),
    ])
