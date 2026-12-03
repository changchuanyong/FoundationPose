# fdpose_bringup

在仓库根目录构建感知与启动包。`fdpose_live.launch.py` 是唯一 launch，运行 `fdpose_perception/live_pose.py`：`camera` 选 `orbbec-ros`（默认）或 `d415`，不传 `--show`，所以经 launch 启动默认就是无头位姿节点。网格、几何、权重与 `third_party/` 从 `project_root` 读取，零件由 `part` 参数从 `config/parts/` 选择。

```bash
# Spark：已 source ROS 2 Jazzy 与 Orbbec 驱动环境
colcon build --symlink-install --base-paths src --packages-up-to fdpose_bringup
source install/local_setup.bash
ros2 launch fdpose_bringup fdpose_live.launch.py --show-args
```

Gemini 模式需先启动 Orbbec 驱动（完整启动参数见 [run_330s.sh](../../scripts/run_330s.sh)），在同一 ROS 域中运行。每次指定新的输出目录，`frames:=0` 为持续运行。

```bash
export ROS_DOMAIN_ID=117
ros2 launch fdpose_bringup fdpose_live.launch.py \
  serial:=CP2C5630002S part:=dn110_u031 orientation_mode:=axis-stable frames:=0 \
  output:="artifacts/gemini-ros-$(date +%Y%m%d-%H%M%S)"
ros2 topic echo /fdpose_dn110/pose --once
```

D415 由 CLI 直连取流，无需相机驱动工作区：

```bash
ros2 launch fdpose_bringup fdpose_live.launch.py \
  camera:=d415 serial:=349222063070 frames:=0 \
  output:="artifacts/d415-ros-$(date +%Y%m%d-%H%M%S)"
```

`part` 可选 `dn110_u031`（默认）、`dn110_u030`（网格/几何待补齐）、`charger_socket`。`orientation_mode:=axis-stable` 输出稳定的管轴参考系，但绕轴滚转不可观测。

默认话题 `/fdpose_dn110/pose` 发布 `geometry_msgs/msg/PoseStamped`，与同帧 JSON 的 `T_camera_target_m` 对应。平移单位为米，四元数按 x、y、z、w 排列。Gemini 使用彩色图像头的光学坐标系和采集时间。D415 使用 `camera_color_optical_frame` 和主机读帧时刻，设备毫秒保存在 JSON。丢失期间停止发布，订阅端应检查时间戳判断数据是否过期。

桌面预览走 [run_330s.sh](../../scripts/run_330s.sh) 与 [run_d415.sh](../../scripts/run_d415.sh)，它们给同一个 CLI 加 `--show`。离线回放工具是 `fdpose_perception/replay_drift.py`，与实时共用同一套注册/跟踪/验证原子。
