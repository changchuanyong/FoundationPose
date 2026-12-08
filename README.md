# fdpose

使用 Orbbec Gemini RGB-D 相机估计和跟踪管件位姿。桌面模式支持 8 类管件切换。

## 准备环境

实时位姿和独立 YOLO 共用一个 Conda 环境。Spark 已配置为 `~/robot_stack/envs/fdpose-unified`（Python 3.12）。两个脚本使用 `var/env.sh` 中的 `FDPOSE_PYTHON`，也可以使用已激活的 Conda 环境。Spark 已配置默认路径，可直接运行。实时位姿还会依次加载 `FDPOSE_ROS_SETUP` 和 `FDPOSE_ORBBEC_SETUP`。

```bash
bash scripts/run_live.sh --check
```

新机器上选择与 ROS 2 的 `rclpy` 匹配的 Python 版本，并在同一个 Conda 环境安装 CUDA 版 PyTorch、TorchVision、TensorRT、CUDA 运行时和 Orbbec Python SDK。用 `python -m pip install -r requirements.txt` 安装项目依赖，按 `config/upstream.json` 准备上游源码并构建 FoundationPose 的 `mycpp` 扩展。[Orbbec 驱动](https://github.com/orbbec/OrbbecSDK_ROS2) · [FoundationPose](https://github.com/NVlabs/FoundationPose)

Git 检出后运行 `git lfs pull` 获取网格和 SAM2 权重。需要重建 TensorRT 引擎时，将 ONNX 放在 `assets/weights/pipe_yolo/models/`，在目标 GPU 上运行 `bash scripts/run_yolo.sh --build-engine`。

## 实时位姿

```bash
bash scripts/run_live.sh
```

- 默认序列号保存在本机的 `var/camera.serial`，文件中只写一行序列号。用 `--serial` 或 `ORBBEC_SERIAL` 覆盖默认值，用 `ros2 run orbbec_camera list_devices_node` 查询设备。
- `--camera-test` 只读取十对对齐 RGB-D。 `--headless` 关闭窗口，`--part` 选择零件，`--frames` 限制跟踪帧数。
- `--detector roi-sam2` 使用 ROI 框选，可省略 TensorRT。无头运行时用 `--target-roi X0 Y0 X1 Y1` 指定归一化区域。
- `--ros-pose-topic` 将位姿发布到指定 ROS 话题。已有相机驱动时，可通过 `fdpose_bringup` 的 `fdpose_live.launch.py` 接入，传入 `project_root` 和 `serial`，入口会读取同一份 Conda 配置。

## 独立 YOLO 查看器

```bash
bash scripts/run_yolo.sh
```

在桌面终端启动会弹出实时窗口，按 Q 或 Esc 退出。`--profile 848x480@60` 选用 60 FPS 模式，`--image` 读取离线图片。可用 `--model` 指定引擎或 ONNX，使用 ONNX 时需要 ONNX Runtime。`--headless` 只在终端输出。

## 日志与导出

`var/log/` 保留最近 1,000 次运行日志。需要保存结果时加 `--output var/export/名称`，可导出位姿 JSONL 或检测 JSONL、CSV。Git 忽略整个 `var/`。

本项目尚未声明许可证。FoundationPose 补丁附有上游许可。

## FoundationPose TensorRT refiner

实时位姿默认使用 TensorRT FP16 refine 引擎；注册、跟踪的几何渲染与坐标更新仍由 FoundationPose/PyTorch 执行，score 网络也仍使用 PyTorch。这不是整套 FoundationPose 的 TensorRT 化。首次部署必须在目标 Jetson/Spark 上、使用该机的 FoundationPose 权重和 TensorRT 环境构建引擎：

```bash
python scripts/export_foundationpose_refine.py \
  --foundationpose third_party/FoundationPose \
  --output var/engines/foundationpose_refine_fp16.engine
```

需要在 upstream checkout 中应用 `config/upstream.json` 列出的补丁。运行时可用 `--refine-backend pytorch` 回退；也可用 `--refine-engine PATH` 指定目标 GPU 上构建的引擎。TensorRT engine 不跨 GPU / TensorRT 版本保证兼容。首次接入需用相同 RGB-D 样本核对 TensorRT 与 PyTorch 的 `trans`/`rot` 输出、位姿误差和恢复次数；当前仓库不包含 FoundationPose refine checkpoint 或已构建的 engine。
