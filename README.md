# fdpose

使用 Orbbec Gemini RGB-D 相机估计和跟踪管件位姿。桌面模式支持 8 类管件切换。

## 准备环境

加载 ROS 2 和 Orbbec 驱动环境，使用与 ROS 2 兼容的 Python。离线包已有依赖和模型时，直接执行环境自检。全新部署按 `config/upstream.json` 准备上游源码，在目标环境安装 CUDA 版 PyTorch、TorchVision 和 TensorRT 10，并构建 FoundationPose 的 `mycpp` 扩展。[Orbbec 驱动](https://github.com/orbbec/OrbbecSDK_ROS2) · [FoundationPose](https://github.com/NVlabs/FoundationPose)

```bash
python -m pip install -r requirements.txt
bash scripts/run_live.sh --check
```

Git 检出用 `git lfs pull` 获取网格和 SAM2 权重。需要重建 TensorRT 引擎时，将 ONNX 放在 `assets/weights/pipe_yolo/models/`，在目标 GPU 上运行 `python src/yolo_standalone/build_tensorrt.py`。可用 `FDPOSE_PYTHON` 指定实时入口的解释器。

## 实时位姿

```bash
bash scripts/run_live.sh
```

- 默认序列号保存在本机的 `var/camera.serial`，文件中只写一行序列号。用 `--serial` 或 `ORBBEC_SERIAL` 覆盖默认值，用 `ros2 run orbbec_camera list_devices_node` 查询设备。
- `--camera-test` 只读取十对对齐 RGB-D。 `--headless` 关闭窗口，`--part` 选择零件，`--frames` 限制跟踪帧数。
- `--detector roi-sam2` 使用 ROI 框选，可省略 TensorRT。无头运行时用 `--target-roi X0 Y0 X1 Y1` 指定归一化区域。
- `--ros-pose-topic` 将位姿发布到指定 ROS 话题。已有相机驱动时，可通过 `fdpose_bringup` 的 `fdpose_live.launch.py` 接入，传入 `project_root` 和 `serial`。

## 独立 YOLO 查看器

```bash
bash scripts/run_yolo.sh
```

在桌面终端启动会弹出实时窗口，按 Q 或 Esc 退出。相机模式需要 Orbbec Python SDK，可用 `FDPOSE_YOLO_PYTHON` 指定解释器。`--profile 848x480@60` 选用 60 FPS 模式，`--image` 读取离线图片。可用 `--model` 指定引擎或 ONNX，使用 ONNX 时需要 ONNX Runtime。`--headless` 只在终端输出。

## 日志与导出

`var/log/` 保留最近 1,000 次运行日志。需要保存结果时加 `--output var/export/名称`，可导出位姿 JSONL 或检测 JSONL、CSV。Git 忽略整个 `var/`。

本项目尚未声明许可证。FoundationPose 补丁附有上游许可。
