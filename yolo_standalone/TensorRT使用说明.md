# 独立 YOLO：TensorRT GPU / ONNX CPU

`detect.py` 是通用入口；`detect_848x480_60fps.py` 与原 Spark 部署的 60 FPS 入口一致。两者优先选 `models/best_fp16.engine`；仅当该文件不存在时选 ONNX，反序列化报错不会自动回退。

在 `yolo_standalone/` 下执行。确认本目录有兼容的虚拟环境和 `models/best_fp32.onnx` 后，在原目标 Spark 环境重建 FP16：

```bash
.venv/bin/python -m pip install -r requirements-tensorrt.txt
.venv/bin/python build_tensorrt.py --precision fp16
bash run.sh --model models/best_fp16.engine --image /path/to/image.jpg --no-web
```

依赖文件对应原 NVIDIA GB10 Spark（aarch64、CUDA 13）部署。FP16 是引擎内部精度，输入和输出仍为 FP32。如需显式使用 CPU：

```bash
bash run.sh --model models/best_fp32.onnx --image /path/to/image.jpg --no-web
```

`models/best_fp16.json` 记录原引擎、ONNX 的 SHA256 和构建信息。重建后的引擎校验值可能不同；若要替换联动模型，应同时更新联动目录的引擎副本和所有引用该引擎的 `config/parts/*.json` 的 `engine_sha256`。
