# fdpose：DN110 管件 6D 位姿估计与跟踪（Spark GB10）

**流水线：** Orbbec Gemini 335L 对齐 RGB-D → YOLO11 TensorRT FP16 检测（8 类管件，`dn110mm-U031` 类别 4、`dn110mm-U030` 类别 7）→ SAM2 掩膜 → FoundationPose 首帧注册、逐帧跟踪与周期复核。默认零件 `dn110_u031`，通过 `--part` 可切换其余 8 类管件；不依赖 YOLO 时可用 `--detector roi-sam2` 手动框选 ROI 后由 SAM2 分割。另附可独立运行的 YOLO 检测工具（识别全部八类，不输出 6D 位姿）。

> **范围：** 只做视觉估计，不启动机械臂控制器、不发送运动指令。绝对 6D 精度尚未独立验证；`axis-stable` 只稳定管轴参考系，绕轴滚转不可观测。

部署目标是 NVIDIA GB10 Spark（aarch64、CUDA 13.0、TensorRT 10.13、ROS 2 Jazzy）。Jetson AGX Orin 的 Conda 部署链保留在 `scripts/jetson_setup.sh` 与 `config/runtime-jetson.txt`，见文末“Jetson（可选）”。

```mermaid
flowchart LR
  cam["Orbbec Gemini<br/>RGB-D"] --> align["深度对齐到彩色"]
  align --> det["YOLO11 TensorRT 检测<br/>或 ROI-SAM2"]
  det --> seg["SAM2.1 掩膜"]
  seg --> reg["首帧注册<br/>默认 3 轮精化"]
  reg --> track["逐帧跟踪<br/>每帧精化 2 轮"]
  track --> check{"周期复核<br/>投影 / 检测框 / 表面深度"}
  check -- 通过 --> out["poses.jsonl<br/>启用发布时输出 PoseStamped"]
  check -- 失配 --> recover["从最后确认位姿恢复"]
  recover -- 成功 --> track
  recover -- 失败 --> det
```

## 目录

| 路径 | 内容 |
| --- | --- |
| `src/fdpose_perception/` | RGB-D 同步及断流恢复、YOLO/TensorRT 与 ROI-SAM2 检测、SAM2、FoundationPose 跟踪及日志 |
| `src/fdpose_bringup/` | 可选 ROS 2 launch 入口 |
| `scripts/` | Spark 启动、相机自检、合成 RGB-D 自检、断流恢复测试 |
| `config/parts/` | 零件配置：网格、几何、权重、类别 ID 与类别名 |
| `config/mesh/`、`config/geometry/` | 米制网格、原始 CAD 网格与网格→目标变换 |
| `yolo_standalone/` | 独立 YOLO RGB-D 检测、ONNX/TensorRT 后端、TensorRT 构建与对拍 |
| `tests/` | 8 类选择器回归测试（无需相机/GPU） |
| `patches/` | FoundationPose 平台适配补丁及上游许可证 |

## 1. 部署（Spark）

复用原 Spark 的 Python/CUDA 环境与 ROS 2 Jazzy Orbbec 驱动。默认解释器为 `~/robot_stack/envs/fdpose-spark/bin/python`，可用 `FDPOSE_PYTHON` 覆盖。驱动若非系统安装，保留原部署的 `.runtime/orbbec-jazzy-setup.bash` 和对应 overlay，或先 source 可用的驱动工作区。

**运行前必须就位的资产：**

- `third_party/FoundationPose`：按 `config/upstream.json` 固定提交检出，并按编号应用 `patches/*.patch`。
- `third_party/sam2`：固定提交源码，通过 `sys.path` 使用，不 pip 安装。
- `weights/sam2.1_hiera_small.pt`：通过 Git LFS 分发，`git lfs pull` 后确认不是指针文件。
- `weights/pipe_yolo/models/best_fp16.engine`：目标机 TensorRT 引擎，不入库。原 Spark 部署可直接沿用；换 GPU 或 TensorRT 版本后需重建（`yolo_standalone/build_tensorrt.py`），并在零件配置里更新 `engine_sha256`。若目标机没有 TensorRT Python 绑定，先运行 `bash scripts/setup_pipe_tensorrt.sh <含 tensorrt 的 site-packages>` 建 `.runtime/pipe-tensorrt` 符号链接（`.runtime/` 不入库，换机需重建）。
- `weights/pipe_yolo/classes.txt`：八类类别表，必须与引擎输出一致。
- `config/mesh/DN110_U031_detail_foundationpose_m.ply`：U031 高精度 detail 网格（米制，Z 为管轴），随仓库分发。
- `config/mesh/cad/`：8 个零件的原始 SOLIDWORKS 米制导出（`dn50mm-U031`、`dn50mm-U014`、`dn50mm-U010`、`dn75x50mm-U004`、`dn110mm-U031`、`dn110mm-U009`、`dn110mm-U033`、`dn110mm-U030`），保持 CAD 轴向。

## 2. 快速开始（Spark 桌面）

```bash
bash scripts/run_330s.sh --camera-test          # 读取 10 对 RGB-D，不加载模型
bash scripts/run_330s.sh                       # 有 DISPLAY 时打开预览
bash scripts/run_330s.sh --headless --frames 120 # 跟踪 120 帧后正常退出
```

默认序列号 `CP2C5630002S`、640×480@30 FPS，可用 `ORBBEC_SERIAL`、`ORBBEC_WIDTH`、`ORBBEC_HEIGHT` 覆盖。按 Q / Esc 或 Ctrl+C 退出；如原后台预览在运行，先执行 `bash scripts/stop_pipe_preview.sh`。不要与独立 YOLO 同时占用相机。

## 3. 零件切换

零件配置在 `config/parts/`，`--part` 默认 `dn110_u031`。配置字段：

| 字段 | 说明 |
| --- | --- |
| `detector` | `yolo` 或 `roi-sam2` |
| `weights` | `.engine` 走 TensorRT 检测（8 类管件） |
| `class_id` / `class_name` | YOLO 类别 ID 与期望类别名，TensorRT 检测器会校验两者一致 |
| `mesh` / `mesh_units` | 网格路径与单位（`m` 或 `mm`） |
| `geometry` | 网格→目标的 4×4 变换 JSON |

显式传入 `--mesh`、`--geometry`、`--weights`、`--class-id`、`--detector`、`--mesh-units` 时覆盖零件配置。

| 零件 | 类别 | 网格 | 状态 |
| --- | --- | --- | --- |
| `dn110_u031` | 4 | `config/mesh/DN110_U031_detail_foundationpose_m.ply`（detail，257152 顶点，Z 管轴） | 默认；网格与几何已入库，引擎需在目标机就位 |
| `dn110_u031_cad` | 4 | `config/mesh/cad/dn110mm-U031.PLY`（原始 CAD） | 可选；CAD 坐标系，Z 轴是否为管轴未验证 |
| `dn110_u030` | 7 | `config/mesh/cad/dn110mm-U030.PLY` | 可用；原始 CAD 导出，米制 |
| `dn110_u009` | 5 | `config/mesh/cad/dn110mm-U009.PLY` | 可用；原始 CAD 导出，米制 |
| `dn110_u033` | 6 | `config/mesh/cad/dn110mm-U033.PLY` | 可用；原始 CAD 导出，米制 |
| `dn50_u031` | 0 | `config/mesh/cad/dn50mm-U031.PLY` | 可用；原始 CAD 导出，米制 |
| `dn50_u014` | 1 | `config/mesh/cad/dn50mm-U014.PLY` | 可用；原始 CAD 导出，米制 |
| `dn50_u010` | 2 | `config/mesh/cad/dn50mm-U010.PLY` | 可用；原始 CAD 导出，米制 |
| `dn75x50_u004` | 3 | `config/mesh/cad/dn75x50mm-U004.PLY` | 可用；原始 CAD 导出，米制 |

`dn110_u031` 的 detail 网格 Z 轴为管轴。`config/mesh/cad/` 下 8 个原始 CAD 网格保持 CAD 轴向，几何 JSON 由包围盒中心与 CAD 轴向生成（`validated: false`）；`axis-stable` 稳定的是 CAD Z 轴，是否为真实管轴需按零件确认，绝对位姿精度未独立测量。

Spark 启动脚本用 `FDPOSE_PART` 切换零件，例如 `FDPOSE_PART=dn110_u030 bash scripts/run_330s.sh`；也可直接追加 `--part dn110_u030`。

### 桌面 8 类切换

`--select-pipe` 在桌面预览中打开 8 类下拉框；切换时只调用 `PipeYoloDetector.select_class`，不重载引擎、不关闭相机：

```bash
bash scripts/run_pipe_selector.sh          # 默认类别 4
bash scripts/run_330s.sh --select-pipe     # 需要 --show
```

每次切换创建 `output/NNN-<part>/`，根目录写 `target_switches.jsonl`。类别顺序由 `weights/pipe_yolo/classes.txt` 与 `config/parts/` 的 `class_id` 共同校验；顺序不一致或缺少零件配置会在启动时报错。切换模式要求 raw 朝向，且不发布 ROS 位姿。

回归测试（无需相机/GPU）：

```bash
FDPOSE_PYTHON=~/robot_stack/envs/fdpose-spark/bin/python bash scripts/test_pipe_selector.sh
```

## 4. ROS 2 launch（可选）

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --base-paths src --packages-up-to fdpose_bringup
source install/local_setup.bash
export ROS_DOMAIN_ID=117
ros2 launch fdpose_bringup fdpose_live.launch.py \
  serial:=CP2C5630002S part:=dn110_u031 orientation_mode:=axis-stable frames:=0 \
  output:="artifacts/gemini-ros-$(date +%Y%m%d-%H%M%S)"
ros2 topic echo /fdpose_dn110/pose --once
```

launch 不启动相机驱动，需先在另一终端启动 Orbbec 驱动（参数见 `scripts/run_330s.sh`）。`part` 选零件配置；`orientation_mode:=axis-stable` 输出稳定管轴参考系，但绕轴滚转不可观测。

## 5. CLI 参数

入口 `src/fdpose_perception/fdpose_perception/live_pose.py`，启动脚本都是它的薄封装。

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--part` | `dn110_u031` | `config/parts/` 下的零件配置 |
| `--mesh` / `--geometry` / `--mesh-units` / `--weights` / `--detector` / `--class-id` | 取零件配置 | 覆盖零件配置 |
| `--serial` / `--output` | 必填 | 相机序列号、输出目录（须不存在） |
| `--camera-namespace` | `/gemini` | Orbbec 话题命名空间 |
| `--detector` | 零件配置 | `yolo` 或 `roi-sam2` |
| `--target-roi` | 无 | `roi-sam2` 的归一化框；无头模式必填，`--show` 时可交互框选 |
| `--sam2-checkpoint` | `weights/sam2.1_hiera_small.pt` | SAM2 检查点 |
| `--orientation-mode` | `raw` | `axis-stable` 增加稳定轴向参考；滚转不可观测 |
| `--ros-pose-topic` / `--ros-axis-pose-topic` | 关 | 发布原始位姿 / axis-stable 位姿，须为绝对话题名 |
| `--frames` | `60` | 注册后跟踪帧数，`0` 为持续运行 |
| `--init-width` / `--est-refine-iter` | `640` / `3` | 注册降采样宽度、注册精化轮数 |
| `--show` | 关 | 桌面预览，需要 `DISPLAY` |
| `--select-pipe` | 关 | 桌面 8 类下拉切换，复用同一个引擎；需要 `--show`、raw 朝向 |

`--weights` 和 `--sam2-checkpoint` 的默认路径相对 `FDPOSE_ROOT`；直接运行 CLI 时若未设置该变量，则以源码仓库根目录为准。权重是 Git LFS 指针时，加载前会报出恢复命令。

## 6. 输出

桌面脚本将结果写入 `artifacts/gemini-*/`；ROS 2 launch 写入 `output` 指定目录。

| 文件 | 内容 |
| --- | --- |
| `poses.jsonl` | 每帧 `T_camera_target_m`，平移单位米；`axis-stable` 时另含 `T_camera_target_axis_stable_m` 与 `tube_axis_camera` |
| `initial_mask.jpg` | 首次通过注册检查的掩膜叠加图 |
| `first_pose.jpg`、`last_pose.jpg` | 首尾位姿叠加图 |
| `summary.json` | 零件、类别、检测器、注册耗时、跟踪帧率、延迟分位数、复核/恢复/重置次数、RGB-D 超时次数 |
| `drift/<帧号>/` | 复核失配现场：前后 RGB-D、内参、候选与恢复位姿、验证指标 |
| `target_roi.json` | `roi-sam2` 模式使用的归一化 ROI |

失配现场可离线回放，默认在 640 与 320 像素宽度下分别跟踪、复核并计时：

```bash
python src/fdpose_perception/fdpose_perception/replay_drift.py <漂移目录> \
  --part dn110_u031 --target-roi X0 Y0 X1 Y1 --output <结果.json>
```

**相机断流恢复：** Gemini 短时 RGB-D 超时进入等待并显示提示，恢复后重置位姿并重新注册；持续超过 60 秒报错。`summary.json` 的 `rgbd_timeout_events` 记录等待次数。

## 7. 独立 YOLO（`yolo_standalone/`）

独立工具识别全部八类，不输出 6D 位姿；优先 TensorRT，引擎不存在才选 ONNX。

```bash
cd yolo_standalone
bash setup.sh                            # 首次使用，创建本目录自己的 .venv
bash run.sh --list-cameras
bash run.sh --no-web                     # 优先 TensorRT；引擎不存在才选 ONNX
bash run.sh --model models/best_fp32.onnx --image /path/to/image.jpg --no-web
```

TensorRT 依赖与重建步骤见 [TensorRT 使用说明](yolo_standalone/TensorRT使用说明.md)。引擎与 ONNX 文件被 `.gitignore` 忽略，需在目标机生成。

## 8. 自检脚本

| 脚本 | 用途 |
| --- | --- |
| `scripts/smoke_gemini_ros.py` | 用与实时相同的相机适配器读取 10 对对齐 RGB-D，不加载模型 |
| `scripts/smoke_pipe.py` | 合成 RGB-D 验证网格、SAM2、FoundationPose CUDA、注册与跟踪，不证明真实相机精度 |
| `scripts/test_rgbd_recovery.py` | 真实相机集成测试，注入一次 RGB-D 超时验证恢复 |
| `scripts/stop_pipe_preview.sh` | 停止原后台预览服务 |

## 9. Jetson（可选，保留）

Jetson AGX Orin 的 Conda 部署链仍可用：

```bash
bash scripts/jetson_setup.sh all
```

脚本按 `/etc/nv_tegra_release` 选择 L4T R36 / R39 依赖，在 `~/miniforge3/envs/fdpose` 创建独立 Conda 环境；依赖约束见 `config/runtime-jetson.txt`。当前 Spark 部署不需要这一步。Jetson 上还需链接系统 TensorRT 绑定（`bash scripts/setup_pipe_tensorrt.sh /usr/lib/python3/dist-packages`），并在 Orin 上重建引擎。

## 10. Git 说明

源码、配置、类别表、米制 PLY 可纳入版本管理；`third_party/`、`.runtime/`、`artifacts/`、`.cache/`、TensorRT 引擎、ONNX、独立 YOLO 的虚拟环境与输出默认忽略。权重与 U031 米制网格通过 Git LFS 分发，克隆后执行 `git lfs pull`。FoundationPose 平台补丁附带上游许可证。

## 许可与引用

**本仓库自身许可尚未声明**，在明确选择许可证之前不应假定代码可被再分发或用于商业用途。

本工程围绕 NVlabs FoundationPose 构建，若对你有帮助请引用上游论文：

```bibtex
@inproceedings{wen2024foundationpose,
  title     = {FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects},
  author    = {Wen, Bowen and Yang, Wei and Kautz, Jan and Birchfield, Stan},
  booktitle = {CVPR},
  pages     = {17868--17879},
  year      = {2024}
}
```
