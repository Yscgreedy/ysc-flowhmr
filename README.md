# ysc-flowhmr

![version](https://img.shields.io/badge/version-0.4.0-blue)
![license](https://img.shields.io/badge/license-Apache--2.0-brightgreen)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![nodes](https://img.shields.io/badge/nodes-44-lightgrey)
[![ci](https://github.com/Yscgreedy/ysc-flowhmr/actions/workflows/ci.yml/badge.svg)](https://github.com/Yscgreedy/ysc-flowhmr/actions/workflows/ci.yml)

将 FlowHMR 视频动捕接入 ComfyUI：输入普通视频帧（`IMAGE`），全本地完成检测、token 提取、相机条件、MMDiT 采样、SMPL-H 蒙皮、接触/贴地后处理与导出（NPZ / JSON / CSV / 蒙皮 GLB）。插件无任何下载、上传或联网代码，上游权重需自行准备。

> **商用前请先看许可**：`third_party/vggt-omega/` 采用 Meta 的 **FAIR Noncommercial Research License v1**，随插件分发时整包仅限非商用研究。如需商用，请删除该目录并将相机节点的 `vggt_source` 指向你自己的检出，功能不变。详见 [NOTICE.md](NOTICE.md) 与 [`third_party/README.md`](third_party/README.md)。

## 1 安装与前置条件

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Yscgreedy/ysc-flowhmr.git
cd ysc-flowhmr
pip install -r requirements.txt
```

- 重启 ComfyUI，节点位于菜单 `YSC > FlowHMR`。安装后建议先运行 **FlowHMR Model Paths**，查看缺失权重与源码树解析结果。
- 插件不依赖 ffmpeg 或外部可执行文件；目录名无需固定为 `ysc-flowhmr`。升级仅需 `git pull`，不要覆盖 `ComfyUI/models/`。
- `torch` / `torchvision` 由 ComfyUI 本体提供，不在 `requirements.txt` 锁版本。SAM 2.1 节点另需安装官方 `sam2` 包；`flash_attn` 缺失时自动回退至 PyTorch SDPA。如需独立 venv，见 [`docs/custom_venv.md`](docs/custom_venv.md) 与 `requirements-resolved.txt`。

### 1.1 权重目录

插件向 ComfyUI 注册以下四个模型目录（也可通过 `FLOWHMR_MODELS_ROOT` 环境变量指向已有 FlowHMR 目录）：

```
ComfyUI/models/
├── flowhmr/
│   ├── flowhmr_latest.ckpt              必装   主模型
│   └── flowhmr_base.ckpt                可选   躯干优化用 SFT base
├── flowhmr_perception/
│   ├── yolox_l.pth                      必装   YOLOX-L 人物检测
│   ├── sam-3d-body-dinov3/
│   │   ├── model.ckpt                   必装   含 DINOv3 backbone 权重
│   │   ├── model_config.yaml            必装
│   │   └── assets/mhr_model.pt          必装
│   ├── vggt_omega_1b_512.pt             可选   运镜相机估计
│   └── sam2/sam2.1_hiera_small.pt       可选   交叉遮挡分割
├── geometry_estimation/
│   └── moge_2_vitl_normal_fp16.safetensors 可选 Camera Intrinsics(mode=moge2) 单目内参估计
├── flowhmr_body/
│   ├── smplh/neutral/model.npz          必装   SMPL-H 中性体型（支持 .npz/.pkl）
│   ├── smpl_neutral_J_regressor.pt      必装
│   └── mano_v1_2/models/MANO_{LEFT,RIGHT}.pkl  可选   HaMeR 手势校验
└── hamer/
    ├── hamer.ckpt                       可选   手指精修
    ├── model_config.yaml                可选
    └── mano_mean_params.npz             可选
```

SMPL-H 与 MANO 为注册制许可，需自行从 `mano.is.tue.mpg.de` 下载。`sam-3d-body`、`dinov3`、`hamer_inference`、`vggt-omega`、`geocalib_inference` 的推理源码树已随 `third_party/` 分发，节点对应路径留空即可自动解析（顺序：节点输入 → 插件 `third_party/` → `FLOWHMR_LEGACY_ROOT`）。

## 2 节点总览（44 个）

`nodes/__init__.py` 通过 `comfy_entrypoint()` 注册 44 个 V3 节点，完整输入/输出签名以各节点的 `define_schema()` 及 [`tests/schema_golden.json`](tests/schema_golden.json) 为唯一事实来源：

| 菜单类别 | 数量 | 核心节点与用途 |
| --- | ---: | --- |
| `Loaders` | 3 | `FlowHMRModelLoader`、`SMPLHBodyLoader`、`FlowHMRModelUnload` |
| `Perception` | 13 | 内联 YOLOX 检测与 ByteTrack 跟踪、内联 SAM 2.1 遮挡分割、内联 SAM 3D token 提取（含磁盘缓存）、VGGT 相机、截断可见性与人物档案 |
| `Motion` | 5 | `FlowHMRMotionSampler`、`FlowHMRInpaintSampler`、`FlowHMRMotionDecode`、`FlowHMRTorsoOptimize`、`FlowHMRHandRefine` |
| `Body` | 1 | `FlowHMRMotionToJoints` |
| `Postprocess` | 11 | `FlowHMRPostprocess` 一站式管线及独立滤波、接触 IK、脚掌贴平、贴地、重力对齐、变换/裁剪/拼接 |
| `Metrics` | 2 | `FlowHMRMotionMetrics`（脚滑/穿地/浮空/抖动/重投影 IoU）、`FlowHMRScaleToIoU` |
| `Export` | 2 | `FlowHMRExport`（统一导出 `glb` / `npz` / `json` / `csv`，含 `smplh`/`mixamo`/`rigify`/`vrm` 骨骼映射）、`FlowHMRLoadMotionNPZ` |
| `Visualize` | 5 | `FlowHMRPreview3D`（支持 `overlay` 2D 叠加与 `side_by_side_3d` 3D 转台，支持直连 `motion` + `body`）、`FlowHMRDrawBoxes`、`FlowHMRMaskOverlay`、`FlowHMRMotionCurve`、`FlowHMRRootTrajectory` |
| `Utils` | 2 | `FlowHMRModelPaths`、`FlowHMRFrameCount` |

## 3 核心工作流与用法

### 3.1 最短可用链路

```
LoadImage / VHS_LoadVideo
  ├─► Person Detections (All) ─► Person Tracker (ByteTrack) ─┐
  └────────────────────────────────────────► SAM 3D Body Tokens
                                                     │
                                        Assemble FlowHMR Feature（默认固定机位）
                                                     │
                                           FlowHMR Motion Sampler
                                                     │
                                           FlowHMR Decode Latent
                                                     │
                                       Motion Postprocess Pipeline
                                                     │
                          ┌──────────────────────────┼──────────────────────┐
                          ▼                          ▼                      ▼
              Preview Skeleton (2D / 3D)     FlowHMR Export Motion  Root Trajectory Plot
                          │
                      SaveImage
```

仓库内置可校验 API 示例工作流（`examples/`）：
- `examples/workflow_api.json`：标准全链路 + `flowhmr_base.ckpt` 躯干优化支路。
- `examples/workflow_group_sam2_api.json`：群舞/伴舞防串人模板（`Person Tracker` → `SAM 2.1 Person Segment`（直接输出 `mask`）→ `SAM 3D Body Tokens`）。
- `examples/workflow_vnext_api.json` / `examples/workflow_offline_vnext_api.json`：vNext 全链与纯离线 NPZ 后处理迭代模板。

### 3.2 关键实践约束

- **后处理推荐顺序**：`FlowHMRPostprocess` 内置推荐顺序（高斯滤波 → 脚部接触 IK → 脚掌贴平 → 手指限幅 → 地面轨对齐 `series`）。若手动串联，务必将 `Floor Align(mode=series)` 置于最后，不要在落地后再挂滤波节点。
- **HaMeR 手指精修顺序**：`HaMeR → Motion Finger Limits → Motion Filter(finger_sigma)`；在 8 GB 显存卡上先卸载 SAM 3D（约 3.5 GB）再加载 HaMeR（约 2.75 GB）。
- **Token 缓存复用**：`SAM 3D Body Tokens`（`cache_mode=auto`）按输入与构建身份哈希落盘，命中时直接跳过 SAM 3D 权重加载与推理；`cache_mode=read_only` 可在未命中时直接报错而不加载模型。
- **导出坐标约定**：NPZ/JSON/CSV 与上游桌面版一致（根节点绕 Y 轴转 180°，`trans` 的 x/z 取反）；GLB 为 T-pose 蒙皮网格与 52 骨骼，可用 `rig` 参数切换 `smplh`/`mixamo`/`rigify`/`vrm` 命名并在 Blender 中直接世界空间重定向。FBX / VMD / VRMA 导出留在 Blender 侧完成。
- **显存与序列上限**：MMDiT 建议选 `bfloat16`（约 0.95 GB 峰值）；固定机位无需 VGGT（4.26 GB），如需更准的单目焦距内参可在 `Camera Intrinsics` 选 `mode=moge2`（约 2.95 GB 峰值，默认用后自动卸载，且无需再对固定机位输出叠加 `Gravity Align`）。VGGT 单次采样上限 64 帧；FlowHMR 单段 `max_frame` 为 360 帧（30 fps 约 12 秒），更长片段请切段后用 `Motion Concat` 拼接。

## 4 排错

| 现象 | 处理 |
| --- | --- |
| 下拉框缺少 checkpoint | 确认文件在 `ComfyUI/models/flowhmr/`，运行 `FlowHMR Model Paths` 检查路径 |
| `Checkpoint geometry does not match the config` | 删除 ckpt 同目录下不匹配的 `config.yml`，改用内置配置 |
| 动作无位移 | 检查是否漏接 `FlowHMR Decode Latent`（`trans` 在解码阶段生成） |
| 多人镜头检测框跳变 | 使用 `Person Tracker (ByteTrack)`；人物交叉重叠时改接 `SAM 2.1 Person Segment` + `SAM 2.1 Body Boxes` |
| `SAM 2.1 Body Boxes` 报找不到全身帧 | 更换非遮挡的 `anchor_frame`，或确认目标在镜头中出现过全身 |

## 5 测试、验收门与架构契约

单元测试无需权重与 GPU，但需在 ComfyUI 插件目录布局（`<ComfyUI>/custom_nodes/ysc-flowhmr`）下运行：

```bash
python -m unittest discover -s tests
python tests/gate.py --all
```

入口必须使用 `discover -s tests`（避免与 `site-packages` 中的同名 `tests` 包冲突）。

- 架构契约与设计文档：[`docs/contracts/`](docs/contracts/)（`motion_schema.md`、`identity.md`、`vram.md`、`worker.md`）、[`docs/metrics.md`](docs/metrics.md)、[`docs/design/fps-normalization.md`](docs/design/fps-normalization.md)。
- 贡献规范、版本与变更记录：[`CONTRIBUTING.md`](CONTRIBUTING.md)、[`CHANGELOG.md`](CHANGELOG.md)、[`SECURITY.md`](SECURITY.md)、[`NOTICE.md`](NOTICE.md)。
