# ysc-flowhmr

![version](https://img.shields.io/badge/version-0.4.0-blue)
![license](https://img.shields.io/badge/license-Apache--2.0-brightgreen)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![nodes](https://img.shields.io/badge/nodes-58-lightgrey)
[![ci](https://github.com/Yscgreedy/ysc-flowhmr/actions/workflows/ci.yml/badge.svg)](https://github.com/Yscgreedy/ysc-flowhmr/actions/workflows/ci.yml)

FlowHMR 视频动捕搬进 ComfyUI：普通视频 → 3D 人体动作 → SMPL-H 参数 / 关节 / GLB。
上游模型权重由你自己安装，插件只负责读取和推理，没有任何下载、上传或联网代码。

> **装之前先看许可**：`third_party/vggt-omega/` 是 Meta 的 **FAIR 非商用研究许可**，
> 随插件分发时整包只能用于非商用研究。要商用就删掉那个目录、把 `vggt_source` 指向你自己的检出，
> 相机节点行为不变。详见 [NOTICE.md](NOTICE.md) 与 10。

## 目录

- [1 简介](#1-简介) — 1.1 安装
- [2 前置条件](#2-前置条件) — 2.1 权重放哪 / 2.2 第三方源码树 / 2.3 Python 依赖
- [3 节点（58 个，按类别）](#3-节点58-个按类别)
- [4 用法](#4-用法) — 4.1 最短可用链路 / 4.2 人员跟踪 / 4.3 SAM 2.1 交叉遮挡 / 4.4 躯干优化 /
  4.5 手指精修 / 4.6 接触修正、贴地与度量 / 4.7 导出与骨骼名映射 / 4.8 离线迭代与 token 复用
- [5 显存与运行效率](#5-显存与运行效率) — 5.1 显存策略 / 5.2 批处理边界 / 5.3 hand_stride / 5.4 16 帧全链路实测
- [6 检测器一致性](#6-检测器一致性)
- [7 已知限制](#7-已知限制) — 7.1 未移植的上游功能 / 7.2 已知不采用的做法 / 7.3 硬件、显存与序列长度
- [8 排错](#8-排错)
- [9 实现说明](#9-实现说明) — 9.1 token 落盘复用 / 9.2 源码树随插件分发 / 9.3 相机链口径修正 / 9.4 旋钮变更
- [10 许可与致谢](#10-许可与致谢)
- [11 版本与测试](#11-版本与测试)

## 1 简介

一段普通视频进，一条 SMPL-H 动作出：检测 → token 提取 → 相机条件 → MMDiT 采样 → 491 维解码 →
SMPL-H 蒙皮 → 接触/贴地修正 → 度量 → 导出/预览，全部在本机跑完。

- 网络结构来自 FlowHMR 官方仓库（Apache-2.0），MMDiT 460.4M 参数、491 维动作编码与官方一致。
- YOLOX-L 检测器是重新实现的纯推理版本，参数量 54,208,895，与 `yolox_l.pth` 逐层对齐（见 6）。
- SAM 3D Body / HaMeR / VGGT 的**源码树随插件分发**（`third_party/`，1.78 MiB / 1,864,351 字节，见 9.2）；
  `sam3d_source` / `hamer_source` / `vggt_source` 留空即用自带副本，旧工作流里的绝对路径也仍然能跑。
- 分工边界：插件做到 SMPL-H 动作与文件写出为止；FBX / VMD / VRMA 容器、角色重定向留在 Blender 侧，
  原因见 7.1。

### 1.1 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Yscgreedy/ysc-flowhmr.git
cd ysc-flowhmr
pip install -r requirements.txt
```

- 也可以从 ComfyUI-Manager 里搜 `ysc-flowhmr`（registry 登记后可用）。
- 重启 ComfyUI，菜单在 `YSC > FlowHMR`；装完先跑一个 **FlowHMR Model Paths**，它逐项报缺什么。
- 权重不随插件走：一个都没放也能启动，节点会告诉你缺哪个文件、该放哪（2.1）。
- 升级只 `git pull`，不要覆盖 `ComfyUI/models/`。
- 装在 `custom_nodes/` 下哪个子目录都行，目录名不必是 `ysc-flowhmr`；插件用
  `__file__` 定位自己的 `third_party/` 与测试，不依赖目录名。

## 2 前置条件

插件不需要任何外部可执行文件：不调用 ffmpeg 或子进程，视频帧以 ComfyUI 的 `IMAGE` 直接传进来。
要准备的只有权重（2.1）、可选的第三方源码树（2.2）与 Python 包（2.3）。
`examples/` 里的工作流还用到 VideoHelperSuite（`VHS_LoadVideo` / `VHS_VideoCombine`）与
`PreviewAny`，装不装随意——插件本身不 import 它们。

### 2.1 权重放哪

插件会向 ComfyUI 注册四个模型目录，都能在「模型」下拉里直接选。标「必装」的是最短链路要用的，
标「可选」的只在对应功能被接上时才会读：

```
ComfyUI/models/
├── flowhmr/
│   ├── flowhmr_latest.ckpt                必装   1.72 GiB   主模型
│   └── flowhmr_base.ckpt                  可选             躯干优化用 SFT base，不是 latest 的副本
├── flowhmr_perception/
│   ├── yolox_l.pth                        必装   414 MiB
│   ├── sam-3d-body-dinov3/
│   │   ├── model.ckpt                     必装   1.96 GiB   含 DINOv3 backbone 权重
│   │   ├── model_config.yaml              必装
│   │   └── assets/mhr_model.pt            必装   664 MiB
│   ├── vggt_omega_1b_512.pt               可选   4.26 GiB   只有运镜镜头需要
│   └── sam2/sam2.1_hiera_small.pt         可选             两人贴在一起时用（SAM 2.1 节点）
├── flowhmr_body/
│   ├── smplh/neutral/model.npz            必装             中性体型（也接受 SMPLH_NEUTRAL.npz/.pkl）
│   ├── smpl_neutral_J_regressor.pt        必装
│   └── mano_v1_2/models/MANO_LEFT.pkl     可选             HaMeR 载入时校验手势要用
│       mano_v1_2/models/MANO_RIGHT.pkl
└── hamer/
    ├── hamer.ckpt                         可选   2.51 GiB   手指精修
    ├── model_config.yaml                  可选
    └── mano_mean_params.npz               可选
```

**DINOv3 没有单独的权重文件**：`Dinov3Backbone` 以 `pretrained=False` 构建，backbone 权重就在
`sam-3d-body-dinov3/model.ckpt` 里；插件分发的只是 `third_party/dinov3` 源码树。

也可以把 `FLOWHMR_MODELS_ROOT` 环境变量指向已有的 FlowHMR 安装目录（支持 `models/...`
原始布局，多路径用系统路径分隔符），插件会同时在这两处查找。

装完先跑一个 **FlowHMR Model Paths** 节点，它会逐项列出找到/缺失的文件和实际路径，以及每个源码树
落到哪、来源是 `plugin` / `legacy` / `missing`。

> SMPL-H 与 MANO 是注册制许可，需要自己到 `mano.is.tue.mpg.de` 登录下载。
> 插件只读取，不复制、不打包。

### 2.2 第三方源码树

SAM 3D Body、HaMeR、VGGT 不是 pip 依赖，而是按目录导入的源码树。插件自带一份
（`third_party/`：dinov3 / geocalib_inference / hamer_inference / sam-3d-body / vggt-omega，
共 1.78 MiB / 1,864,351 字节，只留推理读到的文件），
所以对应输入留空就能跑；解析顺序与旧路径兼容见 9.2，每棵树的来源、许可、删掉了什么见
[`third_party/README.md`](third_party/README.md)。

> `third_party/vggt-omega/` 是 Meta 的 FAIR 非商用研究许可，带着它整包只能用于非商用研究。
> 要商用就删掉那个目录、把 `vggt_source` 指向你自己的检出，相机节点行为不变（见 10）。

### 2.3 Python 依赖

`requirements.txt` 列的是插件自己 import 的包：numpy、scipy、einops、PyYAML、Pillow、
matplotlib、opencv-python。

- torch / torchvision / numpy / scipy / einops / PyYAML / Pillow / tqdm 本来就随 ComfyUI 安装，插件不锁版本。
- **SAM 2.1** 节点额外需要官方 `sam2` 包（与权重 `sam2.1_hiera_small.pt` 一起提供）。
- `flash_attn` 是可选后端：缺失时 vendored 注意力自动退回 `torch` SDPA，功能不变。
- 想把区间钉成具体版本、或在独立 venv 里跑，见 `requirements-resolved.txt`（2026-11-30 /
  python 3.13.11 的解析快照，15 个 wheel / 106 MiB）与 `docs/custom_venv.md`（为什么值得做、
  用哪套 python、torch 的 cu130 变体怎么装、opencv 与 ComfyUI 的冲突、常见坑）。
  独立 venv 自担风险：插件只认上面这些区间，不承诺支持某个具体组合。

## 3 节点（58 个，按类别）

菜单位置：`YSC > FlowHMR > 类别`。插件目录名 `ysc-flowhmr`，和 `ysc-dlss5-pro`、
`ysc-kimodo`、`ysc-motion-bricks`、`ysc-hi3dv1` 统一归在 `YSC` 下。

节点名来自各节点的 `io.Schema(display_name=...)`；括号里的 key 是 `node_id`
（也就是 `class_type`，工作流 JSON 与 API 里用的是它）。

计数方法：`nodes/__init__.py` 遍历 13 个模块，收集所有 `io.ComfyNode` 子类，由 `comfy_entrypoint()`
交给 ComfyUI；每个节点的 `define_schema()` 是签名、显示名与类别的唯一来源。实测 58 个。逐模块：

| 模块 | 节点数 | 菜单类别（`CATEGORY`） |
| --- | --- | --- |
| `loading.py` | 3 | Loaders |
| `perception.py` | 14 | Perception |
| `segmentation.py` | 4 | Perception 3 + Visualize 1 |
| `truncation.py` | 2 | Perception |
| `motion.py` | 6 | Motion |
| `body.py` | 3 | Body |
| `postprocess.py` | 10 | Postprocess |
| `contact.py` | 1 | Postprocess |
| `sole.py` | 1 | Postprocess |
| `exporting.py` | 5 | Export |
| `visualize.py` | 5 | Visualize |
| `utilities.py` | 2 | Utils |
| `metrics.py` | 2 | Metrics |
| 合计 | 58 | 9 个类别 |

3+14+4+2+6+3+10+1+1+5+5+2+2 = 58。下面 3.1–3.9 按**菜单类别**分节（逐个 `CATEGORY` 抄下来的），
所以有三节跨模块：Perception = `perception.py` 14 + `segmentation.py` 3 + `truncation.py` 2（19）；
Postprocess = `postprocess.py` 10 + `contact.py` 1 + `sole.py` 1（12）；
Visualize = `visualize.py` 5 + `FlowHMRMaskOverlay` 1（6）。

### 3.1 Loaders（3）

| 节点 | 作用 | 输入 → 输出 |
| --- | --- | --- |
| FlowHMR Model Loader `(FlowHMRModelLoader)` | 载入 `flowhmr_latest.ckpt` 或 `flowhmr_base.ckpt`，建 MMDiT | `checkpoint` `precision` `device`，可选 `use_sibling_config` → `model` `report` |
| SMPL-H Body Loader `(SMPLHBodyLoader)` | 载入 SMPL-H 体型（neutral / male / female） | `variant` `device` → `body` `path` |
| FlowHMR Unload Models `(FlowHMRModelUnload)` | 按 scope 释放缓存模型（常放流程末尾） | `scope`，可选 `trigger` → `released` |

### 3.2 Perception（19 = `perception.py` 14 + `segmentation.py` 3 + `truncation.py` 2）

| 节点 | 作用 | 输入 → 输出 |
| --- | --- | --- |
| YOLOX-L Loader `(YOLOXLoader)` | 载入 `yolox_l.pth` | `checkpoint` `device` `bn_mode` → `detector` |
| Person Detections (All) `(FlowHMRPersonDetections)` | 每帧所有人框与分数，给跟踪器或 SAM 2.1 | `detector` `image` + 阈值 → `detections` `counts` |
| Person Tracker (ByteTrack) `(FlowHMRPersonTracker)` | 跨帧关联锁定目标（支持 `center_tallest` / `smooth_kernel`） | `detections` `high_threshold` `low_threshold` `iou_threshold` `max_age` `select` `index`，可选 `smooth_kernel` → `boxes` `track_id` `report` |
| Manual Person Box `(FlowHMRManualBoxes)` | 手写框，跳过检测器 | `frame_count` `x1` `y1` `x2` `y2` `width` `height` → `boxes` |
| Person Box From Mask `(FlowHMRBoxFromMask)` | 由掩码 / 覆盖率通道推逐帧人框 | `mask` `threshold` `padding` → `boxes` |
| SAM 2.1 Loader `(SAM2Loader)` | 载入 `sam2.1_hiera_small.pt` | `checkpoint` `device` → `sam2` `report` |
| SAM 2.1 Person Segment `(FlowHMRSAM2Segment)` | 锚点帧起前后传播；接 `boxes` 只分割跟踪目标为 `person 0`，或接 `detections` 分割多人 | `sam2` `image` `anchor_frame` `people` `precision`，可选 `detections` `boxes` `offload_after` → `segments` `report` |
| SAM 2.1 Body Boxes `(FlowHMRMaskBodyBoxes)` | 把某人掩码变成「整个人大小」的裁切框并输出逐帧二值掩码 | `segments` `person`，可选 `detector_boxes` → `boxes` `report` `mask` |
| SAM 3D Body Loader `(SAM3DLoader)` | 载入 sam-3d-body（源码树 + `model.ckpt`） | `sam3d_source` `checkpoint` `device` → `sam3d` |
| SAM 3D Body Tokens `(SAM3DFeatureExtract)` | 提取 `(T,3072)` token 与左右手框；可选 `mask` 剔除背景伴舞 | `sam3d` `image` `boxes` `hand_stride`，可选 `intrinsics` `offload_after` `mask` → `tokens` `hand_boxes` |
| FlowHMR Token Cache `(FlowHMRTokenCache)` | 键命中就跳过 SAM 3D，未命中才跑并落盘（含可选 `mask` 键盐） | `image` `boxes` `hand_stride` `cache_key`，可选 `sam3d` `intrinsics` `offload_after` `mask` → `tokens` `hand_boxes` `report` |
| Static Camera `(FlowHMRStaticCamera)` | 固定机位的相机条件（仅需在有外部相机节点消费 `camera` 时使用） | `frame_count` → `camera` |
| VGGT Camera Estimate `(FlowHMRVGGTCamera)` | VGGT-Omega 反求原片机位 | `image` `vggt_source` `checkpoint` `interval` `resolution` `compact` `device` → `camera` `report` |
| Camera To Feature `(FlowHMRCameraFeature)` | 相机序列编码成相机条件 | `camera` → `camera_R` `report` |
| Assemble FlowHMR Feature `(FlowHMRFeatureAssemble)` | 拼 token + 相机条件成 MMDiT 输入；不接相机时自动生成固定机位条件，也可直接接 `camera` | `tokens`，可选 `camera_R` `camera` → `feature` |
| Camera Intrinsics `(FlowHMRIntrinsics)` | 内参（自动或给水平 FOV） | `image` `mode` `horizontal_fov`，可选 `camera` → `intrinsics` |
| Static Camera Check (background motion) `(FlowHMRStaticCameraCheck)` | 抠掉所有检测框后用 LK 检测机位漂移与镜头硬切 | `image`，可选 `threshold_pct` `box` `detections` → `is_static` `shift_p95_px` `report` `first_cut_frame` |
| FlowHMR Part Visibility `(FlowHMRVisibilityMask)` | 估计各身体部位每帧可见性（截断/出画 L1/L2 修复输入） | `boxes` `image`，可选 `segments` `person` → `visibility` `report` |
| FlowHMR Subject Profile `(FlowHMRSubjectProfile)` | 汇总同一人物的体型 betas 与地面高度先验 | `motion` `body`，可选 `visibility` → `subject_profile` `report` |

### 3.3 Motion（6）

| 节点 | 作用 | 输入 → 输出 |
| --- | --- | --- |
| FlowHMR Motion Sampler `(FlowHMRMotionSampler)` | MMDiT 采样，出 latent | `model` `feature` `steps` `solver` `cfg_scale` `seed`，可选 `batch_seeds` `device` `offload_after` → `latent` `frames` |
| FlowHMR Inpaint Sampler (Truncation L2) `(FlowHMRInpaintSampler)` | 带可见性与地面先验的引导采样（修复出画截断） | `model` `feature` `reference_latent` `visibility` `steps` `cfg_scale` `offscreen_cfg_scale` `seed` `num_candidates` `solver` `intent` `guidance_scale` `spine_soft_weight`，可选 `subject_profile` `use_floor_ref` `use_lower_prior` → `latent` `report` |
| FlowHMR Decode Latent `(FlowHMRMotionDecode)` | 491 维解码成 SMPL-H 参数（`trans` 在这一步才生成） | `model` `latent` `body` → `motion` `summary` |
| FlowHMR Torso Optimize `(FlowHMRTorsoOptimize)` | 用 base 的躯干旋转 + 腿 IK 保住标准脚踝 | `motion` `base_motion` `body` → `motion` `report` |
| FlowHMR Hand Refine (HaMeR) `(FlowHMRHandRefine)` | 用 HaMeR 覆盖 30 个手指关节的局部旋转 | `motion` `image` `hand_boxes` `hamer_source` `checkpoint` `stride` `batch_size` `device` → `motion` `report` |
| FlowHMR Motion Info `(FlowHMRMotionInfo)` | 帧数 / 秒数摘要 | `motion` → `frames` `seconds` `summary` |

### 3.4 Body（3）

| 节点 | 作用 | 输入 → 输出 |
| --- | --- | --- |
| Motion To Joints `(FlowHMRMotionToJoints)` | 世界坐标关节 | `motion` `body` `index` → `joints` `report` |
| Motion To Mesh `(FlowHMRMotionToMesh)` | 蒙皮网格顶点与面 | `motion` `body` `index` `chunk` → `vertices` `faces` `report` |
| Joint Selector `(FlowHMRJointSelector)` | 按名字挑关节子集 | `joints` `names` → `selected` `resolved` |

### 3.5 Postprocess（12 = `postprocess.py` 10 + `contact.py` 1 + `sole.py` 1）

| 节点 | 作用 | 输入 → 输出 |
| --- | --- | --- |
| Motion Postprocess Pipeline `(FlowHMRPostprocess)` | 一站式默认后处理链：高斯滤波（不锁接触，交由后续 IK 重解踩地） → 脚部接触 IK → 脚掌贴平 → 手指限幅 → 地面轨对齐（单节点替代 5 个串联） | `motion` `body`，可选 `filter_sigma_seconds` `contact_ik` `contact_adv` `sole_level` `finger_limits` `floor_mode` `target_height` `camera` `visibility` → `motion` `report` |
| Motion Filter `(FlowHMRMotionFilter)` | 时间域平滑；`protect_contact` 用平滑羽化权重保护踩地下体链 | `motion` `sigma_seconds`，可选 `finger_sigma_seconds` `protect_contact` `contact_threshold` `body` → `motion` `report` |
| Motion Finger Limits `(FlowHMRFingerLimits)` | 手指总旋转角上限 | `motion` `strength` → `motion` |
| Motion Floor Align `(FlowHMRFloorAlign)` | 贴地：`median` / `min` / `series`（`series` 按平滑地面轨对齐，保留腾空高度） | `motion` `body` `target_height` `samples`，可选 `mode` → `motion` `shift` `report` |
| Motion Gravity Align `(FlowHMRGravityAlign)` | 依据相机/重力方向校正整体世界朝向 | `motion` `body` `camera`，可选参数 → `motion` `report` |
| Motion Foot Contact IK `(FlowHMRFootContactIK)` | 接触规划 → 去滑 → 两骨腿 IK，并写出 `ground` | `motion` `body`，可选 `release` `strength` `plant` `fix_skate` `floor_mode` `floor_height` `pelvis_drop` `max_knee_flex` → `motion` `report` `ground` |
| Motion Sole Level `(FlowHMRSoleLevel)` | 支撑脚脚掌贴平（只校 pitch / roll） | `motion` `body`，可选 `strength` `max_residual_deg` `guard` → `motion` `report` |
| Motion Transform `(FlowHMRMotionTransform)` | 缩放根轨迹 / 旋转 / 平移；`scale_body` 改体型，`scale_translation` 同步缩放位移与地面轨 | `motion` `scale` `yaw_degrees` `offset_x` `offset_y` `offset_z`，可选 `scale_body` `body` `scale_translation` → `motion` `report` |
| Motion Resample `(FlowHMRMotionResample)` | 改 motion 帧数 | `motion` `frames` → `motion` |
| Motion Blend `(FlowHMRMotionBlend)` | 两段动作按 alpha 混合 | `motion_a` `motion_b` `alpha` → `motion` |
| Motion Trim `(FlowHMRMotionTrim)` | 截取一段 | `motion` `start` `length` → `motion` |
| Motion Concat `(FlowHMRMotionConcat)` | 拼接 2–8 段：可选过渡帧、根对齐、重叠接缝；记录每段在合成时间轴上的位置 | `motion_a` `motion_b`，可选 `segments` `take_id` `motion_c`…`motion_h` `blend_frames` `align_root` `segment_policy` `seam_blend` → `motion`（附 `take_id` / `segment_index` / `segment_bounds`） |

### 3.6 Metrics（2）

| 节点 | 作用 | 输入 → 输出 |
| --- | --- | --- |
| FlowHMR Motion Metrics `(FlowHMRMotionMetrics)` | 脚滑 / 穿地 / 浮空 / 抖动 / 倾角 / 骨长 / 重投影 IoU，可与参考片比 delta | `motion` `body`，可选 `reference` `floor_mode` `floor` `camera` `intrinsics` `segments` `person` `boxes` → `report` `slip_p95_cm` `penetration_cm` `jitter` `body_tilt_deg` `reprojection_iou` `reprojection_series` |
| FlowHMR Scale To IoU `(FlowHMRScaleToIoU)` | 粗扫 + 细化找最贴掩码的身体尺度 | `motion` `body` `segments`，可选 `person` `camera` `intrinsics` `min_scale` `max_scale` `steps` `refine` → `motion` `scale` `iou` `report` |

### 3.7 Export（5）

| 节点 | 作用 | 输入 → 输出 |
| --- | --- | --- |
| Export SMPL-H NPZ `(FlowHMRExportNPZ)` | 写 SMPL-H npz（参数 + 接触 + ground） | `motion` `body` `filename` `index` → `path` |
| FlowHMR Load Motion NPZ `(FlowHMRLoadMotionNPZ)` | npz 读回 motion，优先用导出时写下的 `rot6d` | `filename`，可选 `fps` `index` `body` → `motion` `report` |
| Export Motion JSON `(FlowHMRExportJSON)` | 参数 + 关节世界坐标 | `motion` `body` `filename` `index` `include_joints` → `path` |
| Export Joints CSV `(FlowHMRExportCSV)` | 只写关节世界坐标 | `motion` `body` `filename` `index` → `path` |
| Export Skinned GLB `(FlowHMRExportGLB)` | 蒙皮 GLB，可选 `rig` 改骨骼名 | `motion` `body` `filename` `index` `scale`，可选 `rig` → `path` |

### 3.8 Visualize（6 = `visualize.py` 5 + `segmentation.py` 1）

| 节点 | 作用 | 输入 → 输出 |
| --- | --- | --- |
| Draw Skeleton `(FlowHMRDrawSkeleton)` | 把关节画回帧上；接 `boxes` 按框顶/框底贴合投影（保留下蹲与移动） | `image` `joints` `index` `thickness` `radius` `mode` `distance`，可选 `camera` `boxes` → `image` |
| Preview 3D Skeleton `(FlowHMRPreview3D)` | 左原片框贴合叠加 + 右旋转 3D 骨架与 `y=0` 网格并排预览 | `image` `joints`，可选 `boxes` `index` `yaw_start_deg` `yaw_step_deg` `height` → `image` |
| Draw Person Boxes `(FlowHMRDrawBoxes)` | 画检测 / 跟踪框 | `image` `boxes` `thickness` → `image` |
| SAM 2.1 Mask Overlay `(FlowHMRMaskOverlay)` | 掩码叠加，肉眼验收身份 | `segments` `image` `person` `alpha` → `image` |
| Motion Curve Plot `(FlowHMRMotionCurve)` | 通道曲线图 | `motion` `index` `channels` `height` `width` → `image` |
| Root Trajectory Plot `(FlowHMRRootTrajectory)` | 根轨迹俯视图 + 行程 | `motion` `index` `size` → `image` `travel_m` |

### 3.9 Utils（2）

| 节点 | 作用 | 输入 → 输出 |
| --- | --- | --- |
| FlowHMR Model Paths `(FlowHMRModelPaths)` | 逐项列出找到 / 缺失的权重与源码树 | `show_found` → `report` `missing` |
| Image Batch Info `(FlowHMRFrameCount)` | 帧数 / 高宽 + 帧率提示 | `image`，可选 `source_fps` → `frames` `height` `width` `report` |

## 4 用法

### 4.1 最短可用链路

```
LoadImage / VHS_LoadVideo
        │
        ├─► Person Detections (All) ─► Person Tracker (ByteTrack) ─┐
        │                                                          ▼
        └─────────────────────────────────────────► SAM 3D Body Tokens
                                                           │
                                              Assemble FlowHMR Feature
                                             （不接相机默认固定机位）
                                                           │
                                              FlowHMR Motion Sampler
                                                           │
                                               FlowHMR Decode Latent
                                                           │
                                             Motion Postprocess Pipeline
                                                           │
                            ┌──────────────────────────────┼──────────────────────┐
                            ▼                              ▼                      ▼
                    Motion To Joints               Export Skinned GLB     Root Trajectory Plot
                            │
                Preview 3D Skeleton / Draw Skeleton ─► SaveImage
```

`examples/workflow_api.json` 是这条链路的可运行 API 工作流（节点线路已按 schema 校验），
里面另外带了躯干优化的两次采样支路（见 4.4）；群舞/伴舞防串人模板见 `examples/workflow_group_sam2_api.json`。

### 4.2 人员跟踪（ByteTrack）

用 `Person Detections (All)` → `Person Tracker (ByteTrack)` 跨帧锁定同一目标，避免多人走动时在两人之间跳帧。

上游用的是 `supervision` 的 `sv.ByteTrack`。为了一个关联器引入新依赖不划算，这里实现了
等价的精简版（约 120 行）：高分框先认领轨迹，低分框再回收上一帧掉了的轨迹，
轨迹丢 `max_age` 帧才退休。

- `Person Detections (All)` 输出每帧**所有**人体框和分数；
- `Person Tracker` 按 `select`（`center_tallest` / `longest` / `highest_score` / `index`）选定一条轨迹，并可用 `smooth_kernel` 平滑人框抖动。

实测官方示例 16 帧（两人走动并交错）：

```
detect+track     0.68s
tracks 2, all (id, seen) = [[0, 16], [1, 16]]
选定轨迹 0，16/16 帧命中，框中心 586→607 px 平滑漂移
```

之前用「每帧选最大框」会在这两个人之间跳；现在整段锁定同一个人。

### 4.3 交叉遮挡：SAM 2.1

ByteTrack 靠 IoU 关联，两个人真正叠在一起时会断成两条轨迹、再重新分配身份。
`SAM 2.1` 用视频分割直接给每个人一条掩码流，身份由掩码自己维持。

```
Person Detections (All) ─→ Person Tracker (center_tallest) ──┐
SAM 2.1 Loader ──────────────────────────────────────────────┴─→ SAM 2.1 Person Segment (boxes)
                                                                       ├─→ SAM 2.1 Body Boxes (person=0) ─→ SAM 3D Body Tokens (boxes + mask)
                                                                       └─→ SAM 2.1 Mask Overlay（肉眼验收身份）
```

- `SAM 2.1 Person Segment` 推荐在群舞/伴舞场景下直接接 `Person Tracker` 的 `boxes`：只在锚点帧把跟踪目标作为 `person 0` 前后传播，既省 6–10× 推理时间，又避免多人编号错位；多目标同时跟踪仍可改接 `detections`。
- 掩码按位打包（1 bit/px），300 帧 1080p 约 78 MB，不会把显存或内存吃满。
- `SAM 2.1 Body Boxes` 不做「抱框」：每帧都跟着当前可见掩码走，只把**尺度**取自最近一次
  可靠全身观测，宽度按臂展先验（约等于身高）限制；同时输出第 3 路逐帧 `mask`，可直接接入 `SAM 3D Body Tokens` 过滤框内伴舞。
- 可靠性判据（都写在 `sam2_adapter.reliability`）：掩码填充率 > 0.25、宽高比 0.22–1.10、
  相对本人中位身高不短于 80%、别人的掩码在本框内占比 < 30%。

实测官方示例（960×540，两人同框 16 帧）：

```
SAM 2.1 载入            0.7s    常驻 1.8 GB
分割（前后各一次）      4.3s    2 个人、16/16 帧可见
躯干尺度框              0.05s   ready 16/16，宽高比 0.32（人体约 0.3）
掩码质量                人物 0 = 左侧女性、人物 1 = 右侧男性，16 帧未串
```

它和 `Person Tracker (ByteTrack)` **二选一**：单人镜头没必要上 SAM 2.1（多花 1.8 GB 和几秒），
两个人贴在一起走来走去时才值得。

### 4.4 躯干优化（两次采样）

`FlowHMR Torso Optimize` 接两个 motion：标准结果 + 用 `flowhmr_base.ckpt` 生成的 base 结果。

做法照上游：**只取 base 的骨盆 / 脊柱 / 颈 / 头的局部旋转**，然后用两骨 IK 把标准结果的
世界空间脚踝拉回原位。腿部局部角度不能直接照搬 base——骨盆朝向一变，整条腿链就跟着走，
角色会浮起来。只在够不到目标时做平滑的最小骨盆下沉，骨骼长度永不改变。

自检验证（合成骨架 + 两条不同摆动幅度的动作）：

```
ankle error        0.000 mm (mean) / 0.000 mm (max)
foot orientation   0.0000 deg
bone length error  0.0000 mm
pelvis drop        0.3 mm
torso matches base: True      others match standard: True
```

接线是**两次采样**：同一个 `feature`、同一个 `seed`，分别用 `flowhmr_latest.ckpt` 和
`flowhmr_base.ckpt` 各跑一次 `FlowHMR Motion Sampler` + `FlowHMR Decode Latent`，然后
`FlowHMR Torso Optimize` 收两份 motion。

```
Model Loader (latest) ─→ Motion Sampler ─→ Decode Latent ─┐
                                                          ├─→ Torso Optimize
Feature ───────────────→ Motion Sampler ─→ Decode Latent ─┘
Model Loader (base) ───↗
```

两个 ckpt 张量完全同构（304 个键，形状一致，strict 载入 0 missing / 0 unexpected），
但权重不同：base 是 GRPO 之前的 SFT 基座（epoch 24 / step 480k），latest 是精调后的
release（step 20k），归一化统计量逐位相同。所以采样必须各跑一遍，不能拿同一个 latent 凑。

16 帧真人素材实测（`01-ikun-front.mp4`，同 seed=0）：

```
latent |latest - base|        mean 0.35 / max 3.44
躯干相对 base                 0.04 deg     ← rot6d 往返精度内
躯干关节相对 latest           9.64 deg mean / 19.70 max
腿部（IK 重解）相对 latest    3.02 deg mean /  9.88 max
非躯干非腿关节相对 latest     0.04 deg
ankle error 0.000 mm | bone error 0.0000 mm | pelvis drop 0.0 mm
关节位移：肩 41.5 / 39.0 mm，脊柱 7.4 mm，髋 9.1 / 7.6 mm，踝 0.0 mm
```

肩部 40 mm 级别的位移就是上游说的 hip/shoulder swing：base 的躯干摆动更接近真人，
脚踝由 IK 钉住不动，骨骼长度不变。运行成本 0.29 秒 / 16 帧（CPU 上的 FK + IK）。

用同一个 `FlowHMR Model Loader` 选择 `flowhmr_base.ckpt` 即可（默认 `device: auto`）；和 latest 同时常驻约 1.9 GB
显存（bf16 各 0.94 GB），8 GB 卡在 SAM 3D 卸载之后跑没有压力。`SMPL-H Body Loader` 选 cpu
也不会出错——`to_smplh` 和 `compose_torso` 都把体型相关的计算留在 body 自己的设备上。

### 4.5 手指精修（HaMeR）

`FlowHMR Hand Refine (HaMeR)` 用 HaMeR 的手部头替换 30 个手指关节的局部旋转。

做法照上游：拿 `SAM 3D Body Tokens` 输出的 `hand_boxes`（每帧左右手各一个框）→ 按
`cfg.MODEL.BBOX_SHAPE` 做长宽比校正的仿射裁切（左手镜像）→ backbone 吃掉 32 px 边框后
只剩 192×192 → 头部输出 15×3×3 → 回写 `rot6d` 的第 23–37 / 38–52 号关节。
**手腕和整条身体轨迹都不动**。

后处理与上游一致：stride > 1 时按可见区间做 slerp 插值，然后对四元数做高斯平滑，
并保证 q 与 -q 不互相抵消。

实测（官方示例 16 帧，每帧两只手）：

```
crops 32 | valid L 16 R 16 | joints written 32
body joint move  0.0000 mm   ← 身体完全没动
finger joint move  mean 6.97 mm / max 24.33 mm
精修耗时 18.3s（含 6.5s 建模），稳态约 12s / 32 只手
HaMeR 常驻显存 2.75 GB
```

**注意显存编排**：SAM 3D（~4 GB）和 HaMeR（2.75 GB）同时留在 8 GB 卡上会紧张。顺序上
先跑 `SAM 3D Body Tokens`（它顺带输出 `hand_boxes`），把 SAM 3D 卸载掉，再让 HaMeR 上卡。

#### 4.5.1 手指滤波与限位

`Motion Filter` 多了一个可选输入 `finger_sigma_seconds`：关节 22–51 单独用这一档 sigma，
-1 跟随身体值、0 不滤波。默认 -1，和以前的输出一致。

`Motion Finger Limits` 把每个手指关节的总旋转角夹到上限：四指 MCP/PIP/DIP
100/120/100°，拇指 CMC/MCP/IP 70/80/90°；只改 22–51，`strength` 做球面混合。这是
挡住单帧翻转这类粗错的宽松上限，不是逐轴解剖限位。

推荐顺序：

```
HaMeR → Motion Finger Limits → Motion Filter(finger_sigma 0.04–0.06 s)
```

先精修、再限位、最后轻滤波。顺序反过来的话，滤波在手指上做的事会被 HaMeR 整个覆盖。

### 4.6 接触修正、贴地与度量

这一节对应与上游逐行比对后补上的三块：**脚下踩点**、**脚掌贴地**、**可复现的度量**。
三块都写成了独立节点，可以只接其中一条；下面的数字都是本机实测（真实 ROSE 素材 48 帧、
真 SMPL-H、CPU）。

#### 4.6.1 相关节点

| 节点 | 做什么 | 关键输入 |
| --- | --- | --- |
| `Motion Foot Contact IK` | 接触规划 → 根轨迹去滑 → 闭式两骨腿 IK 把踝拉回踩点 | `release` 0.65、`strength` 1.0、`plant`、`fix_skate`、`floor_mode` auto/fixed、`pelvis_drop` ±0.25、`max_knee_flex` 160 |
| `Motion Sole Level` | 支撑脚脚掌贴平（只校 pitch/roll），带「接触掩码不变」回退 | `strength` 0.6、`max_residual_deg` 6、`guard` |
| `FlowHMR Motion Metrics` | 脚滑 / 穿地 / 浮空 / 抖动 / 身体倾角 / 骨长误差 / 2D 重投影 IoU，可与参考片对比出 delta | `reference`（可选）、`floor_mode` auto/fixed/motion、`camera`/`intrinsics`/`segments`/`person`/`boxes`（可选，接上才算重投影） |

`Motion Foot Contact IK` 的口径和上游 RGBMocap 一致：**改踝的世界目标再解 IK**，不是清速度。
接触判定是「预测 `foot_contacts` + 几何三联门槛（水平速度 < 0.7 m/s、竖直 < 0.8 m/s、
同脚高差 < 0.12 m）+ 离地 < 0.10 m」。最后这条是关键：真实 FlowHMR 的四通道接触几乎恒为 1.0
（实测均值 1.016 / 0.974 / 1.038 / 1.051），只靠阈值会把整段判成接触，把悬空的脚也钉住。

#### 4.6.2 推荐链路（顺序有理由）

```
… → FlowHMR Decode Latent → Motion Foot Contact IK → Motion Sole Level → Motion Finger Limits
  → Motion Filter → Motion Floor Align(mode=series) → Export
```

- **Contact IK 在 Sole Level 之前**：贴地要在脚已经被钉在正确位置之后再调朝向。
- **Filter 在 Floor Align 之前**：滤波跑在落地之后，等于把刚建立好的地面又抹掉一层——
  同一份 stage3 只换顺序：穿地 0 → **0.44 cm**、根加速度 1.93 → **2.15 m/s³**，
  jitter 18.7 → 18.6（换回来的是 0），脚滑两边都是 0.333。
- **Floor Align 放最后**：它同时负责 Sole Level 贴平时抬起来的足底（实测 12° 抬 42 mm；
  真实素材 4.7° 抬 8.7 mm）和滤波留下的残余，一步收口；后面不要再挂滤波类节点。

#### 4.6.3 实测（ROSE 48 帧，全部为 `floor_mode=fixed 0.0` 口径）

| 指标 | 输入 | + Contact IK | + Sole Level |
| --- | --- | --- | --- |
| 脚滑 p95（cm） | 0.974 | **0.105** | 0.144 |
| 穿地 max（cm） | 0.021 | 0.016 | 0.426 |
| 浮空中位（cm） | 0.13 | 0.69 | 0.20 |
| 身体倾角中位（deg） | 1.90 | 1.90 | 1.90 |
| 骨长误差 max（mm） | 1.9e-4 | 1.9e-4 | 1.9e-4 |
| 根加速度 / 行程 | 0.592 / 0.087 m | 0.592 / 0.087 m | 0.592 / 0.087 m |
| 足底法线与竖直（deg, p50） | 8.60 | 8.60 | **3.44**（strength 1.0 时 0.16） |

脚滑由节点的行内报表看更直接：0.829 → 0.004 cm（只统计它自己判定的踩点区间），
踝误差 50.9 → 0.8 mm（p95），骨长误差 0 mm，非腿关节逐位不变。
Sole Level 全程不改 `trans`，踝世界位置变化 0.000000 mm，手指与 `trans` 逐位不变。

`Motion Foot Contact IK` 在 CPU 上 48 帧 0.02 s、480 帧 0.09 s，可以常开。

`fix_skate` **默认关闭**，这是实测结论而不是保守：踩点 IK 本身就把滑移消掉了（开与不开 slip 都是
0.105 cm），而打开它会跟着重心摆动去改根，站姿片段代价是根加速度 +22~31%、水平位移 3 cm。
只有当整片存在**整体平移漂移**时才值得开（合成 12 cm 漂移用例：slip 0.200 → 0.000 cm、行程 0.118 → 0.003 m）。
上限固定 12 cm（与上游 `anchor_drift` 同一个物理上界），超过的部分只能靠腿与 `pelvis_drop` 兜。

#### 4.6.4 ground 成为一等产物 + 离线迭代（本版契约）

三套地面口径已合成一套：`Motion Foot Contact IK` 解完之后，用**贴地脚的最低蒙皮顶点**
（蒙皮权重 > 0.5 的足部顶点）逐帧取最低值，走上游那套「慢样本 0.2 分位 → 3 帧邻域 → TV 去噪」，
写进 `motion["ground"]`（`(B,T)`，米），并从 `ground` 输出口吐出来供曲线/报表用。

| 改动 | 契约 | 实测（ROSE 48 帧，sole 0.6 之后） |
| --- | --- | --- |
| `Motion Floor Align` 加 `mode` | `median`（现状）/ `min`（整段最低点贴地）/ `series`（吃 `motion["ground"]` 逐帧贴地）；追加 `report` 输出 | 见下表（两种口径）；series 逐帧最低点与 ground 误差 **0.000 mm** |
| `Motion Metrics` 加 `floor_mode=motion` | 用 `motion["ground"]` 当逐帧地面，而不是全片常平面 | 只有 `series` 在逐帧口径下也是 0（见下表） |
| `Motion Filter` 加 `protect_contact`（默认 true） | 踩地那一侧的**下体链 + 根**权重压 0，只滤摆动段/上身；追加 `report` 输出 | sigma 0.12 s：抖动 52.1 → **17.3**，脚滑 0.333 不变（不保护时 4.9 但脚滑 1.20） |
| `Motion Metrics` 重投影 | 用相机 K/R 把网格投回原帧，与 SAM 2.1 掩码算 IoU；无掩码退化到框 IoU。新增输出 `reprojection_iou` / `reprojection_series` | 中位 **0.470**、p5 0.447；同段身体放大 9% → 0.389（−0.082） |
| `Load Motion NPZ` | `Export SMPL-H NPZ` 的逆；读 `poses/betas/trans/Rh/fps/joint_names/foot_contacts/gender/body_reference`，并优先用导出时一并写下的原始 `rot6d`；接上 `body` 才比对变体 | `load(export(X))` 与 X 逐位一致（rot6d/trans/shapes/foot_contacts/ground max abs diff **0.0**） |
| `FlowHMR Scale To IoU`（新） | 用 0.9–1.1 粗扫 + 三分细化找「轮廓最贴掩码」的身体尺度，一次出 `scale`/`iou`/`motion`；`ground` 原样保留（地板不随身体动），下一个节点直接接 `Floor Align(series)` | 本段最优 **0.950**（1.495 → 1.421 m）、IoU 0.484；接 series 后 shift −5.9 cm、穿地 0 |
| `Motion Transform` 加 `scale_body` | `scale` 只缩根轨迹，`scale_body` 解一个 shape 向量把身体缩到目标高度（需要 `body`，`ground` 保留）；追加 `report` 输出 | 高度比 0.91 / 1.09 精确到 1e-4（1.495 → 1.360 / 1.629 m），IoU 0.485 / 0.471 / 0.409（配合 Floor Align 再落地） |

同一份 IK+Sole 输出，只换最后一步 Floor 的模式（cm）：

| 最后一步 | fixed 0.0：穿地 / 浮空 | floor_mode=motion：穿地 / 浮空 |
| --- | --- | --- |
| `min` | 0.000 / 1.950 | 0.471 / 1.670 |
| `median`（现状） | 1.949 / −0.001 | 2.420 / −0.281 |
| `series` | 0.039 / 0.247 | **0.000 / 0.000** |

**口径规则**：`min` / `median` 是「一个常数位移」，只能保证相对某个固定平面不穿地；
**逐帧不穿地只有 `series` 做得到**（它就是按 `ground[t]` 逐帧贴的）。所以：
看到 `min` 的穿地 0 时，那是 `fixed` 口径；换成 `floor_mode=motion` 会读到 `ground` 在整段里比
「一个常数平面」多出来的那部分（本段 0.47 cm）。报口径时请连 `floor_mode` 一起写。

`ground` 的口径：它是「场景地板」，不是「脚的位置」——`Floor Align` 只移动身体不动它，`scale_body` 改身体也保留它，
所以重设尺寸或浮空的片段接 `Floor Align(series)` 会被拉回原地面（本例 −5.9 cm），而不会跟着脚一起飘。

`ground` 是 `motion` 字典里的键，不是独立连线：`Motion Metrics(floor_mode=motion)` 与 `Motion Sole Level` 直接读它，
缺键时报 `motion is missing ground:` 并给出两条出路（先接 `Motion Foot Contact IK`，或把 `floor_mode` 改成 `fixed`），
`rot6d` / `shapes` / `trans` 缺失同理报键名与产出它的节点。`Motion Concat` 只沿用 `motion_a` 的键——b 单独带的 `ground` 会丢，
只有 a 带时它也不会跟着变长——这两种情况它往控制台打一行提示，拼接后要 `floor_mode=motion` 得重接一次 `Motion Foot Contact IK`。

重投影把身体放在「人体像素高度 × 1.70 m 参考身高」推算的景深上，只做平移对齐、不做缩放对齐——
一旦缩放到贴合包围盒，被测的尺度就被抵消了。所以 IoU 随 betas 单调变化，可以横向比。

比较不同阶段时注意：`floor_mode=auto` 的地面取「逐帧脚部最低值的 5% 分位」，脚形一变地面就跟着变，
所以跨阶段比较请先把片段归零再用 `floor_mode=fixed`，否则 `penetration` 的 delta 会混进地面本身的移动。

#### 4.6.5 全长实测（ROSE `shot19a`，274 帧 1080×1920）

从视频到导出跑完整条链路：YOLOX → SAM 3D token → Static Camera → MMDiT 20 步 → 解码 → 三个后处理节点。

| 阶段 | 耗时 |
| --- | --- |
| 检测（274 帧） | 6.3 s、峰值显存 1.12 GB（分批修正之前 ~4.7 min、峰值 9.9 GB） |
| SAM 3D token | 162.9 s（0.59 s/帧） |
| 模型载入 | 约 25 s |
| 20 步采样 | 2.0 s |
| 三个后处理 | 0.7 s |

| 指标 | 输入 | + Contact IK + Sole Level + 归零 |
| --- | --- | --- |
| 脚滑 p95（cm） | 0.222 | **0.072（−68%）** |
| 浮空中位（cm） | 0.352 | 0.000 |
| 穿地 max（cm） | 0.126 | 1.010 |
| jitter | 11.4 | 11.0 |
| 身体倾角中位（deg） | 5.07 | 5.07 |
| 骨长误差 max（mm） | 1.7e-4 | 1.7e-4 |

- 接触 IK：踩点 274/274 帧、段 L1 R1、踝误差 **29.7 / 42.5 mm → 4.5 / 5.5 mm**、骨长误差 0。
- 贴地：100% 帧被校正、0 回退，足底法线 6.68° → 3.06°。
- 全长片段里曾有 **102 个脚帧超出腿长**（纯站姿片段碰不到这个边界）。`pelvis_drop` 默认已改为 **0.05**：
  102 → 0，踝误差 4.5 → 2.05 mm，代价是最大骨盆下沉 **3.3 mm**。设 0 可以完全关掉这个补偿。

两个读数值得记一笔：

- 前 96 帧的倾角是 12.0°，全长 274 帧的中位只有 **5.07°**——说明那个 12° 是那一段的姿势（侧倾摆姿），
  不是系统性的竖直偏置。这类无 GT 指标就该这样用：看 delta 与离群段，不看单帧绝对值。
- 穿地 max 从 0.126 升到 1.010 cm：`Motion Floor Align` 用的是「逐帧最低点的中位数」当地面，
  比它更低的摆动帧自然留 1 cm 以内的下探。要更保守就把 `target_height` 设成 -0.01，或改用 `samples=0` 让估计更稳。

### 4.7 导出与骨骼名映射

#### 4.7.1 四种格式

| 格式 | 内容 | 有损？ |
| --- | --- | --- |
| NPZ | `poses (T,52,3)`、`betas`、`trans`、`Rh`、`mocap_framerate`、`num_frames`、`gender`、`body_reference` + `foot_contacts`、`local_joints_positions`、`smooth_root_pos`、`pelvis_world` | 否 |
| JSON | 同上参数 + 关节世界坐标 | 否 |
| CSV | 只有关节世界坐标 | 是（丢掉旋转） |
| GLB | 6890 顶点蒙皮网格 + 52 骨骼 + 旋转/根位移曲线（`betas` 已烘进网格，不可再调） | 基本无 |

坐标约定与上游一致：导出前把根节点绕 Y 转 180°（模型原生是 +X 左、+Y 上、+Z 前），
`trans` 的 x/z 取反、y 不变。这样插件写出的 npz 直接喂上游的 `convert_npz_to_fbx` 不会转身。

GLB 带蒙皮（`POSITION`/`JOINTS_0`/`WEIGHTS_0`/`inverseBindMatrices` + `skins`）。
这不是锦上添花：glTF 只把**被 skin 引用**的节点当作骨骼，纯骨架的 GLB 在 Blender 里会变成
52 个 Empty，连重定向的入口都没有。

坐标处理分两条路，都自洽：

- **NPZ/JSON/CSV** 用上游的约定——根旋转与 Y180 复合、`trans` 转过去，文件能和桌面版互换。
- **GLB** 用共轭 `Y R Yᵀ`，因为网格与静置骨架也被转过了；这样才能保证 `Y·(LBS 结果)` 与
  「旋转后网格的 LBS」逐点相等。实测与 `SMPLBody.vertices` 的差：mean 2.2 mm、max 11.8 mm
  （每顶点只保留 4 个骨骼影响造成的截断）。

#### 4.7.2 骨骼名映射（重定向）

SMPL-H 的 `left_shoulder` / `left_index1` 对 Mixamo、Rigify、VRM 的骨架没有任何含义。
`Export Skinned GLB` 的 `rig` 输入只改**骨骼名**，骨架拓扑、蒙皮权重、动画通道一律不动：

| `rig` | 例子 |
| --- | --- |
| `smplh`（默认） | `pelvis` `left_shoulder` `left_index1` |
| `mixamo` | `mixamorig:Hips` `mixamorig:LeftArm` `mixamorig:LeftHandIndex1` |
| `rigify` | `spine` `upper_arm.L` `f_index.01.L` |
| `vrm` | `hips` `leftUpperArm` `leftIndexProximal` |

手指按 SMPL-H 的 15 骨（index/middle/pinky/ring/thumb × 3）逐级映射；VRM 的拇指用
`Metacarpal/Proximal/Distal`，其余用 `Proximal/Intermediate/Distal`。表里没有的骨回退成
SMPL-H 名，绝不丢骨。`FlowHMR Rig Bone Map` 节点把整张表打出来，`only_renamed` 关掉连
`neck`/`head` 这种同名映射也列。

**静置姿态是 T-pose**（shoulder y 0.226 / wrist 0.221，手臂水平）。Mixamo 与 VRM 也是 T-pose，
直接对；Rigify 的 metarig 是 A-pose，靠约束的 rest 补偿即可。

Blender 5.3 实测（`rig=rigify` 的导出 → Rigify `armature_human_metarig_add()` 目标，
每根同名骨加一个世界空间 `Copy Rotation`）：

```
同名匹配     52 / 52（missing 0）
重定向误差   frame 0 / 8 / 15：max 0.000°  mean 0.000°
```

也就是说名字对上之后，**不需要手工翻轴、不需要改静置姿态**，世界空间约束一次到位。
四个 profile 的 GLB 都能在 Blender 里导入成 Armature(52) + SkinnedMesh(6890 顶点、52 顶点组、
Armature 修改器)，`asset.extras.rig` 里记着用的是哪套命名。

### 4.8 离线迭代与 token 复用

- `examples/workflow_vnext_api.json`：vNext 全链（Finger Limits → Filter → Floor Align `mode=series` → 导出）。
- `examples/workflow_offline_vnext_api.json`：纯离线迭代（Load Motion NPZ → IK/Sole → Filter →
  Floor Align series → Export → 再读回度量），不碰视频也不再跑模型。
- 想把 SAM 3D 从重复跑图里彻底拿掉，用 `FlowHMR Export Tokens` / `Load Tokens` /
  `Token Cache`，机制见 9.1。

`rot6d` 是必需的：axis-angle 存不下网络输出的非正交 6D，读回来要重新正交化，
逐帧的差别在脚滑上是 5 倍量级（实测 0.333 → 1.69 cm）。`poses` 仍然写，AMASS/桌面端照旧能读。

## 5 显存与运行效率

### 5.1 显存策略

8 GB 卡（RTX 4060 Laptop 实测）：

| 组件 | 精度 | 显存 |
| --- | --- | --- |
| FlowHMR MMDiT | `bfloat16` | 0.94 GB（权重）／**0.95 GB 峰值**（含 20 步采样激活） |
| SAM 3D Body | fp32 | 3.54 GB |

1. **Model Loader 里 `precision` 选 `bfloat16`**，20 步采样 1.9 秒、峰值 0.95 GB。
2. 两者同时挂卡会到 4.5 GB 左右，8 GB 卡能跑但要给 ComfyUI 自己留余量；稳妥做法是
   `offload_after` 打开，SAM 3D 提取完 token 后把 MMDiT 权重留在系统内存。
3. `FlowHMR Unload Models` 放流程末尾，显式释放缓存。
4. 序列长度受 `max_frame` 限制（官方配置 360 帧 = 30 fps 下 12 秒）。更长的片先切段。

实测参考：960×540 的 8 帧，SAM 3D token 提取约 78 秒（首帧含预热），MMDiT 采样 1.9 秒。

### 5.2 SAM 3D Body 的批处理边界

早期在这块 4060 Laptop 上量到 batch 越大越慢：

| batch | 单次耗时 | 每帧耗时 |
| --- | --- | --- |
| 1 | 0.115 s | **0.115 s** |
| 2 | 2.391 s | 1.196 s |
| 4 | 7.977 s | 1.994 s |
| 8 | 13.224 s | 1.653 s |

后来在显存空闲时复测，单人 0.216 s、双人 0.300 s，表里 10 倍的退化没有再现——当时的数字
很可能受其他模型占着显存影响。现在 token 提取按小批执行：身体 2 帧一批，左右手合成 2 人一批
（`extract_tokens` 的 `_merge_people`）。

在 1080×1920 的 12 帧上：合并前 0.845 s/帧，双手合并后 0.670，身体也按 2 帧合并后
**0.600 s/帧**（-29%）。左右手 token 与逐帧路径的余弦相似度 ≥ 0.9966，差值来自 bf16
归约顺序和亚像素级手框漂移（同一段代码连跑两次也有同量级抖动）。

### 5.3 hand_stride

手部两趟占 token 提取的 65%。按上游的 `sam_hand_stride` 设计，可以每 N 帧才跑一次
两个手部解码器，中间帧线性插值：

| hand_stride | 8 帧耗时 | 相对逐帧的 token 偏差 |
| --- | --- | --- |
| 1 | 11.9 s | 0 |
| 2 | 6.3 s | 0.78 |
| 4 | 5.5 s | 2.56 |

默认 1（质量优先）。长片想要速度用 2；4 会明显损失手指细节。

### 5.4 16 帧全链路实测

| 阶段 | 耗时 |
| --- | --- |
| YOLOX 检测（16 帧） | 0.71 s |
| SAM 3D token（16 帧, stride 2） | 14.75 s |
| VGGT 相机（16 帧） | 17.64 s（含冷启动加载） |
| FlowHMR 20 步采样 | 1.55 s |
| 解码 + 后处理 | 0.05 s |
| 一次性模型加载 | 25 s（SAM3D 19.9 + FlowHMR 5.2） |

稳定态约 **2.2 s/帧**，优化前约 10 s/帧。表里的 token 阶段是手部合并前的数据；
合并后 12 帧 1080×1920、stride 1 实测 **0.670 s/帧**。

## 6 检测器一致性

`yolox_l.pth` 按官方 SHA-256 校验通过，重新实现的网络与官方 YOLOX 参考实现
**逐层逐位一致**（stem / dark2–dark5 / pan2 / p1 / p0 / head 输出 diff 全部 0.000000，
参数量 54,208,895）。对齐过程中修掉的三处差异：

| 位置 | 正确做法 | 我最初的错误 |
| --- | --- | --- |
| `CSPLayer.forward` | 瓶颈堆跑在 `conv1` 分支，`conv2` 做旁路 | 两个分支接反了 |
| `BatchNorm2d` | `eps=1e-3, momentum=0.03` | 用了 torch 默认 `1e-5/0.1` |
| 输入预处理 | 原始 `0..255`、BGR、`legacy=False`，不做 ImageNet 归一化 | 除以了 255 并减均值除方差 |

实测（官方示例视频 1920×1080）：两个人 obj 0.995 / 0.994、person 0.946 / 0.943，
节点层输出框紧贴人物。`YOLOX-L Loader` 的 `bn_mode` 默认 `running`；`batch` 只在
遇到 BN 统计与权重不配套的第三方权重时才需要。

**跨帧身份**：单人用 `Person Tracker (ByteTrack)`（见 4.2），两人重叠再上
`SAM 2.1 Person Segment` + `SAM 2.1 Body Boxes`（见 4.3）。

## 7 已知限制

### 7.1 未移植的上游功能

- **FBX / VMD / VRMA 导出** —— 上游的 FBX 走 `fbxsdkpy`（缺它就只落 npz，上游自己也这么降级），
  VMD 要 MMD 骨骼语义与 IK 解算。它们只是容器，不产生新信息；真正剩下的活是重定向映射
  （SMPL-H 是 T-pose、52 骨、无 twist 骨、3 段手指，Mixamo / Rigify / VRM 的命名和骨骼数都不同）。
  这一步在 Blender 侧用约束或 Auto-Rig Pro 完成，插件能帮的是把骨骼名映射成 humanoid 命名（见 4.7.2）。
- **RGBMocap 的完整轨迹修正** —— 上游 `--postprocess` 的骨干是 vendored 的 `RGBMocapCorrection`（Python 规划层）
  加 `KimodoMotionCorrection`（C++ 解剖解算器）。我们移植了其中的**闭式两骨腿 IK、逐帧地面、固定锚点踩点、
  脚掌贴地**；没移植**时间域 root 最小二乘、rolling anchor 积分、multi-level 接触、hand lock**，因为后四者
  要么依赖那个原生库，要么收益递减。
- **GeoCalib 重力反求**、**多镜头拼接**、**人物重定向到 VRM/PMX**（多镜头相关组件只在多机位/多镜头时才有输入）。
- **人物重定向到自定义角色** —— 上游那套 VRM/PMX 骨架映射在 `tools/web/static/js`，属于前端资产。

### 7.2 已知不采用的做法

注意力后端固定在 PyTorch 自己选的路径上：强制 SDPA 子后端（flash / efficient / math / cudnn）都比默认慢，
backbone 换 fp16 也慢于 bf16；`torch.compile` 与 CUDA Graph 在本机 torch 2.9.1 + cu130 上直接失败
（`InductorError: 'KernelMetadata' object has no attribute 'cluster_dims'`、
`cudaErrorStreamCaptureInvalidated`），要等 torch 版本对齐才能再试。MMDiT 单步 50 ms、20 步 1.0 s，
即使拿走一半也只省 0.5 秒，不是当前瓶颈。

### 7.3 硬件、显存与序列长度

- SAM 3D Body（fp32 约 3.5 GB）与 HaMeR（2.75 GB）不要同时留在 8 GB 卡上：先出 token 再卸 SAM 3D（见 4.5）。
- VGGT-Omega 权重 4.26 GB，`compact` 打开时峰值 2.68 GB；固定机位用 `Static Camera` 即可完全省掉它。
- 一次进 VGGT 的帧数上限 64，显存不足按 48/32/16 降级并在 `report` 里说明。
- 序列长度受 `max_frame` 限制（官方配置 360 帧 = 30 fps 下 12 秒），更长的片先切段。
- token 维度固定 3072（body 1024 + 左手 1024 + 右手 1024，`sam3d_adapter.FEATURE_DIM`），MMDiT 不接受别的宽度。

## 8 排错

| 现象 | 处理 |
| --- | --- |
| 下拉框里没有 checkpoint | 文件不在 `models/flowhmr/`；跑 `FlowHMR Model Paths` 看它找到的目录 |
| `Checkpoint geometry does not match the config` | ckpt 与 config.yml 不配套，删掉 ckpt 同名目录里的 config.yml 让插件用内置配置 |
| `sam3d_source` 报找不到 `sam_3d_body` | 指向包含 `sam_3d_body/` 的目录，即 `third_party/sam-3d-body`；留空则用自带副本 |
| 动作能出但没有位移 | 检查是否漏接 `FlowHMR Decode Latent`（`trans` 在这一步才生成） |
| token 维度不是 3072 | 本插件的新 token 恒为 3072；报了别的值说明喂进来的是旧 npz 或别处的缓存，换回 `SAM 3D Body Tokens` / `FlowHMR Load Tokens` 的产物 |
| 检测框在两个人之间跳 | 接 `Person Tracker (ByteTrack)`；两人重叠时用 `SAM 2.1 Person Segment` + `SAM 2.1 Body Boxes` |
| `SAM 2.1 Body Boxes` 报 never reached a reliable full-body frame | 换 `anchor_frame`（别选重叠帧），或确认这段镜头里那人真的露过全身 |
| 导出 npz 在别的软件里背对镜头 | 插件已按上游约定绕 Y 转 180°；若目标软件仍相反，说明它用的是另一套前向轴 |

## 9 实现说明

### 9.1 token 落盘复用（把 SAM 3D 从重复跑图里拿掉）

SAM 3D Body **没有 dtype 量化的余地**：ckpt 自己就是混合精度（840.6M bf16 backbone +
444.3M fp32 MHR + 434K int64 索引），MHR 是 TorchScript 且内部用 `sparse_coo_tensor` + `matmul`，
`autocast` 直接抛 `NotImplementedError`，整模型 `.to(bf16/fp16)` 会因为 `patch_embed` 输入 float、
权重 bf16 而崩。权重 3.51 GB、峰值 3.68 GB，而激活只有 0.17 GB——省显存只能省权重，省时间只能不跑。

它交给 MMDiT 的东西只有两样：`(T, 3072)` 的 token 和 `(T, 2, 4)` 的手框。48 帧合计 579 KB。
所以「不再跑 SAM 3D」这件事等于把这两个张量落到磁盘。

| 节点 | 输入 | 输出 | 说明 |
| --- | --- | --- | --- |
| `FlowHMR Export Tokens` | `tokens`、`hand_boxes`、`filename`（`tokens`）、`index`（0）、`fps`（30.0，可选） | `path` | 写 `output/flowhmr_tokens/*.npz`，键为 `tokens / hand_boxes / frames / fps / source / created`；先写临时文件再改名，被杀不会留半个文件 |
| `FlowHMR Load Tokens` | `filename`（`tokens.npz`）、`index`（0） | `tokens`、`hand_boxes`、`report` | 与 `SAM 3D Body Tokens` 的两个出口一一对应，可直接替掉那个节点接 `Assemble FlowHMR Feature` 与 `Hand Refine` |
| `FlowHMR Token Cache` | `image`、`boxes`、`hand_stride`（1）、`cache_key`（空）、`sam3d`（可选）、`intrinsics`（可选） | `tokens`、`hand_boxes`、`report` | 命中直接吐 token 并在 `report` 里写 `cache hit`；未命中才跑 SAM 3D 并落盘 |

缓存键 = `blake2b(首帧+中帧+末帧像素, boxes, intrinsics, ckpt 路径+字节数, hand_stride, cache_key)`，
落在 `output/flowhmr_tokens/<key>.npz`。同一段素材重跑落在同一个键上（重启也不变），
任何会改变数值的输入都会改变键——所以「命中」就等于「这次算出来也会是这些数」。

`sam3d` **可以不接**：不接时 SAM 3D Body Loader 不会被执行，命中路径的显存只剩 MMDiT 0.94 GB 加 HaMeR。
未命中且没接模型时它报错并给出要找的键与路径，不会静默算一半。

实测（ROSE 素材 48 帧 540×960，RTX 4060 Laptop 8 GB，本机）：

| 跑法 | 耗时 | 峰值显存 | tokens |
| --- | --- | --- | --- |
| 冷跑（SAM 3D + 全链 + 度量） | 44.3 s | 7.6 GB | 基准 |
| 新 graph：`Load Tokens` + 同一条后处理链 | 10.7 s | 见下 | max abs diff = 0 |
| `Token Cache` 命中（`sam3d` 不接） | 见下 | 见下 | max abs diff = 0 |

两段新的对齐检查是**逐位**的：`Export Tokens` 写出的 npz 与缓存命中的 npz 除 `created` 时间戳外
全部 max abs diff = 0；用载入 token 走完整链导出的 SMPL-H npz 与直接跑的 13 个键全部逐位相同。

### 9.2 源码树随插件分发

适配器不 vendor 第三方代码，而是按路径加载一棵源码树：`flowhmr_core/source_import.py` 从包的
`__init__.py` 直接建模块，不再往 `sys.path` 里 `insert`，所以三棵树互不遮蔽、进程里也不再残留路径。
那棵树现在就在插件里，只保留推理真正读到的文件（下表逐棵树实测、不含 `__pycache__`）：

```
custom_nodes/ysc-flowhmr/third_party/   合计 1,864,351 B = 1.78 MiB
├── sam-3d-body/         388,906 B  0.37 MiB  ← sam3d_source 留空时用这个
├── dinov3/            1,151,020 B  1.10 MiB  ← sam_3d_body 内部的 torch.hub 按相对路径找它，必须是同级目录
├── hamer_inference/      44,252 B  0.04 MiB  ← hamer_source
├── vggt-omega/          123,492 B  0.12 MiB  ← vggt_source
└── geocalib_inference/  156,681 B  0.15 MiB
```

取证：`git ls-files -z third_party | xargs -0 stat -c %s | awk '{s+=$1} END {print s}'` 求和，
388,906 + 1,151,020 + 44,252 + 123,492 + 156,681 = 1,864,351 B，与 `git ls-files third_party`
里跟踪文件的总长一致。`__pycache__` 由 import 生成、在 `.gitignore` 里，所以不算。
训练、评测、notebook、demo 与数据集清单已经删掉（7.53 MiB → 1.78 MiB）：删了哪些、为什么
`dinov3/` 整棵保留，写在 [`third_party/README.md`](third_party/README.md)。

解析顺序（`flowhmr_core/sources.py`）：

1. 输入里写了路径，且那个目录下真有对应的包 → 用它（`given`）；
2. 否则插件自带的 `third_party/<名字>`（`plugin`）；
3. 否则 `FLOWHMR_LEGACY_ROOT` 指向的旧 FlowHMR 检出下的 `third_party/<名字>`（`legacy`）；
   没设这个环境变量时这一步不存在；
4. 都没有 → 报错文案直接给出自带路径与包名，让你知道该往哪放。

所以留空能跑；旧工作流里写死的绝对路径只要目录还在也能跑；把那个目录整个删掉之后
同一份工作流照样能跑（第 1 步落空后走第 2 步）。

`FlowHMR Model Paths` 的报表最上面有一块 `source trees`：**留空时**每个源码树落到哪个路径、
来源是 `plugin`/`legacy`/`missing`，以及 `FLOWHMR_LEGACY_ROOT` 下的旧树还在不在
（没设变量时 `legacy` 列为空、来源不会是 `legacy`）。
图里写死的路径不在这块里——它在图上看得见。

### 9.3 相机链的口径修正

| 项 | 原来 | 现在（与上游一致） |
| --- | --- | --- |
| `camera_R` 编码 | 绝对旋转拉平 9 维 | `R_t · R_0ᵀ`（相对首帧），首帧恒为单位阵 |
| 默认内参 | `f = max(H, W)` | `f = √(H² + W²)`；1080×1920 从 1920 变 2202.9 |
| VGGT 采样上限 | 32 帧 | 64 帧，显存不足按 48/32/16 降级并在 report 里说明 |

顺带修了一个会静默污染 SAM 3D 的 bug：`SAM3DFeatureExtract` 把 `(H, W, C)` 的帧当 `(H, W)` 取 `shape[-2:]`，
算出来的主点是 `cx=1.5 / cy=H/2`。现在走 CHW 视图。

另外两件事：

- `Camera To Feature` / `VGGT Camera Estimate` 多了 `report` 输出（追加在末尾，旧连线不受影响），
  会报无效帧数、实际采样档位、内参；无效旋转会被换成首帧旋转而不是把 NaN 喂给模型。
- 新增 `Static Camera Check (background motion)`：抠掉人物框后用 LK 跟踪背景角点，判断「声明固定其实在动」。
  ROSE 的 25 个镜头（三脚架棚拍）全部判 static，0 个误报；背景角点不足的近景返回 `insufficient` 而不是 moving。

### 9.4 旋钮变更（会影响已有工作流）

- `Motion Filter` 的 `sigma_seconds` 默认从 **0.12 s 降到 0.012 s**。上游的 `smoothing_frames` 单位是**帧**，
  默认 0.12 帧且 `radius=int(0.12*4+0.5)=0`——等于不滤。我们原来的 0.12 s 在 30 fps 下是 3.6 帧，重了 10 倍。
  想保留旧观感把值调回 0.12。
- `FlowHMR Motion Sampler` 多了 `solver`：`euler`（默认，与 ckpt 训练/验证一致）/`midpoint`/`heun`/`rk4`。
  多级求解器每步要 2~4 次前向，想试就把 `steps` 减半。注意 x1 参数化下最后一步的系数 `r=dt/(1-t)` 恰好等于 1，
  换 solver 会改变终值——先用 Metrics 对比再决定。
- 身份保护：`SAM 2.1 Person Segment` 现在会校验「两个 object 是否覆盖同一个人」
  （IoU > 0.7 且交集比 > 0.85 连续 3 帧即报错），而不再静默导出一段别人的动作。

## 10 许可与致谢

- 仓库内的许可：`LICENSE` 是上游 FlowHMR 的 Apache-2.0 全文，插件代码沿用这份许可
  （`Copyright (c) 2026 Yscgreedy`）。第三方来源、vendored 文件清单、权重授权说明都在
  [NOTICE.md](NOTICE.md)。
- `third_party/` 下每棵树保留自己的许可文件，随代码一起分发是那些许可明确允许的用法：

  | 树 | 许可 | 能否商用 |
  | --- | --- | --- |
  | `sam-3d-body/` | SAM License（Meta） | 可以，按该许可 |
  | `vggt-omega/` | FAIR Noncommercial Research License v1 | **只能非商用研究** |
  | `dinov3/` | DINOv3 License（Meta） | 可以，按该许可 |
  | `hamer_inference/` | MIT | 可以 |
  | `geocalib_inference/` | Apache-2.0 | 可以 |

- **整包的实际许可看最严的那一份**：只要 `third_party/vggt-omega/` 在，整包就是非商用研究用途，
  它的许可连"输出与结果"都禁止商用。删掉那个目录、把 `vggt_source` 指向你自己的检出即可解除，
  `FlowHMR Model Paths` 会告诉你每棵树落到了哪里。
- 权重同样不随插件分发，条款各自独立：FlowHMR 权重是 `license: other`，SAM 3D Body / DINOv3
  是 Meta 的门控模型，SMPL-H / MANO 需要注册下载，YOLOX-L 是 Megvii 的 Apache-2.0，
  HaMeR 与 SAM 2.1 各有自己的条款。凡是你发布的、包含 SMPL-H 衍生网格或动作的内容，都继承这些条款。
- 致谢：FlowHMR 作者（动作生成网络与桌面管线）、Meta AI（SAM 3D Body、DINOv3、SAM 2.1、VGGT-Omega）、
  Megvii（YOLOX）、HaMeR 作者（手部重建）。

## 11 版本与测试

版本只有一个来源：`version.py` 的 `__version__`，包级可见 `ysc_flowhmr.__version__`（在 `__all__` 里），
每个版本由 `CHANGELOG.md` 记录。要报版本就读这个字符串，不要再抄一份。

### 11.1 单元测试

不需要权重、不需要 GPU，fixtures 全在仓库里；但**要在 ComfyUI 安装里跑**。`tests/schema_view.py` 与
`test_schema_parity.py` 直接 import `comfy_api`（凡是 import `nodes/*` 的用例都要经过它），那是 ComfyUI 本体的包，
不随插件分发；`tests/comfy_stub.py` 按位置找它——插件在 `<ComfyUI>/custom_nodes/ysc-flowhmr`，往上两级就是
`<ComfyUI>/comfy_api`。不在这个位置时 `install()` 直接报错，并写出它找的是哪个路径，而不是留下十三行
`ModuleNotFoundError`。

    cd <ComfyUI>/custom_nodes/ysc-flowhmr
    python -m unittest discover -s tests

CI 就是这么搭的：`.github/workflows/ci.yml` 把 ComfyUI 浅克隆到 runner 的临时目录（固定到 0.46.0 那个提交），
把这个仓库 copy 进 `custom_nodes/ysc-flowhmr`，再在插件目录里跑上面那条命令。

**入口只认这一种写法。** 有的环境里 site-packages 另有一个 top-level 包 `tests`，
那时 `python -m unittest tests.test_motion_keys` 解析到的是它，跑出来是别人的用例；`discover -s tests`
把 `tests/` 自己放进 `sys.path`、按裸模块名导入，才落在本插件上。单文件调试仍然可以
`python tests/test_motion_keys.py`。

测试文件共用同一个 `folder_paths` 桩（`tests/comfy_stub.py`）：discover 把全部测试放进同一个进程，
而 `nodes/_support` 在导入时就把 `folder_paths` 绑定了，所以桩必须幂等、并且能替换更薄的桩。

### 11.2 一键验收门

按计划 §7 分成七组：

    python tests/gate.py --list      # 七组、各自要什么、lane 归属
    python tests/gate.py --all       # 一次跑全部
    python tests/gate.py --lane L-E  # 只跑一条 lane 的组

| 组 | 查什么 | 需要 |
|---|---|---|
| `schema` | `examples/*.json` 与节点 schema 一致 | 无 |
| `numerics` | golden 逐位（max abs diff = 0） | `tests/golden/` 与 `tests/make_golden.py --check` |
| `time` | 24/30/60 fps 的解析用例（时间量的口径） | `tests/test_metrics_analytic.py` |
| `export` | GLB 规范：POSITION 的 min/max 是数组、JOINTS_0 无符号、WEIGHTS_0 逐顶点和为 1、rig 骨骼数对齐 | SMPL-H body 模型 |
| `perf` | s/帧、峰值显存、RSS 与上一次跑同一段的比值 | CUDA，以及一次 16 帧基准跑写出的 `tests/perf/latest.json` |
| `robust` | worker seam 的 OOM / 取消 / 版本漂移用例 | `flowhmr_core/worker/` |
| `clean` | 没有 `*.part.npz` 半文件；整套测试在一个进程里干净 | 无 |

读法：每组一行，`[pass]` / `[skip]` / `[fail]`。`skip` 是这一组的素材还没到位（例如
`tests/perf/latest.json` 要一次 16 帧基准跑才有），不是失败，原因就印在同一行。
全部 pass 或 skip → 退出码 0；任一 fail → 1。

测试模块一律在**子进程**里跑（`sys.executable -m unittest discover`），不在门自己的进程里 import：
门要报的是"别人 checkout 下来跑一遍"的结果，而不是被门自己灌满的 `sys.modules`。
同理，门不为任何一组改写 `os.environ`——模型目录只在 `export` 探针取 body 的那一刻临时设、随即复原。

**性能只做前后对比，不做绝对阈值。** 2.2 s/帧这类数字是某台机器某一天的，换卡就失效；
`perf` 组每次把 s/帧、峰值显存（`torch.cuda.max_memory_allocated`）、峰值 RSS 追加到
`tests/perf_history.jsonl`（带时间、git rev、素材名、帧数、步数），再与上一条同素材记录比：
1.25x 以内正常，1.25–2x 只在行里打 `WARN`、退出码仍是 0，超过 2x 才算失败；第一次跑只写基线。

数字由 `python tests/perf_run.py` 产出（16 帧、20 步、bfloat16；跑之前先拿 GPU 锁，默认在系统临时目录下，`FLOWHMR_GPU_LOCK` 可改）：

    python tests/perf_run.py                  # 写 tests/perf/latest.json
    python tests/perf_run.py --frames 89      # 换素材长度，clip 名字要跟着换

链路是 FlowHMR 网络本身（加载 → 采样 → 解码到 SMPL-H），不含 YOLOX / SAM 3D / SAM 2.1：
那三个各自要一份权重，凑一起单次就超过 5 分钟。`latest.json` 里的 `chain` 与 `excluded`
写明量到哪一步；跑不起来时（没卡、没权重、显存不够、锁被占 10 分钟）原因写进 `error` 字段，
退出码仍是 0，门看到就 skip。

数值证据也只有两种：golden 逐位（`numerics`，`tests/make_golden.py --check`）与解析用例
（`time`，`tests/test_metrics_analytic.py`）。没有"与外部工具对齐"的组——那既没有可复算的真值，
也不该由门来假装。

`export` 组用一个 16 帧的静默姿态写一个 GLB 到临时目录再做规范检查，只需要 SMPL-H body 模型、
不碰权重；模型不在默认位置时用 `--models-root PATH` 或环境变量 `FLOWHMR_MODELS_ROOT` 指过去。

