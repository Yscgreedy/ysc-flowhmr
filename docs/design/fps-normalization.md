# 帧率规范化（FPS normalization）设计

> 决策 D-06 / lane F0 的设计交付。**本文只定方案，不含实现**：不新增节点签名以外的代码，不改任何 `.py`。
> 时间基契约的现行文本在 `docs/contracts/motion_schema.md` §Time base（"fps 是帧实际所在的速率，
> 不是模型训练速率"），度量的敏感度口径在 `docs/metrics.md` §10.1。本文是那条契约的落地设计。

## 结论摘要

1. **全链路只有一个时间自由变量**：一个 latent step 等于多少秒。今天它被硬编码成 1/30，只有两个地方写着：
   `nodes/motion.py:77` 的 `motion["fps"] = model.fps`，和 `flowhmr_core/motion_pipeline.py:255-256`
   里 `/ self.fps` 的位移积分。其余 11 处时间量直接读 `motion["fps"]`，所以**盖章点只有一个，积分点是唯一的旁路**。
   查过全仓没有任何一处读源视频帧率（无 `CAP_PROP_FPS`、无 `video_info`、无 `ffprobe`）——DP-FPS 成立。

2. **推荐方案 D（混合）**：模型前把 >30 fps 的素材抽到 30 并记 `effective_fps=30`；24–30 fps 的素材**原样**送模型、
   但把有效帧率标成真实值（不造帧）；导出按用户要求的帧率重采样；报告同时给 `source_fps` / `effective_fps` /
   `fps_basis` 三个字段。

3. **只修时间基（方案 A）值 1.0–1.5 人日，但它修不了两件事**：>30 fps 长片跑不进去（360 帧上限按帧算，
   60 fps 下只有 6.0 s），以及一批**按帧计数的常量**（`MIN_SEGMENT=2`、`MAX_GAP=3`、`FLOOR_WINDOW=15`）
   在 60 fps 下物理时长减半。D 是 4.5–5.5 人日。**最小可交付 M0（D 的抽帧支路 + 时间基）2.0 人日。**

4. **最大风险不是精度而是未知**：模型在非 30 fps 采样下的行为**没有任何实测**。D 把这个未知压到
   "24–30 fps 的 ≤25% 域外区间"，>30 的部分由构造正确（抽到 30 后模型看到的就是训练采样）。
   §6 的 M1 判据用两档素材在 1 次推理内就能把它测掉，建议先跑 M1 再决定是否保留 24 fps 分支。

5. **需要用户拍板的一个问题**：**24 fps 素材补不补帧到 30？**
   补（`fps_mode="strict"`）：单一时间域、下游常量语义不变，代价是每秒造 6 个重复帧，模型可能把 5:4 的节奏
   读成抖动；不补（`fps_mode="auto"`，推荐）：不造帧，接受 1.25× 的域外偏差并把有效帧率标成 24。
   两者都诚实，差别只在"伪造帧"和"域外"之间选哪个。

---

## 1 问题定义

### 1.0 今天的事实（代码证据）

| 事实 | 位置 | 后果 |
|---|---|---|
| 模型域是 30 fps，`max_frame=360` | `flowhmr_core/config.py:18-19`、`:46` | 360 帧 = 12.0 s，这是**训练时长**上界 |
| 结果被盖成模型帧率 | `nodes/motion.py:77` | 源帧率被丢弃，所有时间量按 30 解释 |
| 位移积分用模型帧率 | `flowhmr_core/motion_pipeline.py:255-256` | 每 step 的位移按 1/30 s 换算，与真实 dt 无关 |
| 时间量唯一入口是 `motion["fps"]` | 11 处读取，见 §5.3 | 改盖章点即可让下游全部跟随 |
| 阈值里有按帧计数、不乘 fps 的常量 | `contact.py:31,34,35` | 换采样率会改变接触判定的物理含义 |
| 帧预算按帧而非按秒 | `nodes/motion.py:44-47` | 60 fps 下可用时长减半 |
| `IMAGE` 张量不带 fps | `nodes/_support.py:90-96` | fps 必须与帧**并排**传递，图像里读不出来 |

### 1.1 三个错例（素材为实测）

底料：`shots/shot01_000.000-002.967.mp4`，89 帧 / 2.9667 s / 30 fps（ffprobe 实测，全 24 段素材都是 `30/1`）。
用它生成三档（命令见 §6.3，均已跑通）：

| 文件 | 帧数 | 真实时长 | ffprobe |
|---|---|---|---|
| `f24.mp4` | 71 | 2.9583 s | `24/1` |
| `f30.mp4`（原始） | 89 | 2.9667 s | `30/1` |
| `f60.mp4` | 178 | 2.9667 s | `60/1` |
| `vfr.mp4` | 65 | 2.9000 s | `r=30/1`，`avg=650/29 ≈ 22.41` |

**错例 A：60 fps 素材（f60.mp4，178 帧 / 2.967 s）**

| 维度 | 现在会发生什么 | 应为 | 偏差 |
|---|---|---|---|
| 播放速度 | `seconds = 178/30 = 5.933 s` | 2.967 s | **0.50×（慢一倍）** |
| 接触判定 | 几何门 `speed = 每帧位移 × fps`（`contact.py:67`），`SPEED_LIMIT=0.7` 被等效放大到 **1.4 m/s**；实测 1.0 与 1.2 m/s 的滑脚 **100% 判为着地**（正确帧率下 0%） | 0.7 m/s | 阈值 ×2，假着地 |
| 接触包络 | `_envelope` 窗口 `0.1*fps`=3 帧 = **50 ms**（应 100 ms）、σ `0.03*fps`=0.9 帧 = 15 ms（应 30 ms） | 100/30 ms | 平滑减半，残留滑移 |
| 度量 jitter | `(30/60)^3 = 0.125` | 1.0 | **低报 8×** |
| 度量 jerk / root_accel | `(30/60)^2 = 0.25` | 1.0 | 低报 4× |
| 度量 slip_p95 | 实测 1.6667 cm（同样的 1 m/s 滑移） | 3.3333 cm | **低报 2×** |
| 360 帧上限 | 360 帧 = **6.0 s**；shot19a（9.133 s）在 60 fps 下是 548 帧 → `nodes/motion.py:45` 直接 `ValueError` | 12 s | **跑不进去** |
| 导出 | `mocap_framerate=30`（`export.py:97`）、GLB 时间轴 `arange/30`（`:284`） | 60 | Blender 里 2× 慢 |

**错例 B：24 fps 素材（f24.mp4，71 帧 / 2.958 s）**

| 维度 | 现在会发生什么 | 应为 | 偏差 |
|---|---|---|---|
| 播放速度 | `71/30 = 2.367 s` | 2.958 s | **1.25×（快 25%）** |
| 接触判定 | 等效阈值降到 **0.56 m/s**；实测 0.6 m/s 的着地脚 **0% 判为着地**（正确帧率下 100%） | 0.7 m/s | 真着地被丢 |
| 度量 jitter | `(30/24)^3 = 1.9531` | 1.0 | **高报 1.95×** |
| 度量 slip_p95 | 实测 4.1667 cm | 3.3333 cm | 高报 1.25× |
| 360 帧上限 | 360 帧 = **15.0 s**：一个 13 s 的 24 fps 片段（312 帧）能过帧门，却超出模型 12 s 训练域 | 12 s | 门在错误的地方 |
| 导出 | 1.25× 快，NPZ/GLB 时长均偏短 | 24 | — |

**错例 C：变帧率 VFR（vfr.mp4，65 帧 / 2.90 s）**

| 维度 | 现在会发生什么 | 应为 | 偏差 |
|---|---|---|---|
| 帧率来源 | 一个标量描述不了一段 VFR：`r_frame_rate=30`、`avg_frame_rate=650/29≈22.41`。读哪个都错：读 r → 2.167 s（0.75×），读 avg → 2.90 s 但逐帧 dt 不等 | 逐帧时间戳 | 无单一正确值 |
| 时间量 | 前 40 帧按 1/30 s 采样、后 25 帧按 1/15 s 采样；所有乘 `fps` 的量（speed、rise、σ、窗口）在同一片段里**误差不同** | 每帧自己的 dt | 分段错 |
| 接触判定 | 同一只脚在不同段被判成不同状态，接触段在段界处被 `MIN_SEGMENT/MAX_GAP` 误切/误并 | 一致 | 依赖帧索引的伪影 |
| 360 帧上限 | 帧数与真实时长彻底脱钩（65 帧可以是 2.17 s 也可以是 4.3 s） | 12 s | 门失效 |
| 结论 | **VFR 没有"换算"解**，只有"重采样到固定栅格"解（B/D）或"携带逐帧时间戳"解（成本另计） | — | — |

### 1.2 量化偏差汇总（实测，不是估）

| 量 | 60 fps 素材按 30 上报 | 24 fps 素材按 30 上报 | 解析式 |
|---|---|---|---|
| `seconds` | ×0.500 | ×1.250 | `30/F` |
| `jitter` | ×0.125 | ×1.9531 | `(30/F)^3` |
| `jerk`/`root_accel` | ×0.250 | ×1.5625 | `(30/F)^2` |
| `slip_p95` | ×0.500 | ×1.250 | `30/F` |
| 接触速度阈值 | 0.7→1.4 m/s | 0.7→0.56 m/s | `0.7·F/30` |

复现：在 `tests/` 外用 `metrics.slip_cm` / `metrics.smoothness` 喂同一条 1 m/s 匀速滑移与 `c·t³/6` 轨迹，
`used_fps` 取 30、真实 `F` 取 24/30/60，得到上表；30 fps 一列恒为 1.0000（这正是
`tests/test_metrics_analytic.py` 24 个用例已锁的性质，本机 `Ran 24 tests ... OK`）。

### 1.3 一处要更正的旧结论

`docs/metrics.md` §10.1 的表里写 `slip_p95_cm` 在"60 fps 素材按 30 上报时**不变**"。
该行成立的前提是 **`fps` 已经报对**（那时 `100·fps/30` 与 `1/fps` 抵消，所以对采样率不敏感）。
在 DP-FPS 尚未修的**当前**状态下，`fps` 被盖成 30，slip 是 `30/F` 倍（60 fps 素材低报 2×）。
两者不矛盾，但读的时候必须分清：**"归一化让 slip 与采样率无关"是修好之后的性质，不是现在的行为。**
建议实现时把 `docs/metrics.md` §10.1 加一列"当前（DP-FPS 未修）"，避免下一个人按错的那一列做判断。

---

## 2 帧率怎么进入计算图

### 2.1 第一约束：IMAGE 张量不带 fps

`nodes/_support.py:90-96` 的 `image_to_frames` 只搬像素（`(B,H,W,C) float → HWC uint8`）。
ComfyUI 的 `IMAGE` 类型没有任何时间轴元数据，**任何"从图像推出帧率"的方案都不存在**（除非做镜头运动估计，
那是另一个精度级别的工作，不建议）。所以 fps 必须作为**并排的第二条数据**流进图，且必须流到两个地方：
决定输入栅格的节点（sampler）与盖章的节点（decode）。

### 2.2 可得来源

| 来源 | 拿到什么 | 现成位置 | 可靠性 | 备注 |
|---|---|---|---|---|
| 核心 ComfyUI `Get Video Components` | `fps: FLOAT` | `comfy_extras/nodes_video.py:320-350`（0.46.0 已在） | 高（容器 `frame_rate`，Fraction 转 float） | 不依赖第三方包，首选 |
| VHS `VHS_LoadVideo` → `video_info` | `source_fps` / `loaded_fps` / `source_frame_count` | `ComfyUI-VideoHelperSuite/videohelpersuite/load_video_nodes.py:405-416` | 中（`cv2.CAP_PROP_FPS`，VFR 上是个近似） | dict，不能直连 FLOAT |
| VHS `VHS_VideoInfoSource` | `fps: FLOAT` | 同包 `nodes.py:919-938` | 中 | 把 dict 拆成标量的现成节点 |
| 用户显式参数 | `source_fps: FLOAT` | `nodes/utilities.py:54`（Image Batch Info 已有） | 高（人知道） | 今天的唯一入口，但只用于**报警** |
| 已有 tokens npz | `fps` 字段 | `flowhmr_core/tokens.py:34,54`、`nodes/exporting.py:102-104` | 低 | 写进去的默认就是 30，且没有任何消费方；只能当"上次记录的"参考 |
| 容器元数据（节点外） | `ffprobe` | 无 | 高 | 图里拿不到；只能在文档/脚本里用 |

### 2.3 优先级与缺失时的行为（决策表）

| 优先级 | 条件 | `fps_basis` | 行为 |
|---|---|---|---|
| 1 | 用户接了 `source_fps > 0` | `declared` | 用它；与 `source` 容器值冲突时**以显式参数为准**并在报告里写出冲突 |
| 2 | 接了 `fps`（核心）/ `video_info`（VHS），且 >0 | `video` | 用它 |
| 3 | 只有 tokens 文件里的 `fps` | `token` | 用它，报告标 `weak` |
| 4 | 什么都没有 | `assumed` | **按 30 走并明说**：报告写 `fps_basis=assumed 30 (undeclared)`，度量里也带同样字段 |

缺失时**不猜、不静默**：正常执行（ComfyUI 的"用户输入容忍"原则），但报告与度量字段必须带上
`fps_basis`，让"这行数字是假设出来的"可被看见。不做硬失败——一个显式声明 30 的图与一个没接 fps 的图
结果必须逐位相同，这是 §7 的兼容性保证。

### 2.4 fps 的载体（三选）

| 载体 | 做法 | 代价 | 结论 |
|---|---|---|---|
| **widget `FLOAT`**（推荐） | sampler 与 decode 各加一个可选 `source_fps: FLOAT = 0.0` | 零契约改动（可选输入不参与 `test_workflow_contract` 的必填检查） | 采用 |
| `FLOWHMR_FEATURE` 字典 | `assemble` 里塞 `feature["fps"]` | 只能到 sampler，到不了 decode（decode 收的是 latent，不是 feature） | 只能当辅助 |
| 新类型 `FLOWHMR_TIMEBASE` | 新节点产出，接两处 | 要新增节点（`tests/test_workflow_contract.py:77` 锁死 68 个），且要在 `EXTERNAL_TYPES` 之外自产 | 否，v1 不做 |

补一条：若还想直接吃 VHS 的 `video_info` dict，需要在
`tests/test_workflow_contract.py:30-36` 的 `PLATFORM_OUTPUTS` 与 `:61` 的 `EXTERNAL_TYPES` 登记
`VHS_VIDEOINFO`（1 行），否则 `:140-157` 的"输入类型必须有生产者"会失败。v1 只做 `FLOAT`，绕开这一行。

---

## 3 四个候选方案

### A 只换算时间量（`motion["fps"] = source_fps`，所有 dt 重算；模型仍看原始帧序列）

| 项 | 内容 |
|---|---|
| 做法 | ① `timebase.resolve_rate()` 定出 `source_fps`；② `decode_latent(latent, step_seconds=1/source_fps)` 把积分分母换成真实 dt；③ `motion["fps"]=source_fps`；④ 11 处下游自动跟随；⑤ 帧预算改为"秒"并在报告里同时给帧数；⑥ 不动帧序列、不动 latent |
| 精度 | **完全取决于"模型对采样率是否不敏感"这个未测假设**。若模型输出的是物理速度（m/s）则 A 与 30 fps 等价；若它把"每帧的视觉变化"当作"1/30 s 的姿态推进"，则姿态节奏与接触通道会有 F/30 的系统偏差。注意 A 必须**同时**改积分分母，只改 `motion["fps"]` 会让"标签"与"位移"互相矛盾（时长对、位移错，或反之） |
| 伪影 | 域外推理：60 fps 时 RoPE/窄带窗口的物理时长减半（`narrowband_v2m_length=3.0` 步 = 100 ms@30 → 50 ms@60，`config.py:35`），接触概率随时间抖动；按帧计数的常量（`MIN_SEGMENT=2`、`MAX_GAP=3`、`FLOOR_WINDOW=15`）物理时长随 F 变 |
| 成本 | **1.0–1.5 人日**（含单测；不含三档素材） |
| 可逆性 | 高：`source_fps=0` 即旧行为，逐位不变 |
| 对 360 上限 | **不变**（60 fps 9.1 s 片段仍 548 帧 → 崩） |
| 兼容性 | 最高：只加可选参数，旧图不接 = 今天 |

### B 模型前重采样到 `model.fps`（抽/插帧），推理与度量都在 30 fps 域

| 项 | 内容 |
|---|---|
| 做法 | ① 定 `source_fps`；② `frames_normalize()` 把序列搬到 30 的栅格：`F/30` 是整数（60/120）走**整数跨步**（精确、零插值），否则走 `linspace` 索引重采样（与 `nodes/motion.py:112-118` 同一手法）；③ 感知与推理全在 30 域；④ `motion["fps"]=30`；⑤ 导出 30 |
| 精度 | **最高且可解释**：模型看到的永远是训练采样，不存在域外假设，正确性由构造保证 |
| 伪影 | >30 抽帧丢信息（等价于"换一台 30 fps 相机"：高速动作有 aliasing，运动模糊只剩一半）；24→30 要造帧（重复帧 5:4 节奏），模型可能读成抖动；抽帧后 `hand_stride` 的插值语义跟着变 |
| 成本 | **2.0–3.0 人日**（含 A 的时间基部分） |
| 可逆性 | 中：丢掉的帧不可逆（但可从源片重建，"输入帧序列"不是产物） |
| 对 360 上限 | **修好**：上限变成 12 s 真实时长（60 fps 9.1 s 从 548→274 帧，能跑） |
| 兼容性 | 高（新增可选输入；不接 = 旧行为） |

### C 模型后重采样（30 fps 结果 → `source_fps` 输出）

| 项 | 内容 |
|---|---|
| 做法 | ① 模型仍看原始帧（内容上与 A 相同）；② 输出用 `motionops.resample_motion` 重采样到 `source_fps`；③ 盖 `motion["fps"]=source_fps`；④ 导出/JSON/GLB/CSV 按它写 |
| 精度 | 只修"看的节奏"，**不修模型域**；且 24 fps 输入时 `T` 本来就不变，C 等于没做。**必须依赖 A**，单独用会让时长与位移互相矛盾 |
| 伪影 | 上采样（30→60）在 NPZ/GLB 里造插值帧；`mocap_framerate` 是 `int64`（`export.py:97`），29.97 会被 `round` 成 30（既有行为，需在文档里明说）；GLB 时间轴是均匀 `arange/fps`，表达不了 VFR |
| 成本 | **1.0–1.5 人日**（含 A；顺带修一个既有 bug：`motionops.resample_motion` 不写回 `fps`，`motionops.py:310-351`，于是 `FlowHMRMotionResample` 改了帧数却静默改了时长） |
| 可逆性 | 高：只影响视图层，NPZ 真值不变（`motion_schema.md` 的"真值只有一个"） |
| 对 360 上限 | 不变 |
| 兼容性 | 高（新增可选 `output_fps`） |

### D 混合（模型前限制到 `<=30` 并保留有效帧率标记；导出按 source；报告实际有效帧率）

| 项 | 内容 |
|---|---|
| 做法 | ① 定 `source_fps`（§2.3）；② **>30**：整数跨步/索引重采样到 30，`effective_fps=30`；**24–30**：原样，`effective_fps=source`（不造帧）；**<24**：原样 + 警告（域外，不做任何伪造）；③ 推理用 `effective_fps` 作 step 率；④ 预算按秒判（`T/effective <= max_frame/model.fps`），报告同时给帧数与秒；⑤ 导出：NPZ 真值停在 `effective_fps`，GLB/JSON/CSV 视图按用户 `output_fps`（默认 = `source_fps`）重采样；⑥ 报告 `source_fps` / `effective_fps` / `fps_basis` / `resampled=true|false` |
| 精度 | >30 由构造正确（B 的保证）；24–30 靠"标记"保持诚实，域外偏差 ≤25% 且可测（§6 M1）；不会出现"既没改内容也没改标签"的半吊子状态 |
| 伪影 | 抽帧的 aliasing（与 B 同）；导出插值帧（只在视图层）；24 fps 下 25% 域外偏差（可见的表现是肢体节奏略快，不是时长错） |
| 成本 | **4.5–5.5 人日**（A+B+C 的收敛 + 三档素材 + gate 组 + 文档） |
| 可逆性 | 中高：抽帧不可逆，其余（标签、报告、导出）都可逆 |
| 对 360 上限 | **修好**：变成 12 s 真实时长上限 |
| 兼容性 | 高：全部是可选参数；三个模式都有 `off` 出口 |

### 比较矩阵

| 维度 | A 只换时间量 | B 模型前重采样 | C 模型后重采样 | **D 混合** |
|---|---|---|---|---|
| 60 fps 时长误差 | 0（标签对了） | 0 | 0 | 0 |
| 60 fps 位移/速度 | 依赖模型泛化 | 由构造正确 | 依赖模型泛化 | 由构造正确 |
| 24 fps 域外偏差 | 25%（未测） | 0（但要造帧） | 25% | 25%（可切 strict 变 0） |
| 60 fps 长片能跑 | 否（548 帧崩） | 是 | 否 | 是 |
| 按帧常量的语义 | 随 F 变 | 恒 30 | 随 F 变 | 恒 30 或标记 |
| 导出帧率自由 | 否 | 否（恒 30） | 是 | 是 |
| 成本（人日） | 1.0–1.5 | 2.0–3.0 | 1.0–1.5 | 4.5–5.5 |
| 可逆 | 高 | 中 | 高 | 中高 |
| 旧图逐位不变 | 是 | 是 | 是 | 是 |

---

## 4 推荐方案与理由

**推荐 D。** 四条理由，按重要性排：

1. **唯一"由构造正确"的选项**。B/D 把输入搬到模型训练时的采样（30 fps），于是"一个 step = 1/30 s"从**假设**
   变成**事实**；A/C 的正确性全押在"模型对采样率不敏感"这个我们一次都没测过的假设上。设计文档里可以写假设，
   但不能把假设当结论发货。
2. **只有 D 顺手修了 360 帧上限**。那是个**帧数**门，却在表达一个**时长**上界（360/30 = 12 s）。
   60 fps 的 9.1 s 素材今天直接 `ValueError`（`nodes/motion.py:45`），A/C 都救不了。
3. **把下游固定在一个域里**。`contact.py` 的 `MIN_SEGMENT=2`、`MAX_GAP=3`、`FLOOR_WINDOW=15` 是**按帧**写的，
   它们没有 `fps` 参数（不读 `motion["fps"]`）。只要结果恒为 30 fps，这些常量的物理含义就与今天完全一致；
   在 A/C 下它们会随素材帧率漂移（60 fps 时最小停留从 67 ms 变 33 ms），属于"改一处、坏一片"。
4. **可分阶段落地、可单独回退**：D 的三个支路（时间基 / 抽帧 / 导出重采样）彼此独立，任何一支都能单独关掉。

### 如果只要最快落地：M0（2.0 人日）

```
M0 = A 的全部（时间基、decode 积分分母、motion["fps"]、报告字段）
   + B 的 >30 抽帧支路（否则 60 fps 长片仍然崩，A 单独交付没有意义）
   + 帧预算按秒 + 报告 source/effective/fps_basis
   − 导出重采样（C）不做：导出停在 effective_fps，这是诚实的
   − 24 fps 的 strict 补帧不做：走 auto（不造帧）
```

M0 完成后 §6 的 G1/G2/G3/G5 全绿，G4（导出帧率自由）留白。**M0 已经消掉全部 §1 的量化偏差**，
剩下的 2.5–3.5 人日是"导出帧率自由 + strict 模式 + VFR 处理"。

### 决策树（写完 M0 之后怎么走）

```
跑 §6.4 的 M1（同素材 30 与 60 两档，各一次推理）
├─ travel(60→抽到30) / travel(30) ∈ [0.95,1.05] 且 slip 相对差 ≤5%
│    → 模型对采样率不敏感：A 单独也够，B 只剩"帧预算"用途，可省 2 人日
└─ 超出该带 → 必须保留抽帧（D），并据此决定 24 fps 要不要 strict
```

---

## 5 实现落点（只给签名，不给实现）

### 5.1 新增模块 `flowhmr_core/timebase.py`（时间基的唯一所有者）

```python
def resolve_rate(explicit: float = 0.0, video_info: dict | None = None,
                 recorded: float | None = None) -> tuple[float, str]:
    """-> (source_fps, basis) ; basis ∈ {"declared","video","token","assumed"} ; 0 值一律跳过"""

def frames_normalize(frames, source_fps: float, model_fps: float,
                     mode: str = "auto") -> tuple[object, float, dict]:
    """沿第 0 维（T）重采样到 model_fps 的栅格。
    frames: (T, ...) 或 (B, T, ...)；IMAGE、feature、camera_R 三个域共用同一函数。
    mode ∈ {"off","auto","strict"}；返回 (frames, effective_fps, report)
    auto  : source>model*(1+TOL) 才抽；source<model 原样并标 effective=source
    strict: 一律搬到 model_fps（>30 抽、<30 用最近邻/线性补）
    off   : 原样，effective=model_fps（= 今天的行为）"""

def frame_budget(count: int, effective_fps: float, max_frame: int,
                 model_fps: float) -> dict:
    """-> {"seconds","limit_seconds","over","frames","max_frames"}；判据是秒，不是帧"""

def retime_motion(motion: dict, target_fps: float) -> dict:
    """导出视图：resample_motion + 写回 fps + 丢 DERIVED_KEYS；不改真值文件"""
```

要点：`frames_normalize` 的 **TOL**（建议 `|F−30|/30 ≤ 2%`）是为了让 29.97 / 30.00 这种 NTSC 值
永不触发重采样（否则每 1000 帧多/少 1 帧，纯属自找麻烦）。

### 5.2 需要改签名的函数

| 文件 | 现在 | 变成 | 说明 |
|---|---|---|---|
| `flowhmr_core/motion_pipeline.py:227` | `decode_latent(self, latent)` | `decode_latent(self, latent, step_seconds: float \| None = None)` | `None` → `1/self.fps`；唯一调用点是 `nodes/motion.py:75`，无测试调用，安全 |
| `flowhmr_core/motion_pipeline.py:255-256` | `/ self.fps` | `* step_seconds` | **全链路唯一的 fps 旁路** |
| `nodes/motion.py:41-55` `FlowHMRMotionSampler.sample` | 收 model/feature/steps/… | 加 `source_fps: float = 0.0, fps_mode: str = "auto"`；**返回第 3 个输出 `effective_fps: float`** | 加输出不破坏旧图（`test_workflow_contract.py:113` 只查 `index < len`） |
| `nodes/motion.py:74-78` `FlowHMRMotionDecode.decode` | `(self, model, latent, body)` | `(self, model, latent, body, fps: float = 0.0)` | `fps=0` → `model.fps`（= 今天）；接 sampler 的 `effective_fps` |
| `flowhmr_core/motionops.py:310` `resample_motion` | `(motion, frames)` | `(motion, frames, fps: float \| None = None)` | `None` 保留原 fps（= 今天）；顺带修"改帧数不改时长"的静默 bug |
| `nodes/exporting.py`（NPZ/JSON/GLB/CSV） | 读 `motion["fps"]` | 加可选 `output_fps: float = 0.0`（0 = 用 `motion["fps"]`） | 导出真值仍由 `motion["fps"]` 决定 |
| `nodes/utilities.py:64-73` `FlowHMRFrameCount.count` | 只报警 | 报警 + 打印 §2.3 的决议与 `frame_budget` 结果 | **签名不变** |
| `flowhmr_core/identity.py:35-56` `CODE_FILES` | 声明表 | **加 `"flowhmr_core/timebase.py"`** | 漏加 = 数字变了而缓存键不变（`identity.md` 的规矩） |

不建议改的：`export.save_npz/save_json/save_glb` 的 `fps` 参数**已经有了**（`export.py:80,196,259`），
它们的调用方 `nodes/exporting.py:70,159,210` 也已经在传 `motion["fps"]`——**导出层今天就是参数化的**，
问题只在"上游给的是假值"。

### 5.3 调用点清单（谁读 `motion["fps"]`，改盖章点即全部跟随）

| # | 位置 | 用途 | 本次是否要动 |
|---|---|---|---|
| 1 | `nodes/motion.py:77` | **盖章点** | **动**（改成 `effective_fps`） |
| 2 | `flowhmr_core/motion_pipeline.py:255-256` | 位移积分 | **动**（`step_seconds`） |
| 3 | `flowhmr_core/contact.py:67` | `speed = Δ·fps` | 不动（跟随） |
| 4 | `flowhmr_core/contact.py:80` | `rise·fps` | 不动 |
| 5 | `flowhmr_core/contact.py:169` | `σ = 0.06·fps` | 不动 |
| 6 | `flowhmr_core/contact.py:248,262,267,291,353,364,375-376` | 节点入口与报数 | 不动 |
| 7 | `flowhmr_core/contact.py:518-534` `_envelope` | `0.1·fps` / `0.03·fps` | 不动 |
| 8 | `flowhmr_core/contact.py:534-543` `_slip_cm` | `100·fps/30` | 不动 |
| 9 | `flowhmr_core/metrics.py:105` | slip 归一化 | 不动 |
| 10 | `flowhmr_core/metrics.py:179-181` | jitter/jerk/root_accel | 不动 |
| 11 | `nodes/metrics.py:65` | 节点入口 | 不动 |
| 12 | `nodes/postprocess.py:79,82-83` | 滤波器 σ（秒→帧） | 不动 |
| 13 | `nodes/postprocess.py:366` | Concat 取 a 的 fps | 不动（**但两段 fps 不同时该报警**，列为可选） |
| 14 | `flowhmr_core/sole.py:214` | Sole Level 的窗口 | 不动 |
| 15 | `nodes/visualize.py:237` | 曲线上报速度 | 不动 |
| 16 | `nodes/motion.py:256,275` / `motionops.py:464-477` | 摘要秒数 | 不动 |
| 17 | `flowhmr_core/export.py:97,167-168,284,374` | 导出标签/时间轴 | 不动（参数已存在） |
| 18 | `nodes/exporting.py:70,159,210,242-253` | 传参 | 加 `output_fps` |
| 19 | `flowhmr_core/geometry.py:300-303` | `get_local_transl_vel(fps=30)` | 不动（有默认值，无调用方滥用） |

共 19 行、约 30 个用到 fps 的位置（其中 11 处是直接读 `motion["fps"]`）；**真正要改的是 #1 与 #2**。这就是"单点盖章"的价值，也是本文敢说
"改一行、下游全对"的依据。

### 5.4 不改的东西（范围声明）

- 不改模型、不引入光流插值、不做时域超分；24→30 的 `strict` 只用最近邻/线性（`motionops` 已有的手法）。
- 不处理音频同步（本包不产音频）。
- 不承诺 VFR 的逐帧精确：给定一个标量 fps 的方案对 VFR 本身就是近似，只能说"按平均率重采样到固定栅格"，
  并在报告里标 `vfr_suspected=true`（判据：`source_frame_count` 与解码帧数不符，或 `r_frame_rate != avg_frame_rate`）。
- 不动 `FlowHMRLatentResample`（`max=360`）与 `FlowHMRMotionResample`（`max=720`）的控件上限——那是 UI 限制，
  与时间语义无关。

---

## 6 验收指标

### 6.1 可测判据（全部可在 CPU 上跑，不需要 GPU）

| 判据 | 阈值 | 怎么测 |
|---|---|---|
| **G1 时长** | `\|T/effective_fps − D_ffprobe\| / D ≤ 2%`（三档全过） | 三档素材时长 2.9583 / 2.9667 / 2.9667 s；报数取 `FlowHMRMotionInfo.seconds` 或 NPZ `num_frames/fps` |
| **G2 滑移** | 同一段素材三档的 `slip_p95_cm` **两两相对差 ≤ 5%**；且绝对值与"手算滑移"（导出 GLB 在 Blender 里量，或 `metrics.slip_cm` 的解析值）差 ≤5% | 三档各跑一次 → 比 `slip_p95`；解析真值 `100·v/30` |
| **G3 jitter 比值（解析）** | 合成的 `p(t)=c·t³/6`：三档 `jitter` 都 = `c/10`（`\|ratio−1\| ≤ 1e-6`）；**盖章错时比值必须精确等于 `(stamp/F)³`**：60→0.125、24→1.953125（1e-9） | 已由 `tests/test_metrics_analytic.py` 覆盖前一半；后一半加 3 个断言（本机实测值即表中数） |
| **G3b jitter 比值（管道）** | 同一条 30 fps 结果用 `resample_motion` 重采样到 24/60（**同一条连续轨迹的不同采样**），`jitter` 相对差 ≤5% | 这条同时测 `resample_motion` 与 fps 写回是否正确 |
| **G4 导出帧率** | NPZ `fps` / `mocap_framerate` / GLB `animations[0].extras.fps` 与 `output_fps` 一致；GLB 时间轴末值与 `(T−1)/fps` 差 ≤1e-5（沿用 `tests/gate.py:61` 的 `SEEK_TOLERANCE`） | `tests/gate.py` 的 `export` 组已有 GLB 解析器（`:177-200`），复用 |
| **G5 接触一致性** | 三档 `contact_ratio` 差 ≤5 个百分点；§1 的两个实测反例必须翻转回来（60 fps 下 1.0/1.2 m/s 不再判着地；24 fps 下 0.6 m/s 判着地） | 用 `contact.contact_probability` 的合成用例，算术级，毫秒级 |
| **G6 帧预算** | 60 fps 的 9.1 s 素材（548 帧）：M0 前 `ValueError`、M0 后成功且 `frames=274`、报告写 `resampled=true` | 一条回归用例 |

### 6.2 判据的边界（写清楚，免得把"没测"当"测过"）

- G1/G2 只证明**时间量对**，不证明**动作对**；动作对不对靠 §6.4 的 M1/M2。
- `slip_p95` 的单位是"30 fps 下的单帧位移"（`docs/metrics.md` §2 的单位陷阱），不是 cm/s；G2 的比较必须在同一口径下。
- 阈值 2% / 5% 的来源：2% 覆盖 1 帧量化误差（1/71 ≈ 1.4%、1/178 ≈ 0.6%）加 ffprobe 的时长舍入；
  5% 覆盖三档采样对"同一物理滑移"的不同采样误差（24 fps 一档最粗）。
- 若某档因帧数不足（`jitter` 需 `T≥4`）而不出数，该档记 `skip`，不许当 0（`docs/metrics.md` §10.2 的纪律）。

### 6.3 怎么造这三档素材（已在本机跑通，ffmpeg 9.0.2）

```bash
# 底料：全 24 段都是 30 fps；用 shot01（89 帧 / 2.9667 s）
SRC=/d/works/BlenderProject/projects/rose/refs/source/shots/shot01_000.000-002.967.mp4
OUT=/tmp/fpsfix && mkdir -p "$OUT" && cd "$OUT"

# 30 fps 基准（直接是源片，或用 fps=30 归一化后的副本）
ffmpeg -y -i "$SRC" -vf fps=30 -c:v libx264 -crf 18 -pix_fmt yuv420p f30.mp4

# 60 fps：真实 2.9667 s，178 帧
ffmpeg -y -i "$SRC" -vf fps=60 -c:v libx264 -crf 18 -pix_fmt yuv420p f60.mp4

# 24 fps：真实 2.9583 s，71 帧
ffmpeg -y -i "$SRC" -vf fps=24 -c:v libx264 -crf 18 -pix_fmt yuv420p f24.mp4

# VFR：前 40 帧保持 30，之后每两帧取一帧；r=30、avg=650/29≈22.41，65 帧
ffmpeg -y -i "$SRC" -vf "select='if(lt(n,40),1,not(mod(n,2)))'" -fps_mode vfr \
       -c:v libx264 -crf 18 -pix_fmt yuv420p vfr.mp4

# 复核（必须看到 4 行，帧数/时长与本文一致）
for f in f24.mp4 f30.mp4 f60.mp4 vfr.mp4; do
  printf '%-9s ' "$f"
  ffprobe -v error -select_streams v:0 \
    -show_entries stream=r_frame_rate,avg_frame_rate,nb_frames,duration -of csv=p=0 "$f"
done
```

本机实测输出（可直接对照）：

```
f24.mp4   24/1,24/1,2.958333,71
f60.mp4   60/1,60/1,2.966667,178
vfr.mp4   30/1,650/29,2.900000,65
```

注意：**不要**用 `-r 60` 去"造 60 fps"（那只是改容器时基，帧还是 30 份）；
必须用 `fps=60` 滤镜真正插值，否则测的是容器标签而不是采样率。

### 6.4 模型域的判据（M1 / M2，需要 GPU，交给实现 lane）

- **M1（决定 §4 的决策树）**：`f30` 与 `f60` 各跑一次。处理方式必须是 M0 的：
  `f60` 抽到 30。比 `travel_m`（同真实时长）、`slip_p95`、`contact_ratio`：
  三项都落在 5% 内 → 抽帧路径成立；`travel` 超 5% → 抽帧仍是唯一正确解，但要在报告里给"域外"警告。
- **M2（决定 24 fps 分支）**：`f24` 走 `auto`（不造帧）与 `strict`（补到 30）各一次，
  比 `jitter`、`slip_p95`、以及"脚落地帧的时间点"（`foot_contacts` 的上升沿）相对 `f30` 的偏移。
  若 `strict` 明显更好（≥20% 改善）→ 默认切 `strict`；否则保持 `auto`（用户可切）。

---

## 7 风险与回滚

### 7.1 默认开关（三层，任一层即可回到今天）

1. **未接 `source_fps`（或 =0）→ `fps_basis=assumed`、`effective_fps=model.fps`、`mode=off` 的效果**：
   `decode_latent(step_seconds=None)` 走 `1/self.fps`，`motion["fps"]=model.fps`。
   **旧图的 latent→motion 数值必须逐位相同**——这条要用一条单测锁死（`decode_latent(latent)` 与
   `decode_latent(latent, 1/30)` 的 `tobytes()` 相等），不能只靠"看起来没变"。
2. `fps_mode="off"` 显式关闭（给已经接了 fps 但想对比的用户）。
3. `git revert` 单个文件：`timebase.py` 是新增文件，删掉即回到旧路径；其余改动全是**新增可选参数**，
   删与不删都保持调用兼容（`tests/test_motion_contract.py` 的键表 + `test_motion_keys.py` 的 `fps: optional` 不变）。

### 7.2 旧工作流不受影响的保证方式

| 机制 | 覆盖什么 |
|---|---|
| 全部新参数都是 `optional` 且默认 0/“auto-off” | `tests/test_workflow_contract.py:87-96`（必填输入必须被提供）不会因新参数失败 |
| 不加节点、不加类型 | `test_registry_size`（`:77`，68 个）与 `test_input_types_have_a_producer`（`:140-157`）不动 |
| 加输出放在**末尾** | `:113` 只校验 `index < len(RETURN_TYPES)`；旧图不引用第 3 个输出 |
| 黄金值不碰 decode | `tests/golden/` 只有 `rot6d_round_trip`、`seam_blend`（`tests/make_golden.py:61`），不经过 `decode_latent`，所以 `gate.py` 的 `numerics` 组不受影响 |
| 示例工作流不改 | `examples/*.json` 一个字段都不加；新参数只在需要时由用户手工接 |
| `identity.CODE_FILES` 补 `timebase.py` | 缓存键跟着代码走（`docs/contracts/identity.md`）；**漏加是真实风险**，见 7.3 |

### 7.3 风险清单（按"会不会咬人"排）

| 风险 | 表现 | 处置 |
|---|---|---|
| 模型对采样率的敏感性未知 | 24 fps 下姿态节奏偏快、接触通道漂移 | §6.4 M1/M2 先测；D 把它限制在 ≤25%；`fps_basis` 让人看得见 |
| 抽帧丢信息 | 高速动作 aliasing、运动模糊只剩一半 | 只在 `>30` 且超出预算时抽；报告写 `resampled=true`；保留源片重建路径 |
| `identity.CODE_FILES` 漏加 | 改了 `timebase.py` 而缓存键不变 | 落点表里单列一行；`gate.py` 无此项，需在评审清单里点名 |
| `resample_motion` 不写回 `fps`（既有 bug，`motionops.py:310-351`） | `FlowHMRMotionResample` 改帧数 → 时长静默改变 | 本次一并修（`fps: float \| None = None`），并加一条断言 |
| `mocap_framerate` 是 int（`export.py:97`） | 29.97 → 30，SMPL-H 兼容字段失真 | 保持 int（兼容），文档明说"浮点真值看 `fps` 字段" |
| VFR 无精确解 | 平均率近似，逐帧 dt 仍不等 | 报告 `vfr_suspected=true`；不承诺精度；建议用户先 `fps=30` 归一化再进图（§6.3 的命令可直接给用户） |
| 两段 fps 不同的 Concat | `nodes/postprocess.py:366` 取 a 的 fps，b 被静默重解释 | 可选：fps 不同时打印一行警告（不失败，遵守"用户输入容忍"） |
| 三档素材被当"真值" | 用 ffmpeg 重采样出的 24/60 与原片不是同一快门 | 判据只用"三档之间的一致性"，不与外部工具比绝对值（`docs/metrics.md` §11 的门槛仍然生效） |

### 7.4 与既有契约的关系

- `docs/contracts/motion_schema.md` §Time base 已写"fps 是帧实际所在的速率"，本文不改那条，只提供它的执行路径：
  要么重采样到模型率（B/D），要么按真实 dt 重算（A）——本文选了先重采样、再盖章，两者都满足。
- 真值不变：`rot6d` 仍是唯一真值，`fps` 是它的时间参数；导出视图可以重采样，**NPZ 真值停在 `effective_fps`**。
- `docs/metrics.md` §10.1 需要补一列"当前（DP-FPS 未修）"，理由见 §1.3。

---

## 附：本文用到的证据与复现命令

```bash
# 1) 三档素材与 ffprobe（§6.3，已跑）
# 2) 度量的解析用例（24 条，0.15 s，无 GPU）
cd ComfyUI/custom_nodes/ysc-flowhmr && /e/ComfyUI-aki-v3/python/python.exe \
   -m unittest discover -s tests -p "test_metrics_analytic.py"     # Ran 24 tests ... OK

# 3) §1.2 的偏差表（同一条 1 m/s 匀速滑移 / c·t³/6 轨迹，used_fps 取 30）
#    实测：slip 1.6667(60) / 3.3333(30) / 4.1667(24)；jitter 0.75(60) / 6.0(30) / 11.71875(24)
# 4) §1.1 的接触反例（模型给全 1 的接触，只看几何门）
#    60 fps + fps=30：1.0 / 1.2 m/s 的脚 100% 判着地（正确率下 0%）
#    24 fps + fps=30：0.6 m/s 的着地脚 0% 判着地（正确率下 100%）
```

代码引用均按 `feat/hardening-2026-11` 当前工作树的实际行号（`git status` 有未提交改动，行号可能随其它 lane 移动，
以函数名为准）。
