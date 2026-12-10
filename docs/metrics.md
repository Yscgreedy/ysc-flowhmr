# FlowHMR 运动度量：定义、单位、已知偏差

> **标定状态：analytic-only（仅解析验证）。**
>
> 这里的每个指标都已在合成动作上用闭式解验证过：`tests/test_metrics_analytic.py`
> 用已知真值的输入（匀速滑移、三次多项式、抛物线、已知倾角、已知下沉深度）反推指标，
> 期望值全部来自推导，不取自指标自己的输出。**但没有任何一条与外部工具对齐过**：
> 没有在 Blender 里手工量过足部滑移，也没有和 RGBMocap / FootMR / 上游后处理在同素材上比过数。
>
> 因此：
>
> * 同一插件、同一素材、前后两次运行之间**可比**——这是所有"改善 x%"成立的唯一范围；
> * 与其它 pipeline、论文数值、别人的 slip / jitter **不可直接比较**，除非先做 §11 的对齐。
>
> Metrics 节点报尾的 `calibration: analytic-only (source: docs/metrics.md)` 就是这一行，
> 它与 `flowhmr_core/metrics.py` 的 `CALIBRATION` 常量、`summarize()` 返回的 `calibration` 段同源；
> 状态只有两个取值：`analytic-only`、`externally-validated`。

| 字段 | 当前值 | 含义 |
|---|---|---|
| `status` | `analytic-only` | 只做过解析式验证 |
| `dataset` | `null` | 没有任何外部数据集参与 |
| `date` | `2026-12-01` | 最近一次确认解析验证通过的日期 |
| `source` | `docs/metrics.md` | 本文是唯一定义 |
| `notes` | `closed forms on synthetic motion; no external tool comparison yet` | — |
| 验证入口 | `python -m unittest discover -s tests -p "test_metrics_analytic.py" -v` | 27 个用例 |

## 0 这张表怎么读

指标全部只读 motion dict（`rot6d` / `shapes` / `trans` / `foot_contacts` / `fps`），
不写回任何东西，所以 Metrics 节点可以挂在任意分支上。四条约定：

1. **长度**：世界单位是米，`0.1` 就是 10 cm；滑移与穿透按 cm 上报，倾角按度。
2. **时间**：所有时间量都从调用方传入的 `fps`（即 `motion["fps"]`）推出来；`FlowHMRMotionSampler` 已通过 `source_fps` + `fps_mode` 输出 `effective_fps` 并在 `FlowHMRMotionDecode` 中写入 `motion["fps"]`（详见 `docs/design/fps-normalization.md`）。若工作流未接 `source_fps`/`effective_fps`，则会回落到 `model.fps`（默认 30），造成 §10.1 的偏差。
3. **平均**：`jitter` / `accel_mean` / `root_accel` / `finger_jitter` 是"差的范数的算术平均"，不是 RMS；
   `jitter` / `finger_jitter` 各自只平均自己那组关节（22 个身体关节 / 30 个手指关节），`accel_mean` 平均身体关节。
4. **没测到不是 0**：`slip_*` 在一对两端着地的帧都没有时是 **NaN**，报表印 `-`，`slip_pairs` 给出样本数。
   把"没测到"印成 `0` 的读法一律作废（见 §10.2）。

## 1 采样与时间口径

| 量 | 用在哪 | 窗口 |
|---|---|---|
| `fps` | `slip` 的 `100*fps/30` 归一化；`jitter` / `finger_jitter` 的 `fps^3`；`accel_mean` / `root_accel` 的 `fps^2`；`contact_mask` 的摆动门限 `1.5/fps` m/帧；`seconds = frames/fps` | 整段一个值 |
| 帧数 `T` | `slip` 用相邻帧对（`T-1` 个）；`jitter` / `finger_jitter` 需要 `T>=4`（样本 `T-3`）；`accel_mean` / `root_accel` 需要 `T>=3`（样本 `T-2`）；穿透、倾角逐帧全用 | 整段 |
| contact 门限 | `threshold=0.5`（概率）、`floor_tol=0.05` m（离地，对 5% 分位地面）、`swing_speed=1.5` m/s（摆动，按 `fps` 换成每帧位移） | 每帧每脚 |
| 地面 | `auto` = 每段（按 batch 分开）足部最低点的 5% 分位；`fixed` = 节点 `floor`；`motion` = Foot Contact IK 写的逐帧地面 | 整段 / 逐帧 |

**没有任何重采样。** 传入 `fps` 只改时间标定，不改帧。

## 2 slip_p95_cm —— 脚滑

* **定义**：同一只脚点在相邻两帧都被判为"着地"时，它在地面平面（x/z）上走过的距离。
* **公式**：
  * 脚点 = 关节 `7, 10, 8, 11`（左踝、左趾、右踝、右趾），取 `(x, z)` 两轴；
  * `s_t = || p_t - p_(t-1) ||_xz * 100 * fps / 30`（单位：cm / (1/30 s)）；
  * 样本集 = 两端 contact 都为真的帧对；`p95 = quantile(samples, 0.95)`（线性插值），同时给 `mean` / `max`；
  * 样本数报在 `slip_pairs`（帧对 × 4 个脚点）；
  * **没有样本时三个值都是 NaN**，报表印 `-`，`slip_pairs = 0`；
  * 上报保留 4 位小数。
* **解析真值**：以 v m/s 匀速滑移、全程着地 → 每帧位移 `v/fps`，乘 `100*fps/30` 后 **恒等于 `100*v/30`**，
  与 fps 无关（24 / 30 / 60 fps 同值）。0 位移 → 0。
  若工作流漏传 `source_fps` 或未将 `effective_fps` 接入 `FlowHMRMotionDecode` 导致 `motion["fps"]` 回落到 30，读数会变成真值的 `30/F` 倍（见 §10.1）。
* **单位**：cm，具体是"30 fps 下的单帧位移"（见下面的单位陷阱）；上报 4 位小数。
* **单位陷阱**：`cm` 指"30 fps 下的一帧位移"，**不是 cm/s**。要换成速度乘 30：3.33 cm 的读数 = 1 m/s 的滑移。
* **已知偏差**：
  * 只看 x/z，纯竖直方向的滑移读 0；
  * `contact_mask` 会把速度 > `swing_speed`（**1.5 m/s**）的脚判为摆动：**1.5 m/s 以上的滑移被整体丢弃**
    （读 NaN 或读小，不是读大）。门限是物理速度，24/30/60 fps 判的是同一个 1.5 m/s；
  * 只统计相邻帧对，抬脚换位置（step）不计入——这是有意的，但也意味着"每次接触都在挪"的脚被低估；
  * 概率门限 0.5 加两个几何门，读数必须连着 `contact_ratio` 与 `slip_pairs` 一起看；
  * **NaN 会穿过算术**：带参考片时，参考片同样没测到时 delta 是 `-`，一侧没测到时 delta 也是 `-`（不做减法）。
* **不可比项**：cm/s 计的外部件脚滑；包含竖直分量的 3D 足部位移；按接触段而不是按帧对统计的实现。

## 3 penetration_max_cm / float_cm / floor_m —— 穿地

* **定义**：脚部蒙皮最低点在支撑面以下的深度（`penetration`），以及整段相对支撑面的中位高度（`float_cm`）。
* **公式**：
  * 脚部顶点 = `lbs_weights[:, [7,10,8,11]].sum(-1) > 0.5`（neutral SMPL-H 上 **508 / 6890** 个）；
  * 逐帧 `low_t = min_v y_v(t)`（LBS 用 `rot6d` / `shapes` / `trans`，按 `VERTEX_CHUNK=96` 帧分块）；
  * `auto`：**按 batch 分开**，`floor_b = quantile(low_b, 0.05)`（每段一个平面。混池会把一段的地面放到另一段脚下，
    一段下沉 3 cm 会让另一段凭空"悬空"1.5 cm）；
  * `fixed`：直接用节点给的米值；`motion`：逐帧地面张量（`(batch, frames)`，与 batch 逐段对齐）；
  * `depth_t = max(floor_t - low_t, 0)`；`penetration_max_cm = 100 * max depth`（跨 batch 取最大）；
  * `float_cm = 100 * median(low - floor)`（负 = 整体下沉，正 = 整体悬空；跨 batch 的所有样本）；
  * `penetration_frames_over_1cm` / `penetration_frames` 数 `depth>1cm` / `depth>0` 的**样本**，
    分母是 `frames × batch`，报表里也印这个分母；
  * `floor_m = round(median(floor), 4)`（`auto` / `fixed`）或逐帧地面的中位数（`motion`）。
* **单位**：`penetration_max_cm` / `float_cm` 是 cm，`floor_m` 是米（世界单位）；上报 4 位小数。
* **解析真值**：把平面钉在静止姿势的足部最低点，整体下移 d → `penetration_max_cm = 100*d`、`float_cm = -100*d`；
  上移 d → 穿透 0、`float_cm = +100*d`（`clamp_min(0)` 生效）；完全静止 → 0 / 0（5% 分位就是那个最小值）。
* **已知偏差**：
  * 只蒙脚部主导顶点：手撑地、膝/臀穿地**不在**统计内；
  * `auto` 地面跟着素材走：整段下沉会被当成"地面更低"，只有低于 5% 分位的部分才算穿透；
  * 需要一次蒙皮（比别的行贵），只算子集，但长片上仍按 `VERTEX_CHUNK` 分块；
  * `floor_mode=auto` 的绝对高度没有物理意义，只有相对量有意义；多 batch 时报表的 `floor_m` 是各段平面的中位数。
* **不可比项**：全网格穿透（含手、膝、自穿）；固定 0 平面的"脚底绝对高度"；按顶点百分比而不是按厘米的穿透率。

## 4 jitter / finger_jitter —— 三阶抖动

* **定义**：关节位置三阶前向差分的范数平均 × `fps^3`，单位 **m/s³**。
* **公式**：`J_t = || p_(t+3) - 3p_(t+2) + 3p_(t+1) - p_t ||`（逐关节，double 计算）；
  `jitter = mean(J_t) * fps^3`，平均只取**前 22 个身体关节**与全部样本，保留 6 位小数；
  `finger_jitter` 同一公式，只取**后 30 个手指关节**，是 diagnostic 行（没有目标值）。
* **为什么分两组**：SMPL-H 的 52 个关节里有 30 个是手指（57.7%）。手在解码结果里几乎不动，
  对 52 个关节求平均会把躯干抖动按 22/52 稀释一半以上——同一段素材换个手指姿态，读数就变。
  主口径只看身体关节，手指单列一行，看得见但不参与"越低越好"的判断。
* **解析真值**：`p(t)=c*t^3/6` 时四点差分恒为 `c*h^3`（`h=1/fps`），故 `jitter = c`，与 fps 无关
  （同样以 `motion["fps"]` 报对为前提；漏传回落到 30 时读数是 `(30/F)^3` 倍，见 §10.1）。
* **已知偏差**：
  * **不再和上游 `evaluation/metrics.compute_jitter` 同量纲**：上游那行把差分再除以 10，本行是裸三阶差分，
    同一段动作在这里读出来是上游的 **10 倍**。跨实现比较必须先 ×10（或者把上游的 /10 去掉）；
  * 是范数平均不是 RMS，冲击帧会被平均掉；
  * 逐关节独立算再平均：常值/线性/二次的**整体平移**三阶差分为 0，正弦起伏的平移不为 0（§10.4 的勘误）；
    单关节抖动按 1/22 稀释；
  * `T < 4` 时没有样本，读 0（不是"很平滑"）；
  * `fps` 错报的放大是三次方（60 fps 素材按 30 上报 → 8 倍）。
* **不可比项**：加速度口径的 jitter、按骨长归一化的 jitter、RMS 口径、逐帧而非整段平均的 jitter、
  全 52 关节平均的 jitter。

## 5 accel_mean —— 二阶抖动（加速度）

* **定义 / 公式**：`A_t = || p_(t+2) - 2p_(t+1) + p_t ||`，`accel_mean = mean(A_t) * fps^2`，平均只取**前 22 个身体关节**（`m/s^2`）。
* **名字**：这一行早先叫 `jerk`，但它算的是二阶差分、量纲是加速度；加加速度是三阶差分（`jitter` 那一行）。
  名字、单位与公式三者对齐后才叫 `accel_mean`。
* **解析真值**：`p(t)=a*t^2/2` → 二阶差分恒为 `a*h^2`，`accel_mean = a`；
  只有根关节动时 `accel_mean = a/22`（其余 21 个身体关节贡献 0）。`T < 3` 时读 0。
* **已知偏差**：含根关节，走/跑的根位移会主导该行；与 `root_accel` 的差就是"身体相对根的抖动"。
* **不可比项**：以顶点加速度计的平滑度；按秒归一化到骨长的加速度；全 52 关节平均的口径。

## 6 root_accel —— 根加速度

* **定义 / 公式**：同一个二阶模板只取关节 0：`root_accel = mean(||A_t^(0)||) * fps^2`（`m/s^2`）。`T < 3` 时读 0。
* **解析真值**：`p(t)=a*t^2/2` 的根 → `root_accel = a`（不摊关节数）。
* **已知偏差**：只反映世界系根轨迹，不反映身体相对根的抖动；`trans` 里的平移会全部计入。
* **不可比项**：以 COM 计的加速度；滤波后的加速度。

## 7 body_tilt_median_deg / body_tilt_p95_deg —— 体轴倾角

* **定义**：髋中点到肩中点的轴与世界 +Y 的夹角。
* **公式**：`axis = mean(肩 16,17) - mean(髋 1,2)`，`theta = acos(axis_y / ||axis||) * 180/pi`；
  整段（含 batch）取中位数与 95 分位，保留 4 位小数。
* **解析真值**：髋在原点、肩在 `(sin t, cos t, 0)` → 读数就是 t（0 / 30 / 60 / 120 度均复原）；整体平移不改读数。
* **已知偏差**：neutral SMPL-H 静止姿势本身 **4.2348°**（肩在髋后），所以绝对值不为 0，**只有相对参考的差值有意义**；
  `axis_y < 0`（倒立、仰躺）时读数 > 90°，不能读成"倾角小 = 好"。
* **不可比项**：与重力方向对齐（腰部朝向）算的倾角；多段脊柱拟合的倾角。

## 8 bone_error 一行已删除（2026-12-01）

它原来报的是"当前姿势的骨长与同一 betas 塑形后的静止骨架之差"。这个量恒等于 0，而且不是因为骨架没坏：

* `body.joints(rot6d, shapes, trans)` 先由 `rot6d` 还原旋转矩阵（Gram-Schmidt 正交化，`R ∈ SO(3)`），
  再对**静止骨架**做刚体 FK；正交矩阵保距，所以每条骨长逐帧恒等于静止骨架的骨长；
* 静止骨架与姿势用的是**同一个** `shapes`，所以 betas 怎么错都互相抵消；
* 结论：motion dict 里没有任何能改变骨长的自由度，这个"误差"只能是浮点噪声（随机极端 `rot6d` 下实测 ≈2e-13 mm）。

留下一个恒 0 的数比没有这一行更糟：它让报表看起来验过骨架，其实什么都没验。要量"骨架被掰坏"，需要一份
**声明出来的** rest 骨架来比——那是 `flowhmr_core/contact.py::_bone_error_mm` 在做的事（对给定 rest 骨骼比），
不是 self-consistency 能给的。所以两行（`bone_error_mean_mm` / `bone_error_max_mm`）从 `ROWS` 与报表里一并删除，
解析套件与双实现套件里对应的用例也删掉了。

### 8.1 reprojection —— 蒙皮轮廓重投影 IoU（`reprojection()` & `FlowHMRScaleToIoU`）

* **入口**：`flowhmr_core/metrics.py::reprojection()`；在 `FlowHMRMotionMetrics` 接入 `segments`（SAM 2.1 mask）或 `boxes` 时触发，也用于 `FlowHMRScaleToIoU` 搜索最优体型缩放。
* **深度定位与对齐**：FlowHMR 预测的是根中心坐标系，无绝对深度。重投影取 `REFERENCE_HEIGHT_M = 1.70` m（若传入 `subject_profile` 且包含 `proportions["height_m"]` 则优先使用该实测身高），结合内参焦距与人物框中位像素高度 `person_px` 计算摆放深度 `depth = median(fx) * reference_height / person_px`；随后在最接近中位高度的锚点帧对齐 2D 包围盒中心。
* **投影与裁剪**：近裁剪面 `NEAR_PLANE_M = 0.05` m，剔除跨越相机平面的三角面片后光栅化（支持 `max_frames` 抽帧与 `raster_scale` 降采样）。有 `masks` 时计算像素级轮廓 IoU；无 `masks` 时回退为投影外接框与 `boxes` 的 bbox IoU。
* **输出**：`median`、`p5`、`mean`、`series`、`depth_m`、`reference_m`、`person_px`；若传入 `visibility`，额外输出全身体都在画面内的 `in_frame_iou` 与 `in_frame_frames`。

### 8.2 summarize_with_visibility —— 截断可见性加权口径

* **入口**：`flowhmr_core/metrics.py::summarize_with_visibility()`；当 `FlowHMRMotionMetrics` 传入 `visibility`（或 `motion["visibility"]` 存在）时额外运行。
* **做法**：保留完整的 `full_body` 读数不变，同时生成 `in_frame` 分行：
  * `smoothness()` 按 `parts_to_joints_52(visibility)` 对逐关节差分范数加权，屏蔽画外关节对 `jitter` / `accel_mean` / `root_accel` / `finger_jitter` 的拉偏；
  * `contact_mask()` 用 `foot_visibility(contact_visibility) > 0.05` 过滤画外脚部的触地判定；
  * 额外输出 `visible_ratio`（整段关节平均权重）并在报表打印 `in-frame X% of joints | jitter ... | accel ... | root accel ...`。

## 9 其余上报字段

| 字段 | 含义 |
|---|---|
| `frames` / `seconds` | 帧数 / `frames/fps` |
| `batch` | motion 的 batch |
| `fps` | 调用方传入并回显的帧率 |
| `floor_mode` | `auto` / `fixed` / `motion` |
| `contact_ratio` | contact 掩码里为真的比例（4 个脚槽） |
| `slip_pairs` | `slip_*` 的样本数（两端着地的帧对 × 4 个脚点）；0 表示这一行没测到 |
| `relative`（可选，带参考时） | 每行相对参考的 `delta` 与 `percent`，两侧用**同一地面**（逐帧张量原样透传） |
| `calibration` | §0 的状态块，原样来自 `CALIBRATION` |

报表里 `-` 表示"没有读数"（NaN），不是 0；`_number()` 把 NaN 印成 `-`。

## 10 已知偏差与不可比项汇总

### 10.1 对 `fps` 的敏感度（漏接 `source_fps` / `effective_fps` 时的偏差）

所有时间量都取自 `motion["fps"]`。当前链路已由 `FlowHMRMotionSampler`（`source_fps` + `fps_mode` → `effective_fps`）与 `FlowHMRMotionDecode` 自动写入真实帧率（见 `docs/design/fps-normalization.md`）；但若工作流**漏传 `source_fps` 或未将 `effective_fps` 接入 `Decode`**，结果会回落到 `model.fps = 30`，此时源帧率 F 不是 30 的素材会按如下比例偏离（`读数 / 真值`）：

| 行 | 读数 / 真值 | 60 fps | 24 fps |
|---|---|---|---|
| `slip_p95_cm` | `30/F` | 0.500（低报 2×） | 1.250（高报 1.25×） |
| `jitter` / `finger_jitter` | `(30/F)^3` | 0.125（低报 8×） | 1.9531（高报 1.95×） |
| `accel_mean` / `root_accel` | `(30/F)^2` | 0.250（低报 4×） | 1.5625（高报 1.56×） |
| `seconds`（时长读数） | `F/30` | 2.0（报长一倍，播放 0.5×） | 0.8（播放 1.25×） |

> 读数异常放大/缩小时先确认 `motion["fps"]` 与源视频帧率一致，不要先怀疑后处理。

### 10.2 会**静默读 0**（或 `-`）的情形

| 情形 | 读数 |
|---|---|
| 脚速 > 1.5 m/s 的帧对 | 被判为摆动，不进 slip 样本（全丢时 → NaN，部分丢时样本变少） |
| 整段没有任何一对两端着地的帧 | `slip_* = NaN`、`slip_pairs = 0`、报表印 `-` |
| 帧数 `T < 3` | `accel_mean` / `root_accel = 0` |
| 帧数 `T < 4` | `jitter` / `finger_jitter = 0` |
| 静止片 | 穿透 / 浮空 / 平滑度全 0（这是对的，不是缺测） |

"读 0 / 读 `-`"与"真的没问题"必须靠 `contact_ratio`、`frames`、`slip_pairs`、`floor_mode` 一起判断。

### 10.3 不可比项一览

* `slip_p95_cm` ↔ cm/s 口径的脚滑（差 30 倍标定）；含竖直分量的足部位移；
* `penetration_max_cm` ↔ 全网格穿透、固定 0 平面的脚底高度、按顶点占比的穿透率；
* `jitter` / `finger_jitter` ↔ 加速度口径、RMS 口径、按骨长归一化、逐帧未平均的抖动、上游 `compute_jitter`（差 10 倍）；
* `accel_mean` / `root_accel` ↔ COM 加速度、滤波后加速度；
* `body_tilt_*_deg` ↔ 与重力对齐的腰部倾角（本指标带 4.2348° 的静态偏置）。

### 10.4 勘误：刚体平移的三阶差分（2026-12-01）

本文早先在 §4 写"整体平移不计（刚体平移三阶差分为 0）"。这只有**平移是 ≤2 次多项式**时成立：
常值、线性、二次的平移三阶差分为 0，**正弦起伏不是**。步行时的竖直起伏、手持相机的抖动都是近正弦的，
它们的 `jitter` 不为 0，而且会按 22 个身体关节平均进去。

正确的说法是：`jitter` 对"匀速平移"和"匀加速平移"不敏感，对**起伏**敏感；把躯干抖动与根起伏分开的是
`root_accel`（只取关节 0）与 `accel_mean` 的差，不是"平移不计"。

## 11 外部对齐的下一步（尚未执行）

现状停在"解析正确"，因为再往前一步需要外部真值，而外部真值的取得需要人做决定（选素材、选参照工具、
花时间手工量取）。下面是把 `status` 推到 `externally-validated` 的完整做法，按顺序做即可：

1. **选素材**：3 段脚部全程可见的短片——一段行走、一段转身、一段原地踏步。
   现成候选是任意一组 2–3 s、1080×1920 竖屏的短片——本文量过的那 24 段见
   `docs/design/fps-normalization.md` §6.3 的取素材办法。
2. **外部真值 A（首选，不依赖他人实现）**：把同一片段导出 GLB/NPZ → 在 Blender 里取
   "脚部主导顶点"（与本文同一口径：`lbs_weights` 对 7/10/8/11 的和 > 0.5）→ 逐帧读最低点与
   地面系 (x, z) → 手算出滑移序列与穿地深度。此路只需 Blender，不需要第二套算法。
3. **外部真值 B（对照实现）**：RGBMocap / 上游后处理 / FootMR 对同素材的输出，取其脚滑与接触量。
   若对齐 A 已通过，B 只作为旁证。
4. **统计**：
   * 对 3 段素材算 Spearman 秩相关（本指标 vs 外部量），门槛 **>= 0.8**；
   * 对 `slip_p95_cm` 与 `penetration_max_cm` 拟合比例 `k`（最小二乘，过原点），
     并用 bootstrap（1000 次重采样）给出 `k` 的 95% 置信区间。
5. **落库**：把素材清单、`k`、置信区间、日期写进本节，再把 `flowhmr_core/metrics.py` 的
   `CALIBRATION` 改成 `status="externally-validated"`、`dataset="<素材/工具名>"`、
   `date="<日期>"`、`notes="k=<...> CI=<...>"`。节点报尾与 `summarize()` 的
   `calibration` 段会自动跟随，不需要改别处。
6. **纪律**：Spearman < 0.8、或 `k` 的置信区间跨 1 时**不改状态**；把量到的偏差写进 §10，
   继续标 `analytic-only`。宁可写"不知道"，也不能让一个没量过的比例因子冒充标定。

## 12 如何复核

```bash
# 解析验证套件（27 个用例，约 0.3 s；无模型文件时蒙皮用例自动 skip）
python -m unittest discover -s tests -p "test_metrics_analytic.py" -v

# 双实现互证（19 个用例；有 output/flowhmr/*.npz 时会多跑真实素材）
python -m unittest discover -s tests -p "test_metrics_reference.py" -v
python tests/test_metrics_reference.py          # 打印 §13 的表
```

套件断言的都是本文写下的数：`slip = 100*v/30`、`jitter = c`、`accel_mean = a`（只有根时 `a/22`）、
倾角复原、`penetration = 100*d`、摆动门限是 1.5 m/s 而不是每帧 5 cm、单帧噪点不改地面、
无样本时 slip 是 NaN。任何一条改动都会让对应断言失败——这正是"数值逻辑不许悄悄变"的执行方式。

## 13 双实现互证结论（M1b，2026-11-29；2026-12-01 按新口径重跑）

`tests/test_metrics_reference.py` 按本文的定义另写了一份 NumPy 参考实现：不 import
`flowhmr_core/metrics.py` 的任何函数、不复用它的代码，几何（蒙皮顶点、关节）两边共用
——那部分已由 §12 的解析套件单独锁住，这一节只问"同一批输入下两套算术是不是同一个定义"。
语料：6 段合成（含无 `foot_contacts`、batch=2、T=3）+ 28 段真实导出
（`ComfyUI/output/flowhmr/*.npz` 里还带 `rot6d` 的），共 34 个 motion、306 行比对，容差 1%。
复算：`python -m unittest discover -s tests -p "test_metrics_reference.py" -v`（约 5 s）、
`python tests/test_metrics_reference.py`（打印下表）。

| 指标 | 生产 | 参考 | 相对差 | 判定（取最差的一行） |
|---|---|---|---|---|
| `slip_p95_cm` | 1.6521 | 1.65214 | 0.002% | 一致（rose_v005） |
| `penetration_max_cm` | 0.0039 | 0.00386238 | 0.965% | 一致（token_chain_cachehit） |
| `float_cm` | 0.2167 | 0.216655 | 0.021% | 一致（rose_stage4_contact） |
| `jitter` | 0.000598 | 0.000598326 | 0.055% | 一致（synthetic 1 cm/frame slide） |
| `accel_mean` | 1e-05 | 1.00133e-05 | 0.132% | 一致（synthetic 1 cm/frame slide） |
| `root_accel` | 6e-06 | 5.94353e-06 | 0.941% | 一致（synthetic 1 cm/frame slide） |
| `finger_jitter` | 0.001087 | 0.00108693 | 0.006% | 一致（synthetic 1 cm/frame slide） |
| `body_tilt_median_deg` | 3.2531 | 3.25315 | 0.001% | 一致（audit_roundtrip） |
| `body_tilt_p95_deg` | 4.2348 | 4.23484 | 0.001% | 一致（synthetic three frames） |

计数：306 行 = 一致 306 + 舍入 0 + 定义歧义 **0** + 算错 **0**。

### 13.1 首次互证发现的唯一歧义：偶数样本的中位数（已修）

* **现象**（2026-11-29）：`float_cm` 19 行、`body_tilt_median_deg` 4 行超出 1%，最大 7.80%
  （例：`token_min_coldmin` 的 `float_cm` 生产读 0.1171 cm，教科书读法 0.1270 cm）。
* **原因**：这两行用 `torch.median`，偶数样本取**低中位**；而同一文件里
  `np.median` 走的是**两中位均值**——一份报表里两种中位并存。
* **归因验证**：把参考切到低中位后 23 行全部复现生产值，确认是约定差异、不是算术错误。

### 13.2 决定与改动（已选 B：统一到标准中位）

`flowhmr_core/metrics.py` 新增模块级私有 helper `_median(x)`
= `float(torch.quantile(x.flatten().to(torch.float64), 0.5))`：偶数样本取两中位均值，
与 `numpy.median` 默认一致。三处报告值改用它：

| 改动点 | 原读法 | 现读法 |
|---|---|---|
| `penetration()` 的 `floor`（`floor_mode=motion` 的逐帧地面中位数） | 低中位 | 两中位均值 |
| `penetration()` 的 `float_cm` | 低中位 | 两中位均值 |
| `body_tilt()` 的 `median_deg` | 低中位 | 两中位均值 |

**接触判据不再受中位约定影响**：这里早先还有一条"无 `foot_contacts` 时用 `0.05 * median(step)` 作相对门限"，
2026-12-01 已换成物理速度门限（`swing_speed=1.5` m/s ÷ fps），中位约定与 contact 无关了。

**语料上的位移量**（28 段偶数帧导出，两中位均值 − 低中位）：

| 行 | 最大位移 | 中位位移 |
|---|---|---|
| `float_cm` | 0.011 cm（≈0.11 mm） | 0.0014 cm |
| `body_tilt_median_deg` | 0.111° | 0.010° |

合成用例里位移更大（`synthetic shake`：`float_cm` 3.02 cm、`body_tilt_median_deg` 1.11°）——那段的姿态逐帧乱跳，中位两侧的两个样本本来就相隔很远；真实素材上不会出现这种量级。

**为什么选 B**：报告字段叫"中位数"，就应当符合中位的通常定义（两中位均值），否则对外解释时要额外
声明一个默认约定；而且同一文件里 numpy 路径与 torch 路径并存本身就是内部不一致——两种读法在同一份
报表里没有谁更"原生"。代价只有上面这一列位移量，且局限在偶数帧素材。

### 13.3 `bone_error` 已删除，不再参与互证

2026-11-29 的互证里，28 段真实导出的 `bone_error` 全部落在 2e-5（均值）～1.5e-4（最大）mm，
两套实现相差 30–100% 相对值，但都低于 float32 舍入地板——那一节当时的结论是"这一行不能用现有导出验证"。
2026-12-01 进一步确认它**恒等于 0 是结构性的**（§8）：`rot6d` 被正交化后刚体 FK 保距，`shapes` 两侧同源。
既然没有可测的自由度，这一行连同它的用例一起删掉了，而不是继续用"精度地板"给它留位置。

### 13.4 没被触发的约定

参考实现里还留着一个开关：第 0 帧没有前一帧时，"没有证据证明它动过"（本文读法）还是"借用 0→1 的位移"
（生产做法）。2026-12-01 重跑后 **306 行里仍然没有一行**需要这个开关才能对齐（首帧的脚位移都低于
1.5 m/s 门限）。它留在代码里，是为了下次出现时能被自动命名，而不是被误判成算错。

### 13.5 结论

1. 九行在 1% 内全部独立复现，**没有一处算术错误**；`slip`、`penetration` 与新增的 `finger_jitter`
   在真实素材上也复现。
2. 偶数中位已统一为两中位均值（§13.2），这是 M1b 唯一的定义修正。
3. 2026-12-01 之后口径修正的三处：摆动门限改成 1.5 m/s（§2）、`jitter` 去掉 /10 并限定身体关节（§4）、
   `bone_error` 删除（§8）。三处都有解析用例与双实现用例同时钉住。
