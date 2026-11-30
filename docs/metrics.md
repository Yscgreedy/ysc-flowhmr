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
| `date` | `2026-11-29` | 最近一次确认解析验证通过的日期 |
| `source` | `docs/metrics.md` | 本文是唯一定义 |
| `notes` | `closed forms on synthetic motion; no external tool comparison yet` | — |
| 验证入口 | `python -m unittest discover -s tests -p "test_metrics_analytic.py" -v` | 24 个用例 |

## 0 这张表怎么读

指标全部只读 motion dict（`rot6d` / `shapes` / `trans` / `foot_contacts` / `fps`），
不写回任何东西，所以 Metrics 节点可以挂在任意分支上。三个约定：

1. **长度**：世界单位是米，`0.1` 就是 10 cm；滑移与穿透按 cm 上报，骨骼按 mm，倾角按度。
2. **时间**：所有时间量都从调用方给的 `fps` 推出来，没有任何一处读源视频帧率（见 §10 的 DP-FPS 偏差）。
3. **平均**：`jitter` / `jerk` / `root_accel` 是"差的范数的算术平均"，不是 RMS。

## 1 采样与时间口径

| 量 | 用在哪 | 窗口 |
|---|---|---|
| `fps` | `slip` 的 `100*fps/30` 归一化；`jitter` 的 `fps^3`；`jerk` / `root_accel` 的 `fps^2`；`seconds = frames/fps` | 整段一个值 |
| 帧数 `T` | `slip` 用相邻帧对（`T-1` 个）；`jitter` 需要 `T>=4`，样本 `T-3` 个；`jerk` 样本 `T-2` 个；穿透、倾角、骨骼逐帧全用 | 整段 |
| contact 门限 | `threshold=0.5`（概率）、`floor_tol=0.05` m（离地）、`swing_speed=0.05` m/帧（摆动） | 每帧每脚 |
| 地面 | `auto` = 全片足部最低点的 5% 分位；`fixed` = 节点 `floor`；`motion` = Foot Contact IK 写的逐帧地面 | 整段 / 逐帧 |

**没有任何重采样。** 传入 `fps` 只改时间标定，不改帧。

## 2 slip_p95_cm —— 脚滑

* **定义**：同一只脚点在相邻两帧都被判为"着地"时，它在地面平面（x/z）上走过的距离。
* **公式**：
  * 脚点 = 关节 `7, 10, 8, 11`（左踝、左趾、右踝、右趾），取 `(x, z)` 两轴；
  * `s_t = || p_t - p_(t-1) ||_xz * 100 * fps / 30`（单位：cm / (1/30 s)）；
  * 样本集 = 两端 contact 都为真的帧对；`p95 = quantile(samples, 0.95)`（线性插值），同时给 `mean` / `max`；
  * 上报保留 4 位小数。
* **解析真值**：以 v m/s 匀速滑移、全程着地 → 每帧位移 `v/fps`，乘 `100*fps/30` 后 **恒等于 `100*v/30`**，
  与 fps 无关（24 / 30 / 60 fps 同值）。0 位移 → 0。
  注意这是 **fps 报对**时的性质：当前实现把结果 fps 盖成 30，读数是真值的 `30/F` 倍，见 §10.1 的勘误。
* **单位**：cm，具体是"30 fps 下的单帧位移"（见下面的单位陷阱）；上报 4 位小数。
* **单位陷阱**：`cm` 指"30 fps 下的一帧位移"，**不是 cm/s**。要换成速度乘 30：3.33 cm 的读数 = 1 m/s 的滑移。
* **已知偏差**：
  * 只看 x/z，纯竖直方向的滑移读 0；
  * `contact_mask` 会把单帧位移 > `swing_speed`（5 cm）的脚判为摆动：30 fps 下等价于 **1.5 m/s 以上的滑移被整体丢弃**（读 0，不是读小）；
  * 只统计相邻帧对，抬脚换位置（step）不计入——这是有意的，但也意味着"每次接触都在挪"的脚被低估；
  * 概率门限 0.5 加两个几何门，读数必须连着 `contact_ratio` 一起看。
* **不可比项**：cm/s 计的外部件脚滑；包含竖直分量的 3D 足部位移；按接触段而不是按帧对统计的实现。

## 3 penetration_max_cm / float_cm / floor_m —— 穿地

* **定义**：脚部蒙皮最低点在支撑面以下的深度（`penetration`），以及整段相对支撑面的中位高度（`float_cm`）。
* **公式**：
  * 脚部顶点 = `lbs_weights[:, [7,10,8,11]].sum(-1) > 0.5`（neutral SMPL-H 上 **508 / 6890** 个）；
  * 逐帧 `low_t = min_v y_v(t)`（LBS 用 `rot6d` / `shapes` / `trans`，按 `VERTEX_CHUNK=96` 帧分块）；
  * `auto`：`floor = quantile(low, 0.05)`（整段展平，含 batch）；`fixed`：直接用节点给的米值；`motion`：逐帧地面张量；
  * `depth_t = max(floor - low_t, 0)`；`penetration_max_cm = 100 * max_t depth_t`；
  * `float_cm = 100 * median_t(low_t - floor)`（负 = 整体下沉，正 = 整体悬空）；
  * `penetration_frames_over_1cm` / `penetration_frames` 分别数 `depth>1cm` / `depth>0` 的帧；
  * `floor_m = round(floor, 4)`（`auto` / `fixed`）或逐帧地面的中位数（`motion`）。
* **单位**：`penetration_max_cm` / `float_cm` 是 cm，`floor_m` 是米（世界单位）；上报 4 位小数。
* **解析真值**：把平面钉在静止姿势的足部最低点，整体下移 d → `penetration_max_cm = 100*d`、`float_cm = -100*d`；
  上移 d → 穿透 0、`float_cm = +100*d`（`clamp_min(0)` 生效）；完全静止 → 0 / 0（5% 分位就是那个最小值）。
* **已知偏差**：
  * 只蒙脚部主导顶点：手撑地、膝/臀穿地**不在**统计内；
  * `auto` 地面跟着素材走：整段下沉会被当成"地面更低"，只有低于 5% 分位的部分才算穿透；
  * 需要一次蒙皮（比别的行贵），只算子集，但长片上仍按 `VERTEX_CHUNK` 分块；
  * `floor_mode=auto` 的绝对高度没有物理意义，只有相对量有意义。
* **不可比项**：全网格穿透（含手、膝、自穿）；固定 0 平面的"脚底绝对高度"；按顶点百分比而不是按厘米的穿透率。

## 4 jitter —— 三阶抖动

* **定义**：关节位置三阶前向差分（加加速度）的范数平均，再乘 1/10 的归一化。
* **公式**：`J_t = || p_(t+3) - 3p_(t+2) + 3p_(t+1) - p_t ||`（逐关节，double 计算）；
  `jitter = mean(J_t) * fps^3 / 10`，单位写作 `m/s^3`，保留 6 位小数。
* **解析真值**：`p(t)=c*t^3/6` 时四点差分恒为 `c*h^3`（`h=1/fps`），故 `jitter = c/10`，与 fps 无关
  （同样以 fps 报对为前提；盖成 30 时读数是 `(30/F)^3` 倍，见 §10.1）。
* **已知偏差**：
  * `/10` 是为了跟上游 `evaluation/metrics.compute_jitter` 的数值对齐而保留的，**不是裸的三阶差分**；
  * 是范数平均不是 RMS，冲击帧会被平均掉；
  * 逐关节独立算再平均：整体平移不计（刚体平移三阶差分为 0），单关节抖动按 1/52 稀释；
  * `fps` 错报的放大是三次方（60 fps 素材按 30 上报 → 8 倍）。
* **不可比项**：加速度口径的 jitter、按骨长归一化的 jitter、RMS 口径、逐帧而非整段平均的 jitter。

## 5 jerk —— 二阶抖动

* **定义 / 公式**：`A_t = || p_(t+2) - 2p_(t+1) + p_t ||`，`jerk = mean(A_t) * fps^2`（`m/s^2`）。
* **解析真值**：`p(t)=a*t^2/2` → 二阶差分恒为 `a*h^2`，`jerk = a`；
  只有根关节动时 `jerk = a/52`（其余关节贡献 0，均值按 52 个关节摊）。
* **已知偏差**：含根关节，走/跑的根位移会主导该行；与 `root_accel` 的差就是"身体相对根的抖动"。
* **不可比项**：以顶点加速度计的平滑度；按秒归一化到骨长的 jerk。

## 6 root_accel —— 根加速度

* **定义 / 公式**：同一个二阶模板只取关节 0：`root_accel = mean(||A_t^(0)||) * fps^2`（`m/s^2`）。
* **解析真值**：`p(t)=a*t^2/2` 的根 → `root_accel = a`（不摊 52）。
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

## 8 bone_error_mean_mm / bone_error_max_mm —— 骨骼形变

* **定义**：当前姿势下逐骨长度与"同一 betas 塑形后的静止骨架"逐骨长度之差。
* **公式**：`L_posed = || j_child - j_parent ||`（`body.joints(rot6d, shapes, trans)`，double），
  `L_rest` 来自 `j_template + blend_shapes(betas, j_shapedirs)`；`error = |L_posed - L_rest| * 1000`（mm），
  51 根骨 × 全帧取均值与最大值，保留 6 位小数。
* **解析真值**：静止姿势与任意刚体运动（随机旋转 + 随机平移）都必须是 0；实测噪声地板 `max ≈ 2e-6 mm`（float32 舍入）。
* **已知偏差**：两侧用同一个 `betas`，所以**对 shape 向量错误完全盲**（betas=1 也读 0）——
  这一行只回答"上游有没有把骨架掰坏"，不回答"体型对不对"；顶点级塌陷、自穿、关节限位都不在统计内。
* **不可比项**：与参考骨架比对的骨长误差；蒙皮后的边长误差。

## 9 其余上报字段

| 字段 | 含义 |
|---|---|
| `frames` / `seconds` | 帧数 / `frames/fps` |
| `batch` | motion 的 batch |
| `fps` | 调用方传入并回显的帧率 |
| `floor_mode` | `auto` / `fixed` / `motion` |
| `contact_ratio` | contact 掩码里为真的比例（4 个脚槽） |
| `relative`（可选，带参考时） | 每行相对参考的 `delta` 与 `percent`，两侧用同一地面 |
| `calibration` | §0 的状态块，原样来自 `CALIBRATION` |

## 10 已知偏差与不可比项汇总

### 10.1 对 `fps` 的敏感度（跨 lane 依赖：F0 帧率口径）

所有时间量都取自 `motion["fps"]`。PLAN §2 的 **DP-FPS** 指出：结果 fps 目前直接取
`model.fps`（`nodes/motion.py`），全链路没有一处读源视频帧率。所以在 F0（task-9）
修好之前，源帧率 F 不是 30 的素材会这样偏（`读数 / 真值`，实测见
`docs/design/fps-normalization.md` §1.1–1.2）：

| 行 | 读数 / 真值 | 60 fps | 24 fps |
|---|---|---|---|
| `slip_p95_cm` | `30/F` | 0.500（低报 2×） | 1.250（高报 1.25×） |
| `jitter` | `(30/F)^3` | 0.125（低报 8×） | 1.9531（高报 1.95×） |
| `jerk` / `root_accel` | `(30/F)^2` | 0.250（低报 4×） | 1.5625（高报 1.56×） |
| `seconds`（时长读数） | `F/30` | 2.0（报长一倍，播放 0.5×） | 0.8（播放 1.25×） |

**勘误（2026-11-29，对照 `docs/design/fps-normalization.md` §1.3）**：本文早先写
`slip_p95_cm` 在"60 fps 素材按 30 上报时**不变**"，并不成立。那一行只在 **`fps` 已经报对**
时才成立——那时 `100*fps/30` 与每帧位移里的 `1/fps` 正好抵消，读数与采样率无关
（§2 的"与 fps 无关"说的是这个性质，`tests/test_metrics_analytic.py` 也是显式传入真实 fps 才锁住它）。
当前实现把结果 fps 直接盖成 30，`fps_used/fps_true = 30/F`，所以 slip 的真实偏差是 **`30/F` 倍**：

* 60 fps 素材 → 低报 2×（1 m/s 的滑移读 1.6667 cm，应 3.3333 cm）；
* 24 fps 素材 → 高报 1.25×（读 4.1667 cm，应 3.3333 cm）。

**"归一化让 slip 与采样率无关"是 fps 修好之后的性质，不是现在的行为。** 判断滑移之前先确认
`motion["fps"]` 是源帧率；在 F0 落地前，跨帧率比较滑移必须先乘 `F/30` 还原。

三次方的结论不变：`jitter` 仍是 `(30/F)^3`（60 fps 低报 8×、24 fps 高报 1.95×），
`jerk` / `root_accel` 仍是 `(30/F)^2`。这两行不受本次勘误影响——它们的 `fps` 因子
本来就没有和逐帧位移抵消的项，所以从第一天起就是 `30/F` 的幂。

读数异常放大/缩小时先查 `fps`，不要先怀疑后处理。

### 10.2 会**静默读 0** 的情形

| 情形 | 读数 |
|---|---|
| 单帧脚位移 > 5 cm（30 fps 下 > 1.5 m/s 的滑移） | `slip_* = 0` |
| 整段没有任何一对两端着地的帧 | `slip_* = 0` |
| 帧数 < 4 | `jitter% / `jerk% / `root_accel = 0` |
| 静止片 | 穿透 / 浮空 / 平滑度全 0（这是对的，不是缺测） |

"读 0"与"真的没问题"必须靠 `contact_ratio`、`frames`、`floor_mode` 一起判断。

### 10.3 不可比项一览

* `slip_p95_cm` ↔ cm/s 口径的脚滑（差 30 倍标定）；含竖直分量的足部位移；
* `penetration_max_cm` ↔ 全网格穿透、固定 0 平面的脚底高度、按顶点占比的穿透率；
* `jitter` ↔ 加速度口径、RMS 口径、按骨长归一化、逐帧未平均的抖动；
* `jerk` / `root_accel` ↔ COM 加速度、滤波后加速度；
* `body_tilt_*_deg` ↔ 与重力对齐的腰部倾角（本指标带 4.2348° 的静态偏置）；
* `bone_error_*_mm` ↔ 与参考骨架比对的骨长误差（本指标只看自洽）。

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
# 解析验证套件（24 个用例，约 0.2 s；无模型文件时蒙皮用例自动 skip）
python -m unittest discover -s tests -p "test_metrics_analytic.py" -v

# 同一进程里直接跑
python tests/test_metrics_analytic.py -v
```

套件断言的都是本文写下的数：`slip = 100*v/30`、`jitter = c/10`、`jerk = a`（只有根时 `a/52`）、
倾角复原、`penetration = 100*d`、静止姿势骨骼误差 ≈ 0、静止姿势倾角 4.2348°。
任何一条改动都会让对应断言失败——这正是"数值逻辑不许悄悄变"的执行方式。

## 13 双实现互证结论（M1b，2026-11-29；同日修订：偶数中位已统一）

`tests/test_metrics_reference.py` 按本文的定义另写了一份 NumPy 参考实现：不 import
`flowhmr_core/metrics.py` 的任何函数、不复用它的代码，几何（蒙皮顶点、静止骨架、关节）两边共用
——那部分已由 §12 的解析套件单独锁住，这一节只问"同一批输入下两套算术是不是同一个定义"。
语料：3 段合成 + 28 段真实导出（`ComfyUI/output/flowhmr/*.npz` 里还带 `rot6d` 的），
共 31 个 motion、310 行比对，容差 1%。复算：
`python -m unittest discover -s tests -p "test_metrics_reference.py" -v`（约 1.7 s）、
`python tests/test_metrics_reference.py`（打印下表）。

| 指标 | 生产 | 参考 | 相对差 | 判定（取最差的一行） |
|---|---|---|---|---|
| `slip_p95_cm` | 1.6521 | 1.65214 | 0.002% | 一致（rose_v005） |
| `penetration_max_cm` | 0.0039 | 0.00386238 | 0.965% | 一致（token_chain_cachehit） |
| `float_cm` | 0.2167 | 0.216655 | 0.021% | 一致（rose_stage4_contact） |
| `jitter` | 8.8e-05 | 8.80215e-05 | 0.024% | 一致 |
| `jerk` | 1.4e-05 | 1.44822e-05 | 3.33% | 一致（被 6 位小数分辨率限制，非真实差异） |
| `root_accel` | 6e-06 | 5.94353e-06 | 0.941% | 一致 |
| `body_tilt_median_deg` | 3.2531 | 3.25315 | 0.001% | 一致（audit_roundtrip） |
| `body_tilt_p95_deg` | 4.2348 | 4.23484 | 0.001% | 一致 |
| `bone_error_mean_mm` | 0 | 2.0e-07 | — | 一致（精度地板 < 1e-3 mm） |
| `bone_error_max_mm` | 1.39e-4 | 2.07e-4 | 32.7% | 一致（精度地板 < 1e-3 mm） |

计数：310 行 = 一致 250 + 精度地板 59 + 舍入 1 + 定义歧义 **0** + 算错 **0**。

### 13.1 首次互证发现的唯一歧义：偶数样本的中位数

* **现象**：`float_cm` 19 行、`body_tilt_median_deg` 4 行超出 1%，最大 7.80%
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

**接触阈值也同步**：`contact_mask` 在没有 `foot_contacts` 的分支里用
`0.05 * median(step)` 作相对门限。它不是报告值，但同属"一个模块一种约定"。改动前做了 A/B：
32 个无概率 motion（28 段真实导出 + 4 段合成），**接触掩码与全部上报行 0 变化**，因此同步改成
`_median(step)`，注释里写明。

**语料上的位移量**（28 段偶数帧导出，两中位均值 − 低中位）：

| 行 | 最大位移 | 中位位移 |
|---|---|---|
| `float_cm` | 0.011 cm（≈0.11 mm） | 0.0014 cm |
| `body_tilt_median_deg` | 0.111° | 0.010° |

合成用例里位移更大（`synthetic shake`：`float_cm` 3.02 cm、`body_tilt_median_deg` 1.11°）——那段的姿态逐帧乱跳，中位两侧的两个样本本来就相隔很远；真实素材上不会出现这种量级。全语料 310 行里只有 59 行数值移动（`float_cm` 29 行、`body_tilt_median_deg` 30 行），其余 251 行逐位不变。

**为什么选 B**：报告字段叫"中位数"，就应当符合中位的通常定义（两中位均值），否则对外解释时要额外
声明一个默认约定；而且同一文件里 numpy 路径与 torch 路径并存本身就是内部不一致——两种读法在同一份
报表里没有谁更"原生"。代价只有上面这一列位移量，且局限在偶数帧素材。

**复核**：310 行重跑，`float_cm` 最大相对差 7.80% → **0.021%**，
`body_tilt_median_deg` 1.71% → **0.001%**，定义歧义行 23 → **0**；
`tests/test_metrics_reference.py` 里新增 `EvenMedian` 两个用例，把 [1, 2, 3, 4] → 2.5 钉死。

### 13.3 `bone_error` 在真实语料上是噪声，验不了

28 段真实导出的 `bone_error` 全部落在 2e-5（均值）～1.5e-4（最大）mm，两侧实现相差 30–100%
相对值，但**都低于 float32 舍入地板**：本语料没有任何一段骨架被故意破坏，这一行量到的是舍入而不是损伤。
两套实现的差来自静止骨架的精度（生产在 float32 里做 `blend_shapes`，参考在 float64 里做），
用生产的 torch 静止骨架复算可逐位复现生产值。
结论：`bone_error` **不能**用现有导出验证，它的真实测试是 §12 的静止/刚体用例；另外 §8 的
"噪声地板 ≈2e-6 mm"只在 `betas=0` 时成立，`betas≠0` 时浮点塑形把它抬到 ~1e-4 mm 量级。

### 13.4 没被触发的约定

参考实现里还留着一个开关：第 0 帧没有前一帧时，"没有证据证明它动过"（本文读法）还是"借用 0→1 的位移"
（生产做法）。本语料 31 个 motion **没有一行**需要这个开关才能对齐（首帧的脚位移都低于 5 cm 门限）。
它留在代码里，是为了下次出现时能被自动命名，而不是被误判成算错。

### 13.5 结论

1. 十行在 1% 内全部独立复现，**没有一处算术错误**；`slip` 与 `penetration` 的
   接触/顶点口径在真实素材上也复现。
2. 偶数中位已统一为两中位均值（§13.2），这是 M1b 唯一的定义修正。
3. `bone_error` 等待一份"故意破坏骨架"的素材，否则它永远只能靠解析用例兜底。
