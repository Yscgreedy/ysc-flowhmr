# 独立 venv 指引（可选，自担风险）

> **插件只认 `requirements.txt` 的区间，不承诺支持任何一套具体组合。** 本文给出的是
> 在本机实测过"能装上"的一条路径，不是支持矩阵；出了问题请先回到宿主解释器复现，
> 再判断是不是 venv 引入的。删掉本文与 `requirements-resolved.txt` 不影响任何节点。

## 1 什么时候值得这么做

值得：

- 你只想让这个插件的依赖跟 ComfyUI 宿主解耦，尤其是 **torch 的 CUDA 变体**。宿主那套
  torch 是便携包选的（本机 `2.9.1+cu130`），你换不了它，也不想为它降级驱动。
- 宿主 `python/` 目录被别的插件或启动器升级动过，你想有一份能自己回滚的环境。
- 你想按 `requirements-resolved.txt` 钉死版本做可复现的对比实验。

不值得：

- 你只是缺一个包。宿主的 `python -m pip install` 更省事，风险是可能动到 ComfyUI 自己的依赖。
- 你想两套环境共用一个 `site-packages`（`--system-site-packages`）。见 §6.3。

## 2 为什么需要独立 venv

`requirements.txt` 里**没有 torch**：插件不锁 torch，用的是 ComfyUI 装好那份。于是
"插件能不能跑"这件事，一半取决于宿主 ComfyUI 的 torch 版本与 CUDA 变体，而宿主那套
由便携包/启动器决定。独立 venv 的唯一实质收益就是把这半件事拿回到你手里——代价是
torch 的 1.7 GiB 轮子和约 2.7 GB 的解包体积要你自己出一份。

## 3 用哪套 python

跟宿主同大版本、同位数，否则 torch 的 cp313 轮子装不上：

| 项 | 本机实测值 | 要求 |
| --- | --- | --- |
| 解释器 | `E:\ComfyUI-aki-v3\python\python.exe` | 3.13.x，64-bit |
| 版本 | `3.13.11 (MSC v.1944 64-bit AMD64)` | 与 `torch` 轮子的 `cp313` 对齐 |
| venv 工具 | `python -m venv`（自带）/ `uv 0.12.23`（可选） | 不必装新工具 |

用哪个 python 建 venv 都行，但**必须是 3.13 的那一个**：3.12 建的 venv 里，
`torch==2.9.1+cu130` 没有对应轮子，pip 会退到源码编译或直接失败。

## 4 装：先 torch，再插件依赖

```bat
:: 1) 建 venv（路径随你，别建在插件目录里）
E:\ComfyUI-aki-v3\python\python.exe -m venv E:\venvs\flowhmr
E:\venvs\flowhmr\Scripts\python.exe -m pip install --upgrade pip

:: 2) torch 三件套：必须带 --index-url，PyPI 上没有 +cu130 这个本地版本号
E:\venvs\flowhmr\Scripts\python.exe -m pip install ^
  torch==2.9.1+cu130 torchvision==0.24.1+cu130 torchaudio==2.9.1+cu130 ^
  --index-url https://download.pytorch.org/whl/cu130

:: 3) 插件依赖，二选一
::    a. 钉具体版本（本次解析快照）
E:\venvs\flowhmr\Scripts\python.exe -m pip install -r requirements-resolved.txt
::    b. 只要区间
E:\venvs\flowhmr\Scripts\python.exe -m pip install -r requirements.txt
```

两个 `-r` 的差别：

- `requirements-resolved.txt`：2026-11-30 在 3.13.11 上解析出的 15 个具体版本
  （7 个直接依赖 + matplotlib 的 8 个传递依赖），可复现性最好，但钉的是**索引最新**。
- `requirements.txt`：区间。装出来的是"今天的最新"，与前者通常一致，但换天就变。

验证装对了（三条都要过）：

```bat
E:\venvs\flowhmr\Scripts\python.exe -c "import sys;print(sys.version)"
E:\venvs\flowhmr\Scripts\python.exe -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
E:\venvs\flowhmr\Scripts\python.exe -c "import numpy,scipy,einops,yaml,PIL,cv2,matplotlib;print(numpy.__version__,scipy.__version__,cv2.__version__)"
```

第二条必须打印 `2.9.1+cu130 13.0 True <你的显卡名>`。打印 `None` / `False` 就是拿错了
轮子（见 §6.1）。想复现"本机已验证组合"而不是"索引最新"，按
`requirements-resolved.txt` 里"本机"那一列装。
（注：`matplotlib` 只有 plot 节点用，缺了不影响主线；`sam2` 与 `flash_attn` 不在
requirements 里，见 §6.5。）

## 5 怎么让 ComfyUI 用这套环境

ComfyUI 是普通 Python 程序，**用 venv 的解释器启动它就是指向 venv**：

```bat
cd /d E:\ComfyUI-aki-v3\ComfyUI
E:\venvs\flowhmr\Scripts\python.exe main.py --listen 127.0.0.1 --port 8188
```

- 绘图启动器：把「Python/解释器路径」那一项改成 `E:\venvs\flowhmr\Scripts\python.exe`，
  工作目录仍指向 `ComfyUI\`；启动器自带的依赖检查可能报"缺包"，忽略即可。
- 不要用 `PYTHONPATH` 或 `--system-site-packages` 把两套环境拼起来（§6.3）。
- 自定义节点、权重目录、`output/` 都不变：它们相对 ComfyUI 根目录，跟哪个解释器无关。
- 端口冲突时换 `--port`；同时跑宿主与 venv 两份 ComfyUI 要分端口，显存也会互相挤。

## 6 常见坑

### 6.1 torch 的 cu 变体与驱动

- **装错变体的症状**：`torch.version.cuda` 不是 `13.0`，或 `torch.cuda.is_available()`
  是 `False`，或 import 时报 `CUDA driver version is insufficient for CUDA runtime version`。
  直接 PyPI 装 `torch`（不带 `--index-url`）拿到的不是 `+cu130` 这一份，这是最常见的一步。
- **驱动**：`+cu130` 轮子自带 CUDA 运行时，**不需要**装 CUDA Toolkit，需要的是够新的显卡驱动。
  本机驱动 `621.40`（RTX 4060 Laptop，8188 MiB）跑得通。驱动太老只能升驱动，跟 pip 无关。
- **8 GB 显存**：换 venv 不改变显存预算，`tests/perf/latest.json` 那套数仍然是宿主的结论。

### 6.2 opencv 与 ComfyUI 的冲突

`import cv2` 的供给方在 pocket 包里是 `opencv-contrib-python-headless 4.13.0.90`，
而 `requirements.txt` 写的是 `opencv-python`——**两个不同的发行版，同一个 `cv2` 包名**。
所以：

- 宿主解释器里 `pip list` 看不到 `opencv-python` 是**正常**的；`cv2.__version__` 是 `4.13.0`。
  `requirements-resolved.txt` 里那行 `opencv-python==4.14.0.94` 是本机**没有**装的发行版，
  别照它往宿主里装。
- venv 里想跟宿主保持一致（无 Qt、不弹窗、体积小）就把第 3 步换成
  `pip install opencv-contrib-python-headless==4.14.0.94`（该版本在索引里存在）。
- 同一个环境里同时有 `opencv-python` 与 `*-headless` 时，后装的会覆盖前者的 `cv2`；
  pip 自己也会在下一次 install 时冲突。症状是某个 `cv2` 函数"突然不存在"或 Qt 插件报错。

### 6.3 空间混装（`--system-site-packages` / `PYTHONPATH`）

两套 `site-packages` 叠在一起时，`cv2`、`numpy` 这类带编译产物的包会一半来自宿主、
一半来自 venv：典型报错是 `numpy.core.multiarray failed to import`、
`module compiled against API version 0x15 but this version of numpy is 0x12`。
venv 就让它干净隔离，不要混。

### 6.4 numpy 2.x

`requirements.txt` 写 `numpy>=1.23,<3`，宿主跑 `2.3.5`，解析快照钉 `2.5.5`——都在区间内。
numpy 1.x 与 2.x 的 C-ABI 不兼容，混装（§6.3）比版本本身危险得多；只在一个环境里装一份就没事。

### 6.5 requirements 里没有的东西

- `sam2`：官方无 PyPI 发行版，与 `sam2.1_hiera_small.pt` 一起从 SAM 2 发布页拿；
  只有 SAM 2.1 三个节点用得上，走源码树导入，不占 pip 依赖。
- `flash_attn`：可选加速，缺了自动退回 `torch` SDPA，功能不变。
- 权重（`flowhmr_latest.ckpt` 等）跟 venv 无关，仍在 `ComfyUI/models/`。

### 6.6 体积与清理

`torch/` 解包后约 `2.7 GB`（本机实测），整套 venv 按 5 GB 预留。删 venv 目录即可回滚，
不会在仓库里留下任何东西——本仓库已经把 `.venv/` 写进 `.gitignore`。

## 7 本文件的验证记录（2026-11-30）

| 项 | 值 |
| --- | --- |
| 解析工具 | `pip 25.3` / CPython `3.13.11` MSC v.1944 64-bit win_amd64 |
| 解析命令 | `python -m pip install --dry-run --ignore-installed --only-binary=:all: --report report.json -r requirements.txt` |
| 解析结果 | 15 个包（7 直接 + 8 传递），全部 wheel，0 个 sdist |
| 下载验证 | 15/15 成功，`111,158,419` 字节（≈106 MiB），临时目录已删除 |
| torch 变体 | `torch-2.9.1+cu130-cp313-cp313-win_amd64.whl` 1,862,084,212 B（≈1.73 GiB）+ `torchvision 0.24.1+cu130` 8,946,081 B，均从 `download.pytorch.org/whl/cu130` 取回 |
| 没验的 | 没有真的建 venv 跑过节点；"装得上"不等于"跑得对" |

想重新解析（换机器 / 索引前进了）：

```bat
python -m pip install --dry-run --ignore-installed --only-binary=:all: --report report.json -r requirements.txt
```

## 8 边界

- 插件只在 `requirements.txt` 的区间上做兼容承诺；本文与 `requirements-resolved.txt`
  是**参考实现**，不构成支持。
- 本仓库的测试（`python -m unittest discover -s tests`、`python tests/gate.py --all`）
  是在宿主解释器上跑的；venv 里的结果需要你自己复验。
- 所有下载都发生在你执行上面的命令时；插件代码本身不联网。
