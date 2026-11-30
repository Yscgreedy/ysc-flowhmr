# 参与 ysc-flowhmr

提 issue 之前先跑一次 **FlowHMR Model Paths**，把报表贴上去；提 PR 之前先读这页。

## 1 环境

- ComfyUI 本体自带 torch / torchvision / numpy / scipy / einops / PyYAML / Pillow，
  插件不锁它们的版本，也不要往 `requirements.txt` 里加。
- 只装插件自己 import 的包：`pip install -r requirements.txt`。
- **权重不入库、不入 PR。** `smplh`、`model.ckpt`、`voxel`、`sam2` 这些都在
  `ComfyUI/models/` 下，仓库里只放代码、文档与测试夹具。

## 2 三件必跑的事

```bash
python -m unittest discover -s tests     # 319 个用例，不需要权重与 GPU
python tests/gate.py --list              # 七组各查什么
python tests/gate.py --all               # 每组一行 pass / skip / fail
```

- 入口只认 `discover -s tests` 这一种写法，原因见 README 11.1。
- 门里每一组都在子进程跑，所以"在门自己的进程里 import 过"不会污染结果。
- `skip` 是素材没到位（没卡、没权重、没 `tests/perf/latest.json`），不是失败；
  真要判断改动有没有用，看到的是 `[pass]` 或 `[fail]`。

改了数值相关的代码（几何、矩阵、度量、seam），必须同时交 `tests/make_golden.py`
重算过的 golden 与 `--check` 的输出；只改注释就不必。

## 3 代码风格

跟着文件里已有的写法走，别引新的抽象层。

- 节点用 V3 schema（`io.Schema` + `io.ComfyNode`），不新增 `INPUT_TYPES` 老式节点。
- 只在真需要时才 import：重模块（torch、cv2、matplotlib、sam2）都在函数里按需 import。
- 不加联网代码。这个插件只读本地文件，跑本地推理；任何下载、上报、检查更新都不收。
- 不留调试 `print`。给用户看的话用一句话说清"哪里不对、怎么办"，别报中间变量。
- 不留死分支、废弃开关、"以后可能有用"的参数。删掉比留着便宜。
- 注释写为什么，不写做了什么。

## 4 版本与 CHANGELOG

- 版本只有一个字符串：`version.py`。`pyproject.toml` 的 `[project] version` 必须
  与它相同（`tests/test_utilities_report.py` 会比对）。
- 行为变了就写 `CHANGELOG.md` 的 `[Unreleased]` 段：Added / Changed / Fixed 三选一。
  发版时把 `Unreleased` 换成 `[x.y.z] - YYYY-MM-DD`，同时改 `version.py` 与
  `pyproject.toml`。

## 5 `third_party/` 的规矩

那是五棵上游源码树，不是我们的代码。

- **不改上游文件。** 需要适配就在 `flowhmr_core/` 的适配器里做。
- 加树、删树、升级到新 commit，都要同时改三处：`third_party/README.md`（来源、许可、
  字节数、删了什么）、`NOTICE.md`（许可表）、README 9.2 的字节表。
- `vggt-omega/` 是 FAIR 非商用研究许可。收进 PR 之前先想清楚这一条会不会让整包
  变成非商用；这也是它随时可以被删掉、改由 `vggt_source` 指过去的原因。

## 6 提交

- 一条提交只做一件事。消息用祈使句、说清行为：`Add ...`、`Fix ...`、`Remove ...`、
  `Make ...`、`Use ...`、`Bump ...`。
- 不要提交 `__pycache__`、`output/`、`tests/perf_history.jsonl`、`*.part.npz`。
- PR 描述写三行：问题、行为变化、跑了什么。不要逐文件复述 diff。

## 7 许可

提交即表示你同意按仓库的 Apache-2.0 授权你的改动；`third_party/` 下的代码仍归上游，
按各目录的 `LICENSE` 走。
