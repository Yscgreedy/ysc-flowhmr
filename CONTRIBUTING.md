# 参与 ysc-flowhmr

提 issue 之前先跑一次 **FlowHMR Model Paths**，把报表贴上去。

## 1 必跑检查

```bash
python -m unittest discover -s tests
python tests/gate.py --all
```

入口只认 `discover -s tests`（部分环境 `site-packages` 存在同名 `tests` 包）。改了数值相关代码（几何、矩阵、度量、seam），同步提交 `tests/make_golden.py --check` 输出。

## 2 代码风格（机器检查之外的判断）

- 跟着文件里已有的写法走，不引入新抽象层、死分支或“以后可能有用”的参数。
- 注释写为什么，不写做了什么。
- `third_party/` 下为上游源码树，不在其中直接改代码，适配留在 `flowhmr_core/`。
- `third_party/vggt-omega/` 为 FAIR 非商用研究许可；引入或改动上游树前确认许可对整包商用属性的影响。

## 3 提交与许可

- 单次提交只做一件事，使用祈使句（`Add ...` / `Fix ...` / `Remove ...`）；PR 描述写清问题、行为变化与验证命令。
- 行为变更记录在 `CHANGELOG.md` 的 `[Unreleased]`。
- 提交即表示同意按仓库 `Apache-2.0` 授权改动；`third_party/` 沿用各自目录的 `LICENSE`。
