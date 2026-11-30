## 问题

一句话说清改之前哪里不对：什么输入、什么现象、为什么是 bug 而不是设计。

## 改了什么

行为上的变化，不逐文件列。新增的开关、默认值、会影响已有工作流的地方单独点出来。

## 跑了什么

- `python -m unittest discover -s tests` — 通过 / 哪些用例
- `python tests/gate.py --all` — 每组一行结果
- 需要权重的：哪条链路、哪个片段、看的是什么数

## 清单

- [ ] 没有提交权重、视频、`output/` 或 `__pycache__`
- [ ] 改了节点输入/输出就同步了 `examples/*.json` 与 README 第 3 节
- [ ] 改了行为就写了 CHANGELOG（`Unreleased` 段）
- [ ] 碰了 `third_party/` 的就在 NOTICE 里记了来源与改动
