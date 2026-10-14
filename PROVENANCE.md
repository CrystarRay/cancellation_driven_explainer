# Provenance

迁移日期：2026-10-13。

旧项目只作为只读来源；本仓库使用独立 Git 分支 `exp/sampling-cliff-pilot`。

## 代码来源

- 原 QIEA-TGX commit：`8793d95bacd39881ca66ca45cdea90b1c272968f`
- TGAT `graph.py` SHA256：`0b95322731dbea29cdc5ab7cffd71fa01a06a4cab1659210892653782a4b8e35`
- TGAT `module.py` SHA256：`b0a67ac4c825414f2c9c1768804e45f10d72a20de29f78f7e607127e6cf45dea`

只迁入 TGAT 模型定义和 package `__init__.py`。旧搜索器、explainer、campaign、结果与
TGN frozen-memory oracle 均未迁入。

## Wikipedia 资产

| 本地文件 | SHA256 |
|---|---|
| `events.csv` | `86f92cf7dc24dc7c89e7863e70e9e330f3b460392beb3fb83c059859af336986` |
| `edge_features.npy` | `f601ac36dfaafdd78759d174611204a0660be70c93aa16f30edb56a7bc642b53` |
| `node_features.npy` | `85f2054b5fe9d76188a5bf014232c81a64b3ffedb5a146ff30e1daa71215278b` |
| `tgat_wikipedia_best.pth` | `51d30740236340bcd5d3a755e790022661cdcd5548357b724121bc06e4a9a4dc` |

事件 ID 连续且从 1 开始；edge feature shape 为 `(157475, 172)`，第 0 行是 padding。
数据二进制文件由 `.gitignore` 排除，但每次实验输出都会再次记录 hash。

## 明确未复用的旧实现

旧 cleaner pipeline 的 neighbor finder 使用 oldest/prefix-K，并含边界 off-by-one；QIEA 原生
`edge_idx_preserve_list` 又是在 Top-k 截断后才过滤。两者都不符合本实验的历史反事实语义。
因此本仓库只复用 frozen model/data 等工程资产。统一 history-intervention overlay 是为本项目的
controlled diagnostic experiment 单独实现的，不把旧 Operation-Aware 工作作为本研究的概念基础。
