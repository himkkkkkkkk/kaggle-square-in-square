# 服务器连续演化图：1129 + Full-200 + Final-200

两张图将服务器记录放在同一条连续代数序列中，不划分前后阶段，也不把组成图和复杂度图拼接在一起。

## 统一起点与代数映射

按指定谱系，将 Final-200 的第 0 代直接视作 1129 快照的下一代：

```text
1129 原始第 0–26 代  → 统一第 0–26 代
Final 原始第 0–61 代 → 统一第 27–88 代
Final 原始第 62 代   → 统一第 89 代
```

`parallel_200_snapshot_20261130_132403` 的历史是 Final-200 历史的完全共同前缀，共有候选源码也逐字节一致，因此只计一次，不重复叠加。

1129 的初始源码文件没有单独保存，但其 `population.json` 中 `initial.source_lines = 893`，复杂度图使用该记录作为第 0 代行数。Final 第 0 代的 1,886 行源码来自起始分数相同的 guided Full-200 快照。

## 算法组成

![服务器连续演化算法组成](../../graphic/server_unified_algorithm_composition.png)

组成图选取统一第 1、10、20、26、27、31、37、49、72、73、81、87 代，覆盖：

- 对称搜索、组合构造、PBD 修复与能量松弛；
- 空位重插、L1 旋转、斜层架、缺陷种子和块级角打包；
- 方向场、行模式、gap、LP、angle-LP 和接触角扰动；
- 后续的 mix、角晶格、profile-frame、snap、L-BFGS-B 与代码审查压缩。

条带仅表示组件及其接入关系，宽度不代表耗时或代码占比。每行使用对应关键代最后一份被接受的 champion。

## 算法复杂度

![服务器连续演化算法复杂度](../../graphic/server_unified_algorithm_complexity.png)

复杂度图按实际保存的 Python 文件统计物理行数，包含注释与空行：

- 去重后共 356 份候选；
- 共 91 次接受，其中 1129 为 67 次搜索接受和 5 次审查接受，后续为 9 次搜索接受和 10 次审查接受；
- champion 从统一第 0 代的 893 行变化到第 87 代的 2,032 行，净增长约 127.5%；
- 第 27 代的 1,886 行是 Final 初始 champion，不计入候选接受次数；
- 26 条历史事件没有对应源码文件；4 份已保存源码没有写入 history；
- 所有候选采用同一散点样式，包括统一第 89 代候选；不额外叠加接受标记或 champion 折线。

## 重新生成

从仓库根目录运行：

```bash
uv run --with matplotlib python code/analysis/plot_server_evolution.py
```

如果环境已有 Matplotlib 缓存但无法联网，可使用：

```bash
uv run --offline --with matplotlib python code/analysis/plot_server_evolution.py
```

输出文件：

```text
graphic/server_unified_algorithm_composition.png
graphic/server_unified_algorithm_complexity.png
```
