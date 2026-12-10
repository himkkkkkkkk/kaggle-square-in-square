# Final-200 服务器运行演化图

图像基于 `results/server/final_200_snapshot_20261130_170541/`。该快照包含：

- 主运行 `1795970671989337745`：历史记录覆盖第 0–61 代；
- 早期尝试 `1795947743161976964`：历史记录覆盖第 0–4 代，没有被接受的候选；
- 249 份实际保存的候选源码；
- 26 条没有对应源码文件的历史事件；
- 3 份未写入 `history.jsonl` 的源码：早期第 5 代 1 份、主运行第 62 代 2 份。

## 算法组成

![Final-200 算法组成](../../graphic/final_200_algorithm_composition.png)

组成图选择第 0、3、4、10、22、45、46、60 代，展示：

- 第 3 代：对角混合构造、penalty compact 与阶段统计；
- 第 4 代：行错相、超网格、风车、gap、LP 和邻域修复重新组合；
- 第 10、45 代：代码审查带来的两轮明显压缩；
- 第 22 代：角三角与旋转晶格构造；
- 第 46 代：profile-frame 与 snap 网格修复；
- 第 60 代：LP compact、angle-LP、snap 和邻域机制形成的最终实现。

条带仅表示组件及其接入关系，**宽度不代表运行时间或代码占比**。每行使用对应代数最后一份被接受的 champion。

## 算法复杂度

![Final-200 算法复杂度](../../graphic/final_200_algorithm_complexity.png)

复杂度图按候选文件的实际 Python 物理行数统计，包含注释和空行：

- 初始 champion：1,886 行；
- 第 3 代：1,178 行；
- 第 10 代：912 行；
- 第 22 代：2,243 行；
- 第 45 代：1,168 行；
- 第 60 代：2,032 行；
- 首尾净增长约 7.7%，但中间存在显著的扩张与压缩；
- 主运行共有 19 次接受，其中包含每 5 代执行的代码审查。

图中统一显示全部已保存候选，不额外叠加接受标记或 champion 折线。早期尝试和未写入历史的第 62 代候选也进入同一散点图。

## 重新生成

从仓库根目录运行：

```bash
uv run --with matplotlib python code/analysis/plot_final_200_evolution.py
```

脚本：`code/analysis/plot_final_200_evolution.py`。默认输出：

```text
graphic/final_200_algorithm_composition.png
graphic/final_200_algorithm_complexity.png
```

初始源码来自没有接受记录、起始分数相同的 `guided_200_snapshot_20261130_002604` 快照。可通过 `--snapshot`、`--initial`、`--output-dir` 和 `--dpi` 调整输入与输出。
