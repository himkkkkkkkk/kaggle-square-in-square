# 算法演化图像

图像基于 `results/contrastive_evolution/run_20261204_020921/` 的 20 轮运行记录，由高分辨率 PNG 和可复现脚本组成。

## 关键代数的算法组成

![不同迭代次数中的算法组成](../../graphic/algorithm_composition_by_generation.png)

选择第 0、1、3、4、14、18、20 代，依次展示结构构造、旋转网格、行旋转、小间隙定向种子、bridge 专用入口、残差旋转网格和 LP 优先调度等机制的接入。

条带仅表示 champion 的组件及其接入关系，**宽度不代表运行时间或代码占比**。每一行使用对应关键代最后一份被接受的候选源码。

## 不同迭代次数中的算法复杂度

![不同迭代次数中的算法复杂度](../../graphic/algorithm_complexity_by_generation.png)

- 散点：全部 80 份原始候选，按文件实际物理行数统计，包含注释与空行；
- 图中统一显示所有候选，不额外叠加接受标记或 champion 折线；
- 图面仅保留散点、坐标轴和网格；
- 初始 517 行，第 20 代 accepted champion 为 1,133 行，增长约 119.1%；
- 空或截断响应通常保存为 1 行，因此图中保留了这些低行数离群点；
- 不包含该轮运行结束后的手工清理、异常修复和后续新增构造。

## 重新生成

从仓库根目录运行：

```bash
uv run --with matplotlib python code/analysis/plot_evolution.py
```

脚本：`code/analysis/plot_evolution.py`。默认输出：

```text
graphic/algorithm_composition_by_generation.png
graphic/algorithm_complexity_by_generation.png
```

可通过 `--run-dir`、`--initial`、`--output-dir` 和 `--dpi` 调整输入与输出。Matplotlib 仅作为临时分析依赖，不加入项目核心运行依赖。
