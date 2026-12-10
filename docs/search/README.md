# Search agent workspace

**Agent 只能新增或修改 `code/search/` 中的文件。** `data/puzzles.json`、`data/weights.json` 和评分器为只读接口；`data/record.json`、`data/aim.json` 为不可读取的私有评分数据。

## 约定

创建 `code/search/algorithm.py`，运行后把结果写入 `code/search/result.json`：

```json
{
  "10": [[-1.5, 1.5, 0.0], [-0.5, 1.5, 0.0]],
  "11": [[0.0, 0.0, 0.0]]
}
```

示例仅展示 JSON 结构，并不是合法完整布局。每个键为十进制 `n`，值为恰好 `n` 个 `[x, y, angle]`；坐标是单位正方形中心，角度使用弧度。全量控制器处理 `1..200`；允许只输出部分 `n`，但缺失项会受网格罚分，不允许输出超出该范围的 `n`。

从项目根目录运行：

```bash
uv run python code/run_search.py 10
uv run python code/evaluator.py --output code/search/score.json
```

`code/run_search.py` 需要 Linux `unshare`。演化控制器每次只传入一个 `n`，该进程的 imports、搜索和写出总计最多运行 10 秒；某个 n 超时后，控制器跳过后续更大的 n，超时及后续项按缺失网格罚分。`code/search/result.json` 必须只包含当前一个 n。算法还应写出 `code/search/stats.json`，按阶段记录调用、异常、有效种子、接受改进和耗时。控制器通过 `SEARCH_SEED` 提供确定性随机种子；选定探索题通过 `SEARCH_COLD_START=1` 要求忽略缓存初始化，但写出时仍须保留其他 n 的最佳合法 incumbent。算法通过 `sys.argv[1]` 读取 `n`，单 n 更新 `incumbents.json` 时必须保留其他键。沙箱禁网、使用独立 PID 和临时 `/tmp`；用户目录只读，只有搜索工作区可写。不限制源码长度。

## 模块化结构

当前实现已拆成四个部分，入口和评分约定不变：

- `code/search/algorithm.py`：预算编排、严格接受、incumbent/result/stats 写盘；保留旧公开接口。
- `code/search/packing_core.py`：SAT 几何、包围盒、认证、旋转、统计和确定性时间预算。
- `code/search/packing_constructors.py`：闭式 frame、L 扩展、钻石链、分支条带及通用构造。
- `code/search/packing_optimizers.py`：SAT/L-BFGS-B、LP、soft-to-square、snap 和跨 n 迁移。

新 primitive 应放入对应模块，`algorithm.py` 只负责调用和预算分配，不再复制几何实现。当前演化候选仍只替换 `algorithm.py`；`code/evolve.py` 会把 `packing_*.py` 支撑模块复制到每个隔离 workspace。模块版本固定，因此已有候选仍可复现。后续若开放模块级编辑，需要同时扩展 manifest、候选依赖复制和版本哈希。

## 可用接口

```python
from evaluator import evaluate_layout

result = evaluate_layout(10, layout)
if result.valid:
    print(result.side_length)  # 高精度测量值
else:
    print(result.reason)
```

- `evaluator.evaluate_layout(n, layout)`：复用项目的高精度判别器，返回 `PuzzleResult(valid, side_length, score, reason)`。
- `evaluator.score_layouts(layouts, targets, weights=None)`：对内存中的布局评分并返回完整字典。
- `evaluator.score_file(...)`：从 JSON 文件评分。
- `squares_metric`：底层几何、重叠验证与官方形式评分接口。

算法可以读取并更新自己生成的 `code/search/incumbents.json`，从上一轮最佳合法布局继续搜索；控制器另存 `results/evolution_full_200/best_layouts.json`，候选失败或被拒绝时同步回滚源码和布局。每代生成多个 `default`、`crossover`、`invent` 和 `moonshot` 子代；父代种群保留精英及结构多样的已评分候选，crossover 会收到两份完整父代源码。目标始终为全部 `1..200` 的官方形式分数等权求和，旧动态权重已禁用。某个 n 超时后不再搜索更大的 n，超时及后续项即使存在 incumbent 也按缺失网格罚分。每 5 代的代码审查只接受保持分数与合法性的精简实现。`data/puzzles.json` 只包含允许处理的 `n`。`data/record.json` 和 `data/aim.json` 已在 sandbox 中屏蔽，搜索 agent 不得读取、重建或将其布局作为初始化解。全量评分不需要目标边长；控制器会把少量 `data/aim.json` 完整参考布局直接提供给 LLM，仅用于推导参数化构造。候选不得复制、微扰或内嵌这些坐标，直接嵌入参考坐标行会被拒绝。新布局必须通过 `evaluate_layout` 的严格校验。
