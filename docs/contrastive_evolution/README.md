# 正负案例驱动的自反思算法演化

这是一个独立原型，源码位于 `code/contrastive_evolution/`。它不训练模型，也不修改 `code/search/` 中当前 champion。它实现：

```text
检索 1 正 + 最多 4 负案例
  → Analyzer 对照执行证据并提出可证伪假设
  → Critic 检查证据和安全约束
  → Generator 生成 algorithm.py 候选
  → 原沙箱执行、严格评分
  → 案例分类、经验置信度更新、最佳快照保存
```

## 快速验证

在仓库根目录运行。通过 `PYTHONPATH=code` 暴露主评分器与演化模块。

### 1. 无 API 的端到端 mock

```bash
PYTHONPATH=code .venv/bin/python -m contrastive_evolution.run \
  --mock --iterations 1 --offspring 1 --sizes 19 \
  --run-dir results/contrastive_evolution/mock_smoke
```

Mock 会有意返回未修改的父代，因此应生成一个 `valid_no_improvement` 负案例。这用于验证完整执行和写回链路，不用于评价算法能力。若示例目录已存在，请换用新的 `--run-dir`，避免覆盖历史结果。

### 2. 真实 LLM、小规模搜索

```bash
export DEEPSEEK_API_KEY=你的密钥
# 可选：DEEPSEEK_BASE_URL、DEEPSEEK_MODEL
PYTHONPATH=code .venv/bin/python -m contrastive_evolution.run \
  --iterations 1 --offspring 4 \
  --sizes 19,51,104,200 \
  --bootstrap
```

`--bootstrap` 从 `results/server/final_200_snapshot_20261130_170541/` 导入历史 accepted/rejected 候选，让第一轮就有正负案例。历史经验只作为待验证证据，不会直接变成规则。

虽然只在 `19,51,104,200` 上运行搜索，最终接受仍使用包含全部 1..200 incumbent 的严格评分，不能把未搜索项误认为改进。

### 3. 全量搜索

```bash
PYTHONPATH=code .venv/bin/python -m contrastive_evolution.run --full --iterations 1 --offspring 4 --bootstrap
```

全量模式计算成本较高。建议先用小规模模式确认 prompt、API、案例记录和接受行为。

## 输出目录

默认写入 `results/contrastive_evolution/run_时间/`：

- `best_algorithm.py`：本次运行最佳算法；
- `best_layouts.json`：本次运行最佳布局；
- `baseline_report.json`：初始严格评分；
- `cases.jsonl`：正负案例、失败类型、diff、逐 n 增益和运行统计；
- `lessons.json`：带支持/反例和后置成功率的规则；
- `history.jsonl`：逐候选结果；
- `candidates/`：源码及对应 analysis/critic；
- `engine/workspaces/`：隔离执行目录。

只有全量总分严格下降且 200/200 合法时才替换本次运行的 champion。原项目 `code/search/` 不会被自动覆盖；确认效果后可人工合并。

## 当前边界

- LLM 当前只返回 `algorithm.py` 的完整替换，支撑模块保持固定版本；
- 候选串行执行，让同代后续候选可以立即利用新案例；
- 本原型没有 DPO、模型微调、并行生成和自动模块 patch；
- `--mock` 只验证工程闭环；
- 建议先用 `--sizes` 做小规模实验，再决定是否运行 `--full`。

## 评估 n=1..1000

使用独立的 `code/contrastive_evolution/evaluate_extended.py`，不要直接修改只允许 1..200 的 `code/full_evaluator.py`。

### 已有 1..200 最佳布局，继续评估 201..1000

```bash
PYTHONPATH=code .venv/bin/python -m contrastive_evolution.evaluate_extended \
  --start 201 --end 1000 \
  --run-dir results/contrastive_evolution/extended_1_1000
```

默认算法和布局来自 `results/contrastive_evolution/run_20261204_020921/best_algorithm.py` 与 `best_layouts.json`。如需指定其他版本：

```bash
PYTHONPATH=code .venv/bin/python -m contrastive_evolution.evaluate_extended \
  --source 路径/algorithm.py \
  --layouts 路径/incumbents.json \
  --start 201 --end 1000 \
  --run-dir results/contrastive_evolution/extended_custom
```

### 从头运行全部 1..1000

```bash
PYTHONPATH=code .venv/bin/python -m contrastive_evolution.evaluate_extended \
  --start 1 --end 1000 \
  --run-dir results/contrastive_evolution/extended_full
```

### 中断后继续

```bash
PYTHONPATH=code .venv/bin/python -m contrastive_evolution.evaluate_extended \
  --start 201 --end 1000 \
  --run-dir results/contrastive_evolution/extended_1_1000 \
  --resume
```

每个 n 默认有 10 秒硬预算，遇到超时默认停止，后续 n 按缺失网格罚分。若只想继续收集后续数据：

```bash
PYTHONPATH=code .venv/bin/python -m contrastive_evolution.evaluate_extended \
  --start 201 --end 1000 \
  --run-dir results/contrastive_evolution/extended_1_1000 \
  --resume --continue-on-timeout
```

结果写入 `extended_report.json`，状态写入 `extended_status.json`，布局保存在该运行目录的 `search/incumbents.json`。报告包含 1..200、201..500、501..1000 分段分数、合法数、逐 n 边长与失败原因。

只评分、不重新运行：

```bash
PYTHONPATH=code .venv/bin/python -m contrastive_evolution.evaluate_extended \
  --run-dir results/contrastive_evolution/extended_1_1000 \
  --end 1000 --score-only
```

800 个新增 n 的运行时间取决于机器，按每个约 2–6 秒估算约 27–80 分钟，另需严格评分时间。可用 `SEARCH_MEMORY_MB` 调整沙箱内存，默认 2048 MiB。

## 测试

```bash
PYTHONPATH=code .venv/bin/python -m unittest discover -s code/contrastive_evolution/tests -v
```
