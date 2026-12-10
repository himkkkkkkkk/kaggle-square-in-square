# Square in Square：搜索算法演化环境

本分支包含布局数据、严格几何判别器、LLM 演化环境、实验快照和可视化工具，不包含旧的遗传退火 baseline。

## 仓库结构

- `code/`：全部可维护源码与测试。
  - `code/evolve.py`：调用 DeepSeek、运行候选、按全量总分保留最优算法的演化控制器。
  - `code/run_search.py`：只开放搜索工作区写权限的 Linux sandbox 入口。
  - `code/evaluator.py`：严格布局合法性检查及旧目标相对评分接口。
  - `code/full_evaluator.py`：全部 `1..200` 的官方形式分数求和，缺失和非法布局使用网格罚分。
  - `code/search/`：搜索 agent 的实现及运行时工作区，接口详见 `docs/search/README.md`。
  - `code/squares_metric/`：十进制解析、高精度重叠判别和包围盒测量。
  - `code/contrastive_evolution/`：正负案例驱动的自反思演化原型。
  - `code/analysis/`：辅助分析代码。
  - `code/visualizer/`：React + TypeScript 可视化工具源码。
  - `code/tests/`：Python 单元测试。
- `data/`：输入数据与配置数据。
  - `data/record.json`：原始记录，键为 `n`，值为多个候选布局。
  - `data/aim.json`：146 个参考布局；不参与全量评分，只选择部分完整布局作为 LLM 的结构参考，搜索 agent 不可读取。
  - `data/puzzles.json`：旧的 146 题子集；新控制器固定处理全部 `n=1..200`。
  - `data/weights.json`：旧自适应权重；全量求和目标中禁用。
- `docs/`：设计、使用、分析和部署文档，入口见 `docs/README.md`。
- `log/`：独立服务与运行日志。
- `results/`：实验结果和完整历史快照；快照内的候选源码、日志与其结果保持在一起，便于复现。
- `graphic/`：静态图片和导出的图像；当前尚无图片。
- `deployment/`：远程服务部署脚本与部署状态文件。

根目录仅保留项目说明以及 `pyproject.toml`、`requirements.txt`、`uv.lock` 等环境配置。

`data/record.json` 包含 146 个 `n`（5–2043），所以新接口直接处理 JSON 布局，不受竞赛 CSV 的 `n <= 1000` 限制。原始最佳记录含截断坐标，严格判别器可能发现微小重叠；`data/aim.json` 是优化目标，不代表其坐标可直接作为合法提交。

## 使用

以下命令均从仓库根目录运行：

```bash
uv sync
uv run python code/run_search.py 10
uv run python code/full_evaluator.py --output code/search/score.json

# 启动演化循环（默认 deepseek-flash，支持 DEEPSEEK_BASE_URL 和 DEEPSEEK_MODEL）：
export DEEPSEEK_API_KEY=...
uv run python code/evolve.py --iterations 10 --offspring 4 --seed 42

# 调试时可减少每代子代数量；种群至少保留两个父代候选：
uv run python code/evolve.py --iterations 2 --offspring 1 --population-size 8
```

`code/search/algorithm.py` 是独立的 shrink–shake–relax 基础算法：从普通网格 incumbent 开始，对 `n <= 20` 使用 SciPy L-BFGS-B 松弛边界与 SAT 重叠罚项，不读取任何目标布局。所有候选必须重新通过严格校验，失败或变差时保留 incumbent。`LBFGS_MAX_N`、`ATTEMPTS`、`SHRINK`、`SHAKE` 是可供 LLM 调整的参数。sandbox 会将 `data/record.json` 和 `data/aim.json` 屏蔽为空设备。

控制器按 `1..200` 顺序逐个 n 启动独立 sandbox，每个 n 的 wall-clock 硬预算固定为 10 秒，地址空间默认限制为 2 GiB（`SEARCH_MEMORY_MB` 可调整），并限制 BLAS/OpenMP 为单线程。子进程日志写入临时文件且只读取末尾 2 MB，避免大量输出占用控制器内存。超时终止整个进程组。某个 n 超时后不再执行后续更大的 n；超时及后续 n 会从本轮评分结果中省略，即使存在旧 incumbent 也一律按缺失的最差网格罚分处理。已完成的较小 n 保留。`--timeout` 仅控制最终评分。不限制源码长度，编译失败会在执行前拒绝。

每个子代由 LLM 返回完整替换源码；控制器打印 API 状态、源码 diff、编译结果、完整子进程日志、逐 n 分数变化和接受/拒绝原因。算法从自己生成的 `code/search/incumbents.json` 继续搜索，并按 n 保留严格改进的合法布局。控制器在 `results/evolution_full_200/best_layouts.json` 保存快照；仅在总分严格下降时更新全局最优，否则同时恢复 `results/evolution_full_200/best_algorithm.py` 和最佳布局。

## 多子代遗传演化

每代默认生成 4 个子代，角色按均衡、随机打乱的周期采样，且首个子代是 `default`：

- `default`：根据当前适应度做聚焦改进。
- `crossover`：把两个不同父代的构造、搜索、修复等机制重组为一个连贯程序，而不是简单拼接源码。
- `invent`：创建并实际调用新的构造、邻域、表示或修复 primitive。
- `moonshot`：进行高风险高回报的结构重写，探索不同于 incumbent 局部微调的搜索策略。

每次生成搜索子代时，控制器从当前差距最大的参考题中轮换选择最多 3 个 `data/aim.json` 布局，将完整 `sq` 坐标只透露给 LLM。提示要求模型总结行结构、方向场、对称性和可复用构造，不得复制、初始化、微扰或内嵌参考坐标；若候选源码直接嵌入参考坐标行会被自动拒绝。sandbox 中仍然屏蔽 `data/aim.json` 和 `data/record.json`，最终布局必须由算法独立生成并重新严格认证。

控制器保留所有成功评分的候选，包括未被接受为全局最优的候选，形成父代种群。`default` 使用当前最优父代；其他角色按适应度和 AST 结构差异选择父代，crossover 选择最优程序及一个结构不同的程序。这样，暂时分数稍差但包含新机制的代码仍可通过重组进入后续子代。种群上限由 `--population-size` 控制：保留约三分之一的精英，其余名额优先分配给结构多样的候选。角色与子代数量可分别通过 `--seed` 和 `--offspring` 复现或调整。

全量目标始终保持所有 n 等权求和，不再更新旧 `data/weights.json`。每 5 代追加代码审查轮：简化源码必须减少行数、分数不变差且合法题数不下降才接受。历史写入 `results/evolution_full_200/history.jsonl`，包含角色、父代、子代序号和源码结构距离；候选保存在 `results/evolution_full_200/candidates/`，当前种群元数据保存在 `results/evolution_full_200/population.json`。

## 可观测并行筛选管线

- 每代 4 个角色默认通过 `--workers 4` 并行生成和评测。每个候选在 `results/evolution_full_200/workspaces/<candidate>/` 使用独立的 `search/algorithm.py`、incumbent、结果和 stats，主线程统一接受或拒绝，避免并行覆盖。
- 搜索算法按阶段写出 `code/search/stats.json`，记录 primitive 调用数、有效结果数、接受数、耗时和异常；控制器将紧凑聚合统计提供给 LLM，避免静默异常无法定位。
- 参考提示首项始终是官方分数贡献最大的 n，即使没有 aim；其余 aim 布局按 `generation + role_index` 轮换，不再只按 aim 差距固定选择。
- `invent` 和 `moonshot` 对当前瓶颈 n 使用 `SEARCH_COLD_START=1`，要求至少 35% 时间用于新 primitive，不直接扰动 incumbent；所有新结果仍需严格认证。
- 子代先运行分数最高的 10 个 n 加 4 个跨代轮换 n。筛选子集没有严格改善或提前超时时立即拒绝，只有筛选改善的候选继续完整 200 题。
- LLM 历史只保留紧凑指标，反馈截断为 500 字符；候选源码限制为 100000 字符，并强制 `result.json` 只包含当前一个 n。
- 每个候选和 n 使用确定性的 `SEARCH_SEED`，便于区分代码变化与随机波动。

算法输出 `code/search/result.json`：

```json
{"10": [[x0, y0, angle0], [x1, y1, angle1]]}
```

每个 `n` 必须恰好有 `n` 个三元组，允许缺少某些 `n`，但会按普通网格边长 `ceil(sqrt(n))` 罚分。无效布局也使用网格边长，并保留具体失败原因。

## 评分

对全部 `n=1..200`：

```text
valid_n: score_n = max(0, algorithm_side_n / sqrt(n) - 1)
missing_or_invalid_n: score_n = ceil(sqrt(n)) / sqrt(n) - 1
total = sum(score_n)
```

总分越低越好，不使用 `data/aim.json`，不归一化，也不使用动态权重。`0` 表示所有布局都达到面积下界。评分输出包含每个 `n` 的合法性、实际边长、面积下界、单项分数和失败原因。旧的 146 题目标评分仍可通过 `code/evaluator.py` 单独使用。

## 检查

```bash
PYTHONPATH=code uv run python -m unittest discover -s code/tests -v
PYTHONPATH=code uv run python -m unittest discover -s code/contrastive_evolution/tests -v
```

可视化工具的构建和测试命令见 `docs/visualizer.md`；正负案例演化原型见 `docs/contrastive_evolution/README.md`。
