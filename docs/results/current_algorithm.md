# 当前算法分析工作区

对应文件位于 `results/current_algorithm/`。此目录是 `results/server/snapshot_20261129_001025` 的独立副本，用于阅读、修改和实验，不会修改原始快照，也不会影响服务器上仍在运行的演化任务。

## 文件

- `algorithm.py`：快照时的最佳算法，可直接修改或单独运行。
- `layouts.json`：最佳合法布局/incumbent 快照，包含 143 个 `n`。
- `history.jsonl`：演化历史，包括角色、父代、分数和接受情况。
- `population.json`：快照时的父代种群元数据。
- `controller.log`：截至快照时的控制器日志。
- `candidates/`：107 份候选算法源码。
- `summary.json`：从历史自动提取的摘要。
- `source_snapshot.txt`：原始快照位置。

## 快照状态

- 历史事件：107
- 被接受的搜索子代：67
- 最新接受子代：第 26 代第 1 个，角色为 `default`
- 初始分数：0.019472503897837126
- 最新接受分数：0.01349123116195482

这些数字只代表该本地快照，不会随服务器运行自动更新。

## 建议分析方式

1. 阅读 `algorithm.py` 的构造、搜索、修复、严格认证和输出路径。
2. 按 `history.jsonl` 中的 `generation`、`role`、`accepted` 和 `score` 分析不同角色的收益。
3. 根据候选事件的 `parents` 和 `candidate` 字段，对父子代源码执行 `diff`。
4. 使用 `layouts.json` 检查每个 `n` 的布局；缺少的 `n` 会在评分时使用网格回退。
5. 如需实验，直接在 `results/current_algorithm/` 复制或修改 `algorithm.py`，不要修改 `results/server/` 中的原始快照。

从 repo 根目录运行单个 `n`（先安装项目依赖）：

```bash
export PYTHONPATH="$PWD/code"
uv run python results/current_algorithm/algorithm.py 5
```

输出会写在本工作区：

```text
results/current_algorithm/incumbents.json
results/current_algorithm/result.json
```

算法支持任意正整数 `n`；但演化评分所用的 `data/aim.json` 只覆盖指定的 146 个 `n`，全部 `1..1000` 的官方形式严格评分应使用 `code/squares_metric`。

## 启动全部 1..1000 计算

先在 repo 根目录安装依赖：

```bash
uv sync
```

前台顺序运行（已有合法结果会自动跳过，适合断点续跑）：

```bash
uv run python results/current_algorithm/run_1000.py
```

后台运行：

```bash
nohup uv run python results/current_algorithm/run_1000.py \
  > log/current_algorithm_batch.log 2>&1 &
echo $! > results/current_algorithm/batch.pid
```

查看进度：

```bash
tail -f log/current_algorithm_batch.log
```

停止后台任务：

```bash
kill "$(cat results/current_algorithm/batch.pid)"
```

其他命令：

```bash
# 小范围测试；部分范围运行后不会自动执行全量导出
uv run python results/current_algorithm/run_1000.py --start 1 --end 5

# 强制重新计算全部 n
uv run python results/current_algorithm/run_1000.py --no-resume

# 只根据已有 result.json 重新生成提交和分析文件
uv run python results/current_algorithm/run_1000.py --export-only

# 全部计算结束后，如需独立重新解析并严格认证最终 CSV（较慢）
uv run python results/current_algorithm/run_1000.py --export-only --strict-rescore
```

计算结束后主要读取 `results/current_algorithm/analysis_summary.json`、`submission_details.csv` 和 `pre_fallback_validation.json`。`run_report.json` 支持断点续跑，`progress.jsonl` 保存每次运行记录，`logs/` 保存与该快照关联的逐 n 日志。
