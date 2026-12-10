# 正负案例驱动、模块化的自反思程序演化 Agent

## 当前落地状态

已完成第一阶段的无行为变化模块化：`algorithm.py`（编排/状态）、`packing_core.py`（几何/认证/预算）、`packing_constructors.py`（构造）、`packing_optimizers.py`（优化/迁移）。旧公开测试接口保留，演化控制器会复制支撑模块。代表 n 的新旧输出逐坐标一致，37/37 测试通过。下一阶段可先实现案例库和 1 正 4 负反思，再开放模块级 patch。

## 1. 目标修正

不训练模型，不实现 DPO，不更新任何模型参数。

目标机制是：

> Agent 读取自己的成功和失败修改 → 对照执行证据分析原因 → 形成有适用范围的经验 → 生成新模块或 pipeline 修改 → 沙箱验证 → 将新证据写回经验库。

这是一种**案例驱动、偏好引导的反思式程序演化**。4:1 表示检索时最多 4 个负案例配 1 个正案例，与模型训练无关。

核心原则：

- 正样本不是“值得背诵的代码”，而是已经验证的有效机制；
- 负样本不是简单禁用项，而是带有失败阶段、原因和上下文的诊断材料；
- 总分负责最终接受，执行轨迹负责解释，模块消融负责归因；
- agent 的反思也必须被后续结果验证，不能直接当成事实。

## 2. 三层自我改进循环

### A. 单候选修复循环

一个候选失败后，不立即丢弃：

1. 判断失败发生在哪一层：生成、编译、执行、合法性、优化、超时或接受；
2. 若是 near miss，允许一次有预算的定向修复；
3. 修复仍失败则写入案例库，不在同一候选上无限重试。

适合修复的情况：接口错误、数组形状、个别模块异常、轻微超时、合法但未充分执行。

不适合立即修复：宏观构造完全错误、随机搜索重复零收益；这些应进入下一代结构分析。

### B. 跨代正负案例循环

每代检索同任务或同机制的历史案例，先做对照分析，再生成代码。重点不是“照抄正例”，而是识别：

- 正例改变了什么结构；
- 负例为什么没有达到同样效果；
- 两者的差异是否足以解释结果；
- 当前任务是否满足正例的适用条件。

### C. 元反思循环

每 5 代审查经验库本身：

- 某条经验被采用后是否真的提高成功率；
- 是否把偶然随机波动总结成规律；
- 是否出现反例；
- 是否过度限制 invent/moonshot；
- 是否应降低置信度、缩小适用范围或删除。

因此系统不仅修改算法，也会修正自己的“经验”。

## 3. 案例库，而非训练数据集

### 3.1 CandidateCase

```json
{
  "case_id": "content-hash",
  "parent_id": "...",
  "task": {
    "n_set": [51],
    "seed": 42,
    "cold_start": true,
    "budget": 10
  },
  "role": "invent",
  "changed_modules": ["branched_bands"],
  "hypothesis": "分支条带比单链更适合当前瓶颈",
  "patch": "最小必要 diff 或模块版本哈希",
  "result": {
    "status": "accepted",
    "valid": true,
    "total_score_delta": -0.0185,
    "per_n_delta": {"51": -0.0185},
    "runtime": 2.97,
    "module_stats": {}
  },
  "failure": null,
  "lesson_ids": ["..."],
  "proposal_lineage": ["..."]
}
```

### 3.2 正案例类型

正案例不要求都成为全球最优：

1. `global_improvement`：全量总分严格下降；
2. `local_improvement`：某个 n 严格改善，无合法性退化；
3. `enablement`：提供新拓扑，随后被另一模块成功压缩；
4. `efficiency`：同分下耗时或超时风险下降；
5. `simplification`：同分、同合法性下删除代码或重复依赖；
6. `novel_valid`：产生合法且结构不同的候选，可供后续组合。

不同类型分开检索，避免“同分简化”和“分数突破”互相混淆。

### 3.3 负案例类型

- `compile_error`；
- `contract_error`：模块接口、输出格式错误；
- `silent_noop`：新代码未进入执行路径；
- `zero_valid`：执行了但没有合法候选；
- `valid_no_improvement`：合法但没有超过 incumbent；
- `geometry_invalid`；
- `timeout`；
- `score_regression`；
- `budget_starvation`：模块有效想法没有获得执行时间；
- `interaction_regression`：单独有效，组合后变差。

`valid_no_improvement` 与 `silent_noop` 必须严格区分，否则 agent 会错误否定一个可能有效的 primitive。

## 4. 4:1 正负案例检索

### 4.1 检索单位

每个任务最多展示：

- 1 个正案例；
- 4 个负案例；
- 当前最佳模块及相关局部 diff；
- 当前任务统计；
- 少量已验证经验。

优先选择相同父代或相同模块的候选，保证对照有意义。找不到完全匹配时，按以下顺序放宽：

```text
同父代同 n → 同模块同 n → 同模块相近 n → 同结构机制 → 跨代相似失败
```

### 4.2 负案例多样性

4 个负案例不要全是同一失败：

- 1 个与正例最相近但失败的 hard negative；
- 1 个当前父代最近重复出现的失败；
- 1 个其他失败阶段；
- 1 个历史高成本失败，如超时或组合退化。

语法错误不应长期占据上下文。相同失败规则已有充分证据后，减少重复展示。

### 4.3 不展示完整程序

使用结构化案例卡：

```xml
<positive type="local_improvement" module="branched_bands">
  <hypothesis>分支条带替代单链</hypothesis>
  <diff>最小代码差异</diff>
  <evidence>n=51，合法，边长改善，耗时 2.97s</evidence>
</positive>
<negative type="zero_valid" module="block_moves">
  <hypothesis>接触块扰动后能够重连</hypothesis>
  <diff>最小代码差异</diff>
  <evidence>调用 30 次，合法结果 0，耗时 0.73s</evidence>
</negative>
```

负例必须显式标记，禁止模型把其代码当作初始化模板。

## 5. 两阶段生成：先分析，后写代码

### 阶段 1：Contrastive Analyzer

输入当前任务、1 正 4 负案例和模块统计，输出结构化分析：

```json
{
  "comparison": "正例与负例的关键差异",
  "failure_diagnosis": ["..."],
  "transferable_mechanism": "...",
  "applicability": "该机制适用的 n/布局条件",
  "proposed_change": "准备修改的模块和方式",
  "expected_effect": "预期影响哪些 n",
  "main_risk": "...",
  "falsification_test": "看到什么结果就说明假设错误"
}
```

必须给出 `falsification_test`，防止反思变成事后解释。

### 阶段 2：Program Generator

只接收 Analyzer 的短结论、相关模块源码和接口，生成：

- 一个模块的完整替换源码或统一 diff；或
- 仅 pipeline/预算配置修改。

不允许在一次候选中同时修改多个无关模块。否则又无法归因。

### 阶段 3：Independent Critic

Critic 不重写代码，只检查：

- 分析是否超出执行证据；
- 是否误用了负例代码；
- 是否修改了无关模块；
- 是否可能违反预算、接口或严格认证；
- 是否给出了可证伪预测。

Critic 可以要求一次修正，但不能绕过 sandbox 和 evaluator。

## 6. 经验规则及其置信度

Analyzer 可以提出经验，但只有重复证据支持后才能成为高置信规则。

```json
{
  "lesson_id": "...",
  "polarity": "positive",
  "statement": "闭式 frame 命中后可跳过通用 frame 扫描",
  "scope": "n<=200，构造边长不劣于 incumbent 2e-5",
  "support_cases": ["..."],
  "counter_cases": [],
  "adopted_count": 6,
  "adopted_success_count": 5,
  "confidence": 0.65,
  "status": "provisional"
}
```

规则状态：

```text
provisional → supported → reliable
           ↘ contradicted/retired
```

注意：

- 一次成功不能直接产生全局规则；
- 失败只证明“在该上下文和预算下失败”，不能证明机制永远无效；
- invent/moonshot 可以有意挑战低置信规则；
- 高置信负规则主要用于减少重复预算浪费，不用于禁止探索。

## 7. 模块化和交互解耦

### 7.1 推荐模块

```text
code/search/
  orchestrator.py
  manifest.json
  core/
    types.py
    geometry.py
    state.py
    budget.py
  constructors/
    closed_frames.py
    diagonal_chains.py
    branched_bands.py
    incumbent_transfer.py
  optimizers/
    sat_lbfgs.py
    lp_compact.py
    soft_to_square.py
    rotation_snap.py
  mutators/
    swaps.py
    block_moves.py
    adaptive_jitter.py
  pipelines/
    default.json
```

### 7.2 模块契约

模块返回 `Proposal`，不直接写结果或覆盖 incumbent：

```python
@dataclass
class Proposal:
    layout: np.ndarray
    module: str
    parents: tuple[str, ...]
    metadata: dict
```

`SearchContext` 提供 n、incumbent、deadline、seed、cache 和 stats。orchestrator 统一负责认证、严格接受、预算和写盘。

RNG 按 `seed/n/module/attempt` 派生，使模块增加或减少调用时不破坏其他模块的确定性轨迹。

### 7.3 模块级和组合级候选

- Module Inventor：只修改一个 primitive；
- Composer：只修改顺序、启用状态和预算；
- Crossover：根据 manifest 组合模块版本，禁止重复拼接函数；
- Repair Agent：只修复明确的失败阶段；
- Review Agent：同分同合法性下精简；
- Moonshot：允许新宏观构造，但仍须通过统一接口。

## 8. 贡献与交互归因

### 8.1 直接证据

按模块记录：

```text
calls / valid / accepted / seconds / exceptions
accepted_score_gain
accepted_gain_per_second
```

最终目标始终是官方总分；这些指标只用于内部计划。

### 8.2 间接证据

每个 Proposal 保存父 ID。如果 constructor 的拓扑由后续 optimizer 接受：

- 最终 optimizer 获得直接 credit；
- 最近一个提供不同拓扑的 constructor 获得 enablement credit；
- 血缘只用于生成后续假设，不改变官方接受规则。

### 8.3 反事实消融

对高频组合，在相同 n、seed、预算下运行：

```text
baseline
only_a
only_b
a_then_b
b_then_a（若接口允许）
```

用于识别：

- 正协同；
- 冗余；
- 预算竞争；
- 拓扑冲突；
- 仅靠执行顺序产生的偶然收益。

消融在瓶颈 n 和少量轮换 n 上进行，不必全量运行。

## 9. 每代完整流程

1. Planner 选择当前瓶颈 n、模块和角色；
2. Retriever 获取 1 正 4 负案例及已验证经验；
3. Analyzer 输出对照诊断、适用范围和可证伪假设；
4. Critic 检查分析是否超出证据；
5. Generator 生成单模块 patch 或 pipeline 修改；
6. 静态检查和接口/几何单元测试；
7. 在高分 n 和轮换 n 上执行筛选；
8. 记录模块统计、失败类型和 proposal 血缘；
9. 必要且可修复时，允许一次定向修复；
10. 有希望的候选执行全量 1..200；
11. 全局 champion 仅在总分严格下降时替换；局部正案例进入独立 archive；
12. 将结果写回案例库，验证或反驳本轮假设；
13. 每 5 代进行代码审查和经验审查。

## 10. 正样本不足时的处理

不能降低合法性和严格改善标准来制造正样本。可以扩大正样本定义到：

- 单 n 改善；
- 模块级有效候选；
- enablement；
- 同分加速；
- 同分简化；
- 新且合法的宏观结构。

如果某任务完全没有正案例，明确告诉 agent“只有负证据”，要求提出新构造，而不是模仿不相关的正例。

## 11. 推荐落地顺序

### 阶段 1：先补齐可观测性和案例库

- 不改动当前 champion 数值行为；
- 统一 outcome/failure taxonomy；
- 保存 patch、父代、任务、逐 n 变化和模块 stats；
- 将历史 accepted/rejected 候选转换成案例卡。

### 阶段 2：先实现单文件的 4:1 对照反思

- 不必等模块化完成；
- 在现有控制器中加入 Retriever + Analyzer + Generator；
- 与当前普通演化做 A/B 对照。

### 阶段 3：无行为变化地模块化

- 先包装当前算法为 legacy；
- 抽取认证、状态、预算和 RNG；
- 再逐模块抽取 constructors/optimizers；
- 每次抽取都运行全部 1..200 回归。

### 阶段 4：模块级案例和 pipeline 演化

- 案例绑定模块版本和接口；
- 允许 Composer 单独演化组合和预算；
- 加入 proposal 血缘。

### 阶段 5：消融与元反思

- 识别正协同和负协同；
- 清理错误经验；
- 检查经验是否导致搜索空间过度收缩。

## 12. 必须做的对照实验

```text
A：当前普通演化
B：随机历史案例，不区分正负
C：1 正 4 负案例，但无 Analyzer
D：1 正 4 负 + Analyzer + Generator
E：D + 模块归因/消融
F：E + 经验元反思
```

比较：

- 每代严格接受率；
- 合法率、超时率、协议错误率；
- 重复失败率；
- 每次改善的 wall-time 和 token 成本；
- 新结构数量及后续利用率；
- 同一失败是否仍重复出现；
- 经验规则的准确率和反例数；
- 全量总分和 200/200 合法性。

如果 D 不优于 C，说明收益只来自上下文示例而非自我分析；如果 E 不优于 D，则不应继续增加复杂归因机制。
