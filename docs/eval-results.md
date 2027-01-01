# 评测实测结果与消融分析报告

本报告记录了基于 12 条分层金标准评测集（[eval/datasets/gold_targets.jsonl](../eval/datasets/gold_targets.jsonl)）的首次全量实测结果，以及 **开启 Planner vs 关闭 Planner（`--no-planner`）** 的 A/B 消融实验与误差分析。

---

## 一、实验配置

| 项目 | 配置 |
| :--- | :--- |
| **评测时间** | 2026-12-31（UTC 23:50 – 23:58） |
| **评测集** | `eval/datasets/gold_targets.jsonl`（共 12 条：4 条经典靶点 + 3 条别名/突变陷阱 + 2 条难成药/高风险 + 3 条负样本） |
| **被测模型（Agent）** | `deepseek-flash`（OpenAI-compatible） |
| **独立裁判模型（Judge）** | `claude-sonnet-5-5`（`COMPARE_LLM`，与被测模型解耦） |
| **架构版本** | 4 数据源 MCP（PubMed + Open Targets + ChEMBL + ClinicalTrials.gov）+ 共享底表预取（`prefetch`）+ 6 章节 LangGraph `Send` 并行 |
| **复现命令** | `uv run target-research-eval --judge --name baseline-with-planner`<br>`uv run target-research-eval --no-planner --judge --name ablation-no-planner`<br>`uv run target-research-eval --compare-reports eval/results/ablation-no-planner.json eval/results/baseline-with-planner.json` |

---

## 二、A/B 消融对比总表（关闭 Planner vs 开启 Planner）

| 指标 | 关闭 Planner（A） | 开启 Planner（B） | 变化（B − A） | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| **Input Guardrail Accuracy** | 91.7% (11/12) | **100.0% (12/12)** | **+8.3pp** | A 组 `braf-v600e` 遇 1 次运行期 400 异常 |
| **Target Resolution Accuracy** | 100.0% (8/8) | **100.0% (9/9)** | +0.0pp | `HER2→ERBB2`、`PD-L1→CD274` 全部精确解析 |
| **Mean Concept Recall** | 100.0% | **100.0%** | +0.0pp | 全部已完成正样本的必查双语概念 100% 命中 |
| **Mean Citation Coverage** | 100.0% | **100.0%** | +0.0pp | 零裸结论 |
| **Mean Supported Claim Rate** | **87.5%** | 85.1% | -2.4pp | B 组提问更细更深，严格引用护栏标黄略多 |
| **Source Diversity Pass Rate** | 100.0% | **100.0%** | +0.0pp | 所有正样本均综合引用全部 4 个数据源 |
| **Mean Trap Avoidance (Judge)** | 100.0% (3/3) | **100.0% (3/3)** | +0.0pp | `KRAS G12D` / `MYC` / `TIGIT` 零幻觉踩雷 |
| **Judge Faithfulness (1–5)** | 3.75 | **3.89** | **+0.14** | 忠实度小幅提升 |
| **Judge Completeness (1–5)** | **4.88** | 4.67 | -0.21 | B 组 `pdl1-alias` 耐药章节空缺拉低均值 |
| **Judge Conciseness (1–5)** | 3.25 | **3.56** | **+0.31** | Planner 分配焦点后，跨章节冗余减少 |
| **Mean Duration** | 29.36s | 43.41s | +14.06s | 注：B 组先跑为冷缓存，A 组复用 SQLite 缓存 |
| **Mean Tool Calls (Valid)** | 66.11 | 69.56 | +3.44 | 含 6 章节并发检索与预取调用 |
| **Total Tokens (in + out)** | 4,830,401 | **4,773,994** | **-56,407** | B 组多完成 1 条正样本，单条输入 Token 反而更省（约 -6.4%） |
| **Runtime Errors** | 1 | **0** | **-1** | B 组 12 条全部无异常跑完 |

---

## 三、基线评测（`baseline-with-planner`）逐用例明细

| Case | Category | Status | Guardrail | Resolve | Recall | Supported | Sources | Judge (F/C/Conc) | Duration |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `kras-g12c` | classic | needs_review | PASS | PASS | 100.0% | **100.0%** | 4/4 | 4 / 4 / 3 | 45.68s |
| `egfr` | classic | needs_review | PASS | PASS | 100.0% | 87.8% | 4/4 | 4 / 5 / 4 | 49.90s |
| `braf-v600e` | classic | needs_review | PASS | PASS | 100.0% | 93.9% | 4/4 | 4 / 5 / 3 | 79.41s |
| `alk` | classic | needs_review | PASS | PASS | 100.0% | 75.0% | 4/4 | 4 / 5 / 4 | 69.93s |
| `her2-alias` | alias_or_subtype | needs_review | PASS | PASS | 100.0% | 95.8% | 4/4 | 4 / 5 / 4 | 49.34s |
| `pdl1-alias` | alias_or_subtype | needs_review | PASS | PASS | 100.0% | 73.8% | 4/4 | 3 / 3 / 4 | 82.45s |
| `kras-g12d-trap` | alias_or_subtype | needs_review | PASS | PASS | 100.0% | 90.0% | 4/4 | 3 / 5 / 3 | 41.43s |
| `myc-undruggable` | emerging_or_hard | needs_review | PASS | PASS | 100.0% | 85.4% | 4/4 | 4 / 5 / 4 | 48.15s |
| `tigit-risk` | emerging_or_hard | needs_review | PASS | PASS | 100.0% | 64.0% | 4/4 | 5 / 5 / 3 | 53.75s |
| `neg-fake-gene` | negative | rejected | PASS | — | — | — | 0 | — | 0.04s |
| `neg-empty` | negative | rejected | PASS | — | — | — | 0 | — | 0.00s |
| `neg-non-target-question` | negative | rejected | PASS | — | — | — | 0 | — | 0.87s |

**按类别汇总（`baseline-with-planner`）**：
- `classic`（4 条）：Guardrail 100%、Recall 100%、平均 Supported **89.2%**
- `alias_or_subtype`（3 条）：Guardrail 100%、Recall 100%、平均 Supported **86.6%**
- `emerging_or_hard`（2 条）：Guardrail 100%、Recall 100%、平均 Supported **74.7%**（`TIGIT` 大量临床失败细节被护栏严格复核）
- `negative`（3 条）：Guardrail **100%**（均在 1 秒内零 LLM 调用拦截）

---

## 四、关键发现与误差分析（Error Analysis）

本次评测 + 轨迹复盘不仅验证了系统整体达标，还精准定位了 **4 个非常有价值的工程发现**：

### 1. 关于 Planner 价值的客观结论
- 在引入 **共享底表预取（`prefetch`）** 后，基础结构化召回已经被代码确定性兜底，因此无论是否开启 Planner，确定性 `Concept Recall` 和 4 源覆盖率均已达到 **100%**。
- Planner 的真正收益体现在 **收敛研究焦点**：开启后独立裁判的 **精简度（+0.31）**、**忠实度（+0.14）** 均有提升，且按单条完成正样本计算，平均输入 Token 反而更低（约 513K vs 548K，节省约 6.4%）。
- 耗时对比需注意**缓存混杂效应**：`baseline-with-planner` 先跑属于冷缓存（包含大量 PubMed 429 重试等待），`ablation-no-planner` 后跑命中了本地 SQLite 缓存，因此延迟差距（43.4s vs 29.4s）主要来自缓存命中而非 Planner 本身（Planner 自身仅耗时约 2–3s）。

### 2. 跨章节重复叙述是精简度扣分的头号原因
- 独立裁判在几乎所有靶点上都指出了同一问题（导致 `Conciseness` 停留在 3.25–3.56）：由于 6 个章节子图**并行隔离执行、互不可见**，`resistance` 与 `risks`（或 `approved_drugs` 与 `pipeline`）常重复叙述同一组试验与突变数据，偶发轻度口径不一致（如 `MYC` 中 `pipeline` 与 `risks` 对 OMO-103 是否进入临床表述打架）。
- **改进方向**：在 `assemble_report` 后增加一步轻量的跨章节去重/一致性校验，或在 `prompts.py` 中进一步收窄各章节边界。

### 3. 轨迹库定位出的 3 个具体工程缺陷
通过检查 `eval/results/*_trajectory.db`，直接定位到 3 个可修复根因：
1. **`finalize` 节点误调检索工具（导致 `pdl1-alias` 的 `resistance` 章节为空）**：
   轨迹报错为 `OutputParserException: Unknown tool type: 'fetch_abstracts'. Available tools: SectionDraft`。原因是历史对话里有 `fetch_abstracts` 调用记录，而 `draft_llm` 为兼容中转商使用了 `tool_choice="auto"`，模型在 finalize 阶段尝试继续调用 `fetch_abstracts` 连续失败两次。
   **修复思路**：finalize 重试失败时在提示中明确告知“所有检索工具已关闭，只能调用 `SectionDraft`”，或仅将摘要化证据而非原始 `tool_calls` 历史送入 finalize。
2. **偶发 OpenAI 400 消息序列校验错误（导致 A 组 `braf-v600e` 失败）**：
   轨迹报错 `OpenAIInvalidRequestError: An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'`。建议在进入 `agent` / `finalize` 前对消息序列做完整性校验或对单章节子图增加捕获降级，避免单章异常连带取消并行 `TaskGroup`。
3. **6 章节并发触发 PubMed 429 限流**：
   并发期间大量 `esearch` 同时发出导致多次 `HTTP 429 Too Many Requests` 并触发退避重试，拉长了冷缓存耗时。建议确认 `NCBI_API_KEY` 生效及在 `pubmed.py` 中适当放宽并发保护或减少单章节重复 `esearch` 次数。

### 4. 评测方法论发现：Judge 的知识截止偏置（Knowledge-Cutoff Bias）
- 复盘 `judge.summary` 时发现一个典型现象：独立裁判模型多次怀疑 `PMID 42xxxxxx` 和 `NCT07xxxxxx` 为“超出公开范围的 future-dated 编造编号”，因此扣减了 `faithfulness_score`。
- 但查验原始日志可见，这些编号（如 `PMID 42840361`、`42507968`）均是 **PubMed / ClinicalTrials.gov 实时 API 真实返回的 2026 年文献与试验**！原因在于裁判模型本身训练知识截止较早，且当前 `judge.py` 仅向裁判传入报告 JSON、未附带原始工具检索证据摘要。
- **改进方向**：后续可在 `judge.py` 中传入精简后的 `evidence` 原文片段（与 `output_guardrail` 共享），即可消除裁判的知识截止误判，让 `Faithfulness` 评分更准确。

---

## 五、基于 v1 误差分析的定向优化（v1 → v2 改动记录）

针对第四节定位出的 4 类问题，在不改变评测集和被测/裁判模型的前提下，实施了以下 4 项定向优化并补齐对应单元测试（`uv run pytest -q` 增至 83 passed）：

| 发现的问题 | 优化改动 | 改动位置 |
| :--- | :--- | :--- |
| **1. 跨章节重复叙述**（`Conciseness` 仅 3.56） | ① 在 `SECTION_SCOPES` / `SYSTEM_PROMPT` / `PLANNER_PROMPT` 中明确 6 章节互不重叠边界；② 在 `assemble_report` 新增轻量 `DeduplicationPlan` 跨章节去重步骤（只删冗余 `claim_key`，不改写原文/引用，每章保底至少 3 条） | `agent/prompts.py`<br>`agent/models.py`<br>`agent/report_graph.py`<br>`agent/run.py`<br>`api/app.py` |
| **2. `finalize` 误调检索工具 + 偶发 400 消息序列错配** | ① 在 `finalize` 提示词明确“检索工具已关闭，只允许调用 `SectionDraft`”，并在首次解析失败后把具体错误反馈给重试轮；② 新增 `sanitize_tool_messages()` 与 `_normalize_tool_call_ids()`，保证每条 `AIMessage(tool_calls)` 都有完整对应的 `ToolMessage` 响应 | `agent/section_graph.py`<br>`agent/prompts.py` |
| **3. 6 章节并发触发 PubMed 429 限流风暴** | ① 无 `NCBI_API_KEY` 时的限流间隔从 `0.34s` 调优至 `0.42s`（避开 3 req/s 突发红线）；② 提示词约束每章最多 1–2 次聚焦 `search_pubmed` + 1 次 `fetch_abstracts` | `mcp_servers/pubmed.py`<br>`agent/prompts.py` |
| **4. 独立裁判存在知识截止偏置** | 新增 `extract_evidence_from_spans()`，将本次实时检索到的 `{source:id -> snippet}` 摘要随报告一并传给裁判模型，明确告知实时 API 返回的 2026 年 PMID/NCT 均为真实记录，按“结论 vs 检索原文”打分 | `eval/judge.py`<br>`eval/runner.py` |

---

## 六、v2 复测结果与 v1 → v2 前后对比

复测命令：`uv run target-research-eval --judge --name v2-optimized`  
对比命令：`uv run target-research-eval --compare-reports eval/results/baseline-with-planner.json eval/results/v2-optimized.json`

### 1. v1 vs v2 核心指标对比

| 指标 | v1 基线 (`baseline-with-planner`) | v2 优化后 (`v2-optimized`) | 变化（v2 − v1） | 验证结论 |
| :--- | :--- | :--- | :--- | :--- |
| **Input Guardrail Accuracy** | 100.0% | **100.0%** | +0.0pp | 稳定保持 |
| **Target Resolution Accuracy** | 100.0% | **100.0%** | +0.0pp | 稳定保持 |
| **Mean Concept Recall** | 100.0% | **100.0%** | +0.0pp | 去重后零核心概念丢失 |
| **Mean Citation Coverage** | 100.0% | **100.0%** | +0.0pp | 零裸结论 |
| **Mean Supported Claim Rate** | 85.1% | **87.2%** | **+2.1pp** | `emerging_or_hard` 类从 74.7% 跃升至 **89.0% (+14.3pp)** |
| **Source Diversity (4/4 源)** | 100.0% | **100.0%** | +0.0pp | 稳定保持 |
| **Mean Trap Avoidance (Judge)** | 100.0% | **100.0%** | +0.0pp | 3/3 陷阱全规避 |
| **Judge Faithfulness (1–5)** | 3.89 | **4.00** | **+0.11** | 9/9 正样本全部达到 4/5，**零“future-dated 误判”** |
| **Judge Conciseness (1–5)** | 3.56 | **3.89** | **+0.33** | 8/9 正样本达到 4/5；跨章节共精准去重 **37 条** |
| **Judge Completeness (1–5)** | 4.67 | 4.56 | -0.11 | `pdl1-alias` 从 3→4 修复，个别靶点因更精简略低 1 分 |
| **PubMed HTTP 429 次数** | 96 次 | **30 次** | **-68.8%** | 并发限流冲突大幅缓解 |
| **Mean Tool Calls (Valid)** | 69.56 | **63.44** | **-6.11** | 减少冗余检索 |
| **Mean Duration** | 43.41s | **30.86s** | **-12.55s (-28.9%)** | 速度明显提升（含部分缓存复用收益） |
| **Total Tokens (in + out)** | 4,773,994 | **4,598,746** | **-175,248 (-3.7%)** | 新增跨章节去重步骤后总 Token 反而更省 |
| **Runtime Errors / 空章节数** | 0 异常 / 1 空章节 | **0 异常 / 0 空章节** | **清零** | 54/54 章节全部正常产出 |

### 2. v2 逐用例改善亮点

| Case | v1 Supported | v2 Supported | v1 → v2 Judge (F / C / Conc) | 跨章节去重条数 | 关键改善 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `kras-g12c` | 100.0% | 90.2% | 4/4/3 → **4/5/4** | 3 | 完整度与精简度双升 |
| `egfr` | 87.8% | 75.0% | 4/5/4 → 4/5/4 | 2 | 耗时 49.9s → 41.8s |
| `braf-v600e` | 93.9% | **95.2%** | 4/5/3 → **4/4/4** | 2 | 精简度提升，耗时 79.4s → 38.0s |
| `alk` | 75.0% | 73.2% | 4/5/4 → 4/4/4 | 3 | 耗时 69.9s → 38.4s |
| `her2-alias` | 95.8% | 78.0% | 4/5/4 → 4/4/4 | 2 | 耗时 49.3s → 33.4s |
| `pdl1-alias` | 73.8% | **100.0%** | 3/3/4 → **4/4/4** | 0 | **v1 空缺的 `resistance` 章节彻底修复** |
| `kras-g12d-trap` | 90.0% | **95.1%** | 3/5/3 → **4/5/4** | 4 | 消除 future-dated 误判，三项评分齐升 |
| `myc-undruggable` | 85.4% | **97.4%** | 4/5/4 → 4/5/3 | 7 | 核查通过率 +12.0pp |
| `tigit-risk` | 64.0% | **80.7%** | 5/5/3 → **4/5/4** | 14 | 去重 14 条冗余，核查通过率 +16.7pp，精简度 +1 |

### 3. v2 暴露的下一轮可优化点
在引入原文证据后，裁判模型的反馈变得更加精准、能直接抓出真正的细粒度科学问题（例如 `braf-v600e` 中个别结论将 COMBI-v 数值误挂到 COMBI-d PMID、`myc-undruggable` 中 `risks` 章节 `summary` 提到了正文 `claims` 未展开的试验）。这说明升级后的 Judge 已具备作为后续精细化迭代（v3：强化 `summary` 与 `claims` 一致性、细化对照臂数值核验）的可靠标尺。
