# Agent 架构设计：在 LangGraph 上落地 OpenAI Agents SDK 核心范式

本项目使用 **LangGraph** 作为编排框架，但在 Agent 循环、护栏、生命周期 Hook、轨迹追踪与子图隔离上，吸收并重构了 [OpenAI Agents SDK](https://github.com/openai/openai-agents-python)（MIT）的工程设计思想（只借鉴设计，不拷贝代码）。

**为什么不直接使用 OpenAI Agents SDK？**
- 靶点调研报告具有**固定的 6 章节模板**，LangGraph 能用显式状态图精确控制执行流程，并原生提供 SQLite Checkpointer（故障断点续跑）与 `interrupt()`（人工复核暂停与恢复）。
- 项目需在国内稳定运行并支持 OpenAI 协议的国产大模型（DeepSeek、Qwen、GLM 等），不依赖 OpenAI Responses API 或海外闭源 Tracing 后端。

---

## 一、采纳的核心设计

### 1. 带轮次上限的 Runner 循环（Runner loop + max_turns）
- **原设计**：`Runner.run()` 循环执行 `模型推理 → 工具调用 → 回填结果`，直到输出终稿或触及 `max_turns`。
- **本项目实现**（`agent/section_graph.py`）：每个报告章节是一个独立子图 `agent ↔ tools → finalize`。通过 `max_turns`（默认 8 轮）封顶，并在倒数两轮分别注入“仅剩 1 轮工具调用”和“最终收尾、停止调用工具”的温和提示（graceful wrap-up）；若模型仍强行调用工具而触及上限，则自动丢弃未响应的末尾工具调用进入 `finalize`，并将该章节显式标记为 `needs_review (turn limit reached)`，不导致整份报告崩溃。

### 2. 结构化终稿输出与修复重试（Structured output）
- **原设计**：用 Pydantic `output_type` 校验模型最终回答。
- **本项目实现**（`agent/models.py`、`agent/section_graph.py`）：定义严格的 Pydantic `Report` / `Section` / `Claim` / `Citation` 模型。`finalize` 节点使用 provider-neutral 的工具调用绑定 `SectionDraft`（兼容国内中转服务，不强依赖 `tool_choice="required"`）。解析或校验失败时，将具体错误信息回传模型进行一次定向修复重试（同时显式提示所有检索工具已关闭）；若仍失败则降级为 `needs_review` 并保留错误说明。消息历史发送前经过 `sanitize_tool_messages()` 清洗，防止偶发 `tool_call_id` 不完整导致的 400 错误。

### 3. 可行动的工具错误回传（Actionable tool errors）
- **原设计**：将工具异常封装为消息返回给模型，而非直接中断进程。
- **本项目实现**（`mcp_servers/*.py`、`agent/mcp_tools.py`）：4 个 MCP Server 共享 `_http.py` 韧性客户端（超时、限速、重试、SQLite 缓存）。上游持续失败或 404 时抛出带明确指引的 `ToolError`（例如 `"PubMed unavailable after retries... continue without PubMed evidence"`，严禁泄露密钥），经 LangChain `ToolException` 回传给模型，使其能改词重试或切换数据源继续调研。

### 4. 双重护栏（Input / Output Guardrails）
- **输入护栏（`input_guardrail`）**：通过 Open Targets `resolve_target` 校验用户输入是否为合法基因/靶点（支持带突变名如 `KRAS G12C` 自动回退解析基础基因 `KRAS`）。非法输入、空字符串或非靶点问句直接短路结束，返回 `status="rejected"`。
- **输出护栏（`output_guardrail`）**：两道防幻觉引用核查：
  1. 规则级（子图 `finalize`）：核对每条结论引用的 PMID / Ensembl / EFO / ChEMBL / NCT ID 是否真实出现在本次工具返回或预取底表中；
  2. 语义级（父图 `output_guardrail`）：按 `source:id` 取出原始证据片段交由独立校验调用逐条核对。不支持或缺少原文的结论**绝不静默删除**，而是标记 `needs_review` 并附上中文原因。

### 5. 共享预取与并行子图（Prefetch + Sub-agents via Send）
- **共享底表预取（`prefetch` 节点）**：在 `input_guardrail` 之后、规划之前，纯代码通过 `asyncio.gather` 一次性并发拉取 Open Targets、ChEMBL、ClinicalTrials.gov 的公共结构化底表（0 次 LLM 调用），既兜底核心结构化召回，又消除 6 个章节重复查基础工具的浪费。
- **子图隔离与并行（`LangGraph Send`）**：每个报告章节在独立 `section_graph` 子图中并行运行，仅接收经 `build_section_prefetch()` 裁剪后的本章节相关底表切片；结束后仅向父图交回结构化 `Section` 与紧凑 `evidence` 片段，不透传原始多轮工具对话历史，保持上下文精简。
- **跨章节去重（`assemble_report`）**：按计划顺序汇总所有并行章节后，执行一步轻量的 `DeduplicationPlan` 跨章节去重（只删冗余 `claim_key`，不改写正文和引用，每章保底至少 3 条）。

### 6. 统一生命周期 Hook 与轨迹追踪（Hooks + Tracing）
- **本项目实现**（`agent/tracing.py`）：通过 `TrajectoryCallbackHandler` 统一拦截所有图节点（`node`/`guardrail`）、模型调用（`llm`）和工具调用（`tool`），以嵌套 `trace → spans` 结构实时持久化到 SQLite（`trajectory` 表，记录输入、输出、耗时、输入/输出 Token、费用和错误）。
- 业务节点自身不散落打日志；FastAPI 前端看板（`api/app.py`）、CLI `--trace` 和离线评测（`eval/`）全部直接消费这张轨迹表。

### 7. 持久化检查点与人工复核（Checkpointer + HITL）
- **断点续跑**：父图绑定 `AsyncSqliteSaver`（后续可无缝切换 Postgres），每个节点及并行分支完成后持久化状态。运行中断后以同一 `thread_id` 重启即可从最后完成步骤恢复，已完成的并行章节不会重跑。
- **人工复核**：开启 `human_in_the_loop=True` 且报告存在 `needs_review` 结论时，进入 `human_review` 节点并通过 LangGraph `interrupt()` 暂停；用户在 Web UI 对每条存疑结论选择 **通过 / 剔除 / 保留标记** 后，通过 `Command(resume=...)` 无需重启 MCP Server 直接恢复并产出终稿。

---

## 二、未采纳的设计及原因

| OpenAI SDK 特性 | 决策 | 原因 |
| :--- | :--- | :--- |
| Handoffs（动态控制权移交） | 跳过 | 靶点报告流程由 6 章节模板固定，不需要 Agent 之间动态移交控制权；并行子图已覆盖任务委派。 |
| Hosted tools / Responses API / OpenAI Tracing 后端 | 跳过 | 不适合国内多模型（DeepSeek/Qwen/GLM）自主部署场景。 |
| Realtime / Voice / Computer Use | 跳过 | 超出生物医药文献与数据库调研范围。 |
| Session Compaction（会话压缩） | 暂缓 | 共享预取 + 独立章节子图已经把单次上下文控制在安全范围内，仅在单章节超长时再引入。 |

---

## 三、借鉴 Claude Code 的交互理念

| 理念 | 本项目落地方式 |
| :--- | :--- |
| 显式研究计划（Planning / Todo list） | 状态图中显式维护 `plan` 字段，由 `planner` 节点结合预取概览填写每章 `focus`，完成后逐项标为 `done`，并支持 `--no-planner` 消融实验验证其真实价值。 |
| 风险动作前的人工确认 | 存在未通过引用核查的结论时，通过 LangGraph `interrupt()` 暂停交由人工审核确认。 |

---

## 四、状态图总览

```text
input
  └─> input_guardrail（Open Targets 靶点校验；不合法则短路 END）
        └─> prefetch（纯代码并发预取 Open Targets / ChEMBL / ClinicalTrials 底表；0 次 LLM 调用）
              └─> planner（基于预取概览生成 6 章节非重叠研究计划）
                    └─> [LangGraph Send 并行派发 6 个 section 子图：agent <-> tools -> finalize]
                          └─> assemble_report（按计划保序组装 + 跨章节去重 DeduplicationPlan）
                                └─> output_guardrail（对照预取 + 检索证据逐条语义核查引用）
                                      └─> [可选 human_review：interrupt() 等待人工复核]
                                            └─> END（最终 Pydantic Report）

* TrajectoryCallbackHandler 全程记录嵌套 span 至 SQLite trajectory 表
* AsyncSqliteSaver 在每个节点完成后保存检查点，支持故障断点续跑
```

---

## 五、架构一句话总结

> 本项目参考 OpenAI Agents SDK 的工程范式，在 LangGraph 上以显式状态图完整落地了带轮次上限的 Runner、输入/输出双护栏、共享底表预取 + 6 章节并行子图、统一轨迹追踪、SQLite 断点续跑与 `interrupt()` 人工复核；同时放弃了不适合固定报告模板的动态 Handoffs，并在国内多模型环境下完成了基于 12 条金标准评测集的 v1 → v2 闭环优化。
