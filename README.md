# Target Research Agent（肿瘤药物靶点调研 Agent）

输入一个肿瘤靶点（如 `KRAS G12C`、`HER2`、`MYC`），Agent 自动联合检索 **PubMed、Open Targets、ChEMBL、ClinicalTrials.gov** 四个权威生物医药数据源，生成结构化的 6 章节靶点调研报告。每一条结论都强制附带可点击溯源的原始文献或数据库 ID；证据不足、冲突或触发核查异常的结论不会被静默丢弃，而是显式标记并支持 **人工复核（Human-in-the-Loop）**。

---

## 核心工作流

```text
用户输入靶点（如 "KRAS G12C"）
  ↓
input_guardrail   ── Open Targets 校验合法性与基因标准化（非法输入直接拦截，0 幻觉）
  ↓
prefetch          ── 纯代码并发预取 3 个结构化库共享底表（0 次 LLM 调用）
  ↓
planner           ── 结合真实预取概览，为 6 个章节定制非重叠研究焦点
  ↓
6 章节并行深挖     ── LangGraph Send 并行运行：按章节切片注入底表 + PubMed/试验深度检索
  │                  (biology / cancer_types / approved_drugs / pipeline / resistance / risks)
  ↓
assemble_report   ── 按计划顺序组装报告 + 跨章节轻量去重（DeduplicationPlan）
  ↓
output_guardrail  ── 两道防幻觉引用核查（规则级 ID 核验 + 独立语义原文核对）
  ↓
human_review      ── [可选] 存在待复核结论时 via interrupt() 暂停，人工确认（通过/剔除/保留）后继续
```

---

## 界面演示

### 1. 实时链路面板与共享数据预取总览
左侧展示 `输入校验 → 共享数据预取（5 次并发底表调用）→ 研究计划 → 6 章节并行调研` 全过程，右侧展示 `KRAS G12C` 结构化报告与可点击原始引用：

![Web UI 总览与共享数据预取](docs/assets/demo-overview.png)

### 2. 四源交叉引用与语义护栏拦截
每条结论附带可点击跳转的 `ChEMBL`、`ClinicalTrials (NCT)`、`Open Targets` 与 `PubMed (PMID)` 溯源芯片；当结论中的数值未被所引摘要直接覆盖时，`output_guardrail` 自动标黄并给出中文复核原因：

![多源引用与语义核查拦截](docs/assets/demo-citations.png)

### 3. 人工复核（Human-in-the-Loop）暂停与决策
开启「人工复核」后，流程通过 LangGraph `interrupt()` 暂停，筛选「待复核」即可逐条查看原因并选择 **通过 / 剔除 / 保留标记**，提交后从检查点无缝恢复产出终稿：

![人工复核交互界面](docs/assets/demo-hitl.png)

---

## 核心特性

- **四源独立 MCP 架构**：将 PubMed、Open Targets、ChEMBL、ClinicalTrials.gov 封装为 4 个独立 stdio MCP Server（MCP SDK v2），共享统一韧性 HTTP 底座（超时、限速、指数退避重试、SQLite 本地缓存），上游故障转为可行动 `ToolError` 回传模型降级处理。
- **共享预取 + 并行章节 + 断点续跑**：前置 `prefetch` 避免 6 个章节重复拉取同一批基础数据；`LangGraph Send` 并发执行 6 个上下文隔离的子图；底层接入 `AsyncSqliteSaver` Checkpointer，任意章节因超时/网络中断后可按 `thread_id` 从断点恢复、不重跑已完成章节。
- **两道防幻觉闭环 + 人工复核**：子图 `finalize` 校验所有引用 ID 必须来自本次实际检索/预取；父图 `output_guardrail` 对照原始证据片段做语义核查；在 Web UI 中可一键开启 HITL，对存疑结论逐条决策。
- **全链路轨迹追踪与 Web 看板**：所有节点、模型调用、工具调用、耗时、Token 与异常自动写入 SQLite（`.cache/trajectory.db`），提供 FastAPI + 静态前端实时看板与历史记录回放。
- **评测驱动迭代（Eval-Driven Development）**：内置 12 条四象限分层金标准评测集、三层自动指标与独立裁判（LLM-as-a-Judge），支持关闭 Planner 消融实验、多模型对比及离线 A/B 差异报表。

---

## 实测评测亮点（v1 → v2 闭环迭代）

基于 12 条分层金标准靶点（4 经典靶点 + 3 别名/突变陷阱 + 2 难成药/高风险 + 3 负样本），被测模型 `deepseek-flash`，独立裁判 `claude-sonnet-5-5`：

| 指标 | v1 基线 | v2 优化后 | 提升 |
| :--- | :--- | :--- | :--- |
| Input Guardrail / 靶点解析 / 概念召回 / 4 源覆盖 / 反幻觉陷阱 | 全 100.0% | **全 100.0%** | 全满分保持 |
| 引用核查通过率（Supported Claim Rate） | 85.1% | **87.2%** | **+2.1pp**（难成药类 +14.3pp） |
| 独立裁判忠实度 / 精简度（1–5 分） | 3.89 / 3.56 | **4.00 / 3.89** | **+0.11 / +0.33**（跨章节去重 37 条） |
| 空章节数 / 运行异常 | 1 / 0 | **0 / 0** | 54/54 章节全正常产出 |
| PubMed HTTP 429 限流次数 | 96 次 | **30 次** | **-68.8%** |
| 单用例平均耗时 / 总 Token | 43.41s / 4.77M | **30.86s / 4.60M** | **-28.9% / -175K** |

详细数据、Planner 消融实验与误差分析见 [docs/eval-results.md](docs/eval-results.md)。

---

## 文档导航

| 文档 | 内容说明 |
| :--- | :--- |
| [docs/agent-design.md](docs/agent-design.md) | Agent 架构设计：LangGraph 状态图、护栏、Hooks、轨迹追踪、断点续跑与人工复核 |
| [docs/data-sources.md](docs/data-sources.md) | 四大外部数据源接入原理、共享底表预取、防漏查机制、4 级上下文压缩与引用核查 |
| [docs/evaluation.md](docs/evaluation.md) | 评测体系设计：评测数据来源、12 条金标准结构、三层指标、LLM-as-a-Judge 与 A/B 实验 |
| [docs/eval-results.md](docs/eval-results.md) | 实测结果报告：12 条基线明细、Planner 消融对比、误差分析及 v1 → v2 优化复测验证 |

---

## 目录结构

```text
src/target_research_agent/
  mcp_servers/   # 4 个数据源 MCP Server（pubmed / open_targets / chembl / clinicaltrials）与共享 _http.py
  agent/         # LangGraph 父图/章节子图、共享预取、Prompt、Pydantic 模型、轨迹追踪与入口
  api/           # FastAPI 后端（任务调度、链路蒸馏、人工复核恢复接口）
  eval/          # 评测引擎（数据集加载、三层指标计算、LLM 裁判、CLI 运行器与 A/B 对比）
eval/
  datasets/      # 12 条分层金标准评测集（gold_targets.jsonl）
  run_eval.py    # 评测命令行入口
web/             # 轻量前端（实时链路面板、结构化报告、引用溯源芯片、人工复核交互）
docs/            # 架构、数据源、评测原理与实测结果文档
tests/           # 单元测试与真实外网 API 集成测试
```

---

## 快速开始

### 1. 安装依赖与配置环境变量

```bash
uv sync
```

在项目根目录创建 `.env`（兼容国内任意 OpenAI 协议大模型，如 DeepSeek / Qwen / GLM）：

```env
# 主调研模型（必填）
LLM_BASE_URL=https://api.deepseek.com
LLM_API_KEY=your_api_key
LLM_MODEL=deepseek-chat

# 可选：对比模型 / 独立评测裁判模型
COMPARE_LLM_BASE_URL=https://your-endpoint/v1
COMPARE_LLM_API_KEY=your_compare_key
COMPARE_LLM_MODEL=your_compare_model

# 可选：提高 PubMed 限流额度（无 Key 为 3 req/s，配置后为 10 req/s）
NCBI_API_KEY=
NCBI_EMAIL=
```

### 2. 启动 Web 看板（推荐）

```bash
uv run target-research-web
```

浏览器打开 `http://127.0.0.1:8000/`，输入靶点（如 `KRAS G12C`）即可实时查看链路过程、结构化报告、可点击原始引用，以及人工复核暂停与恢复流程。

### 3. CLI 运行与轨迹排查

```bash
# 完整 6 章节调研（支持 --sections 指定章节，--no-planner 关闭规划，--thread-id 断点续跑）
uv run target-research-agent "KRAS G12C" --show-trace

# 单章节快速冒烟
uv run target-research-agent "KRAS G12C" --section biology

# 查看历史运行列表与单次轨迹树
uv run target-research-agent --list-runs
uv run target-research-agent --trace <RUN_ID>
```

### 4. 运行评测与 A/B 对比

```bash
# 2 条用例快速冒烟
uv run target-research-eval --ids kras-g12c neg-fake-gene --sections biology approved_drugs --name smoke

# 全量 12 条金标准评测（开启独立裁判）
uv run target-research-eval --judge --name baseline

# 关闭 Planner 消融实验并输出 A/B 对比表
uv run target-research-eval --no-planner --judge --name no-planner
uv run target-research-eval --compare-reports eval/results/no-planner.json eval/results/baseline.json
```

### 5. 开发测试与单独启动 MCP Server

```bash
# 单元测试（默认不访问外网）与代码检查
uv run pytest -q
uv run ruff check .

# 真实外部 API 集成测试（需要能直连 NCBI / EBI / ClinicalTrials.gov）
uv run pytest -m network -v

# 单独以 stdio 方式运行各 MCP Server
uv run pubmed-mcp
uv run open-targets-mcp
uv run chembl-mcp
uv run clinicaltrials-mcp
```
