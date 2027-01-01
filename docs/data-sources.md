# 数据源接入与检索设计说明

本项目通过 4 个独立的 MCP Server 接入生物医药公开数据源，覆盖靶点调研的四个正交维度：**文献、基因-疾病关联、药物/药化信息、临床试验管线**。

---

## 一、四个外部数据源分别是什么数据？

| 数据源 | 背后机构 / API | MCP Server 与工具 | 核心数据内容 | 最适合回答的章节问题 |
| :--- | :--- | :--- | :--- | :--- |
| **PubMed** | 美国 NIH / NCBI E-utilities (`esearch` + `efetch`) | `mcp_servers/pubmed.py`<br>`search_pubmed`, `fetch_abstracts` | 论文标题、结构化摘要、期刊、年份、作者、DOI（引用 ID：`PMID`） | 生物学机制、关键临床疗效、**耐药机制**、最新研究进展 |
| **Open Targets** | EMBL-EBI / Sanger 联合平台（GraphQL v4） | `mcp_servers/open_targets.py`<br>`resolve_target`, `get_target_profile`, `get_target_diseases` | 规范基因身份（`ENSG...`）、功能描述、**成药性（tractability）**、安全性风险（safety liabilities）、靶点-癌种关联评分（`EFO_...`） | 输入靶点合法性校验、**相关癌种排名**、成药性与靶点安全风险 |
| **ChEMBL** | EMBL-EBI（REST API） | `mcp_servers/chembl.py`<br>`search_chembl_targets`, `get_target_drugs`, `get_molecule_details` | 靶点-药物作用机制（`mechanism`）、分子元数据（`max_phase=4` 为已获批、首次获批年份、分子类型、黑框警告/撤市标记）、药物适应症（引用 ID：`CHEMBL...`） | **已获批药物清单**、作用机制与药物形态（小分子/抗体等）、黑框警告与撤市风险 |
| **ClinicalTrials.gov** | 美国 NIH 临床试验注册库（REST API v2） | `mcp_servers/clinicaltrials.py`<br>`search_clinical_trials`, `get_trial_details` | 临床试验 `NCT` 编号、分期（Phase 1–4）、招募状态、申办方、入组人数、干预方案（含联合用药）、主要/次要终点、**终止原因（`why_stopped`）** | **在研管线**、关键 III 期试验、联合用药克服耐药、因毒性或无效终止的临床风险 |

一句话分工：**Open Targets 定“靶点与癌种”，ChEMBL 定“药”，ClinicalTrials 定“临床管线”，PubMed 补“机理、疗效细节与耐药”。**

---

## 二、底层接入与实现原理

### 1. 统一韧性 HTTP 层 + MCP 进程隔离
- 每个数据源封装为独立的 stdio MCP Server（基于 MCP SDK v2 的 `MCPServer`），通过 `agent/mcp_tools.py` 中的 `all_server_params()` 与 `AsyncExitStack` 统一拉起、检测无重名冲突后包装为 LangChain `StructuredTool`（共 10 个工具）。
- 启动子进程时仅透传白名单环境变量（`CACHE_DIR`、`NCBI_API_KEY`、`NCBI_EMAIL`），不向子进程泄露代理环境变量。
- 所有外网请求共享 `mcp_servers/_http.py` 的 `CachedHttpClient`：
  - `trust_env=False` 直连，避免本地代理干扰；
  - 按数据源配置请求间隔限速（Open Targets `0.1s`、PubMed `0.11s/0.34s`、ChEMBL `0.15s`、ClinicalTrials `0.2s`）；
  - 遇到超时、连接错误、HTTP 429 或 5xx 自动指数退避重试（支持 `Retry-After`）；
  - 响应缓存在 `.cache/http_cache.db`（SQLite，默认 TTL 7 天），相同请求直接命中本地缓存。
- 上游持续失败或 404 时，统一转为带可行动建议的 `ToolError` 返回给模型，由 Agent 自主重试、改词或换数据源继续调研，不中断整份报告。
- 工具入参均使用 Pydantic `Annotated[..., Field(...)]` 做强校验（如 `^ENSG\d{11}$`、`^CHEMBL\d+$`、`^NCT\d{8}$`、合法分期/状态枚举），在发 HTTP 请求前拦截错误参数。

### 2. 数据源专项适配细节
- **ChEMBL 多端点关联聚合**：
  - `search_chembl_targets` 先扩大召回（`min(max(max_results * 4, 20), 50)`），再在本地优先过滤 `Homo sapiens`，并按 **精确基因符号匹配 > `SINGLE PROTEIN` > 原相关性** 排序，避免小鼠同源蛋白或蛋白家族排在前面导致查不到药物。
  - `get_target_drugs` 内部一次完成三步关联：先查 `mechanism.json` 拿作用机制与分子 ID → 按每批 40 个（`molecule_chembl_id__in`）查 `molecule.json` 补齐临床分期、获批年份与安全警示 → 先按 `min_phase` 过滤排序截断后，**只对保留的药物**批量查 `drug_indication.json` 并去重保留每个适应症的最高分期。
- **ClinicalTrials.gov API v2 过滤语法**：
  - API v2 没有顶层 `filter.phase` 参数（直接传会返回 HTTP 400），因此 `build_search_params` 将分期条件映射为官方 Essie 表达式 `filter.advanced=AREA[Phase](PHASE2 OR PHASE3)`，状态过滤映射为 `filter.overallStatus=...`。

---

## 三、大模型如何决定该查哪个数据源？（共享预取 + 并行深挖）

系统采用 **“前置共享预取 + 按章节精准切片注入 + 并行深挖”** 的混合架构，兼顾速度、上下文隔离与不漏查：

1. **前置共享预取（`prefetch` 节点，0 次 LLM 调用）**：
   在 `input_guardrail` 解析出靶点 `Ensembl ID` 后，纯代码通过 `asyncio.gather` 一次性并发拉取四个公共底表：
   - Open Targets：`get_target_profile` + `get_target_diseases`
   - ChEMBL：`search_chembl_targets → get_target_drugs`
   - ClinicalTrials.gov：`search_clinical_trials` 概览（若突变名无结果则自动回退到基础基因名）
   预取结果同时写入 `ReportState["evidence"]`，让后续 `output_guardrail` 可直接核验引用。
2. **基于真实底表的 Planner 规划**：
   `planner` 会收到一份极简的预取摘要（如已获批药数量、关联疾病 Top 列表、临床试验总数），据此为各章节生成贴合实际数据的研究重点，而非凭记忆猜测。
3. **按章节精准切片注入 + LangGraph `Send` 并行深挖**：
   父图通过 LangGraph `Send` API **并行派发** 6 个 `run_section` 子图，且通过 `build_section_prefetch()` **只把每个章节相关的底表切片注入该子图**（例如 `biology` 只看 profile、`cancer_types` 只看 diseases、`approved_drugs` 只看 `max_phase=4` 药物与三/四期试验、`risks` 只看 `safety_liabilities` + 黑框警告 + 终止试验）。
   - 章节不再重复调用已预取的基础工具，省下大量 LLM 推理轮次和 Token；
   - 每个章节把有限的 `agent ↔ tools` 轮次集中在自己独有的长尾深挖上（PubMed 专题文献、`get_molecule_details`、`get_trial_details`、定向过滤试验等）。
4. **工具 Schema 自描述 + Prompt 路由表**：
   每个工具的 `docstring` / Pydantic 参数说明与 `SYSTEM_PROMPT` 协同指引模型在深挖阶段选用合适数据源。

---

## 四、如何保证数据尽量不“漏查”？

### 已实现的 6 层防漏机制
1. **确定性共享预取（核心结构化源必查）**：Open Targets、ChEMBL、ClinicalTrials.gov 的基础结构化底表在 `prefetch` 节点由代码强制并发拉取，不再依赖模型“想起来才调”。
2. **固定 6 章节模板 + 前置规划（Planner）**：把靶点调研拆成正交的 6 个维度并基于预取概览生成章节研究重点，避免遗漏药物、管线或风险。
3. **靶点标准化与回退解析**：`input_guardrail` 先通过 Open Targets 校验靶点，对带突变的输入（如 `KRAS G12C`）自动回退解析基础基因符号（`KRAS` → `ENSG00000133703`）；ClinicalTrials 预取若用突变名无结果也会自动回退基础基因名。
4. **服务端先按重要性排序再截断**：
   - ChEMBL `get_target_drugs` 按 `max_phase` 降序、首次获批年份降序排列，确保已上市药物和后期管线排在最前；
   - Open Targets 疾病按综合证据分降序；
   - PubMed 按相关性（`sort=relevance`）排序。
5. **返回 `total_count` + 服务端定向过滤**：搜索工具均返回总命中数 `total_count`。当总量较大时，模型可通过 `min_phase`、`phases`、`statuses`、`condition`、`intervention`、`min_year` 做二次精准检索，而不是盲目扩大单次拉取量。
6. **失败可见与超限显式标黄**：工具报错以 `ToolError` 反馈给模型便于改词/换源补查；若触及 `max_turns` 仍未收尾，章节会被显式标记 `needs_review (turn limit reached)`，不静默放行。

### 当前边界与后续加强方向
- **深挖阶段仍由 LLM 自主决策**：PubMed 专题检索及试验/分子详情钻取由模型按需决定，尚未做强制规则约束。
- **单页上限**：ChEMBL `mechanism.json` 单次上限 100 条、ClinicalTrials 暂未做 `pageToken` 自动翻页（当前依赖服务端排序和精准过滤覆盖核心条目）。
- **后续改进**：可在 `eval/` 中构建带关键实体清单的金标准评测集（例如 `KRAS G12C` 必含 `sotorasib`、`adagrasib`、`CodeBreaK 200`）以量化召回率。

---

## 五、查出来数据很多时，如何保证精简性？

系统通过 **4 级漏斗压缩** 控制上下文体积并避免报告冗余：

1. **第一级：MCP 服务端裁剪与去重（进入模型前降噪）**
   - 所有 `parse_*` 函数仅保留高信号字段，剔除化学结构、大量试验中心地址等冗余内容。
   - **两步检索（Search → Fetch）**：PubMed 先返 PMID 列表，模型筛选 Top 5–10 再 `fetch_abstracts`；ClinicalTrials 先返摘要列表，仅对关键试验调 `get_trial_details`。
   - **字段硬截断与去重**：
     - ChEMBL：适应症按名称去重并保留最高分期，每药最多保留 5 条适应症（详情接口 15 条），同义词限 8 个；
     - ClinicalTrials：干预方案限 10 条（详情 15 条，描述截断 300 字）、癌种限 8 条、主/次要终点各限 5 条、`brief_summary` 截断 1500 字、`eligibility.criteria` 截断 1000 字；
     - PubMed：作者超过 3 人折叠为 `et al.`；
     - Open Targets：每疾病仅留 `top_sources[:5]`，`tractability` 仅保留 `value=True` 条目。
2. **第二级：章节子图上下文隔离（架构级减负）**
   - 每个章节在独立的 `section_graph` 子图中运行。工具返回的原始报文只留在子图内部，结束后仅将结构化 `Section`（总结 + 结论列表）返回父图，避免 6 个章节的原始检索内容不断叠加。
3. **第三级：Finalize 阶段强约束收敛**
   - `FINALIZE_PROMPT` 要求每章节输出 **1–2 句总结 + 严格 5–8 条按重要性排序的结论**，并将多源/多文献指向同一事实的内容合并为单条多引用结论。
4. **第四级：Evidence Map 限长索引（轻量护栏核查）**
   - `section_graph.py` 中的 `_extract_evidence_map` 按 `source:id` 提取紧凑证据片段（单条上限 1000–2500 字，合并上限 3500 字），`output_guardrail` 仅向校验模型发送**实际被结论引用到的 ID 片段**。

---

## 六、两道防幻觉引用核查闭环

四个数据源均接入了统一的引用防幻觉闭环（与前端 `web/app.js` 的可点击溯源链接对齐）：

1. **第一道（规则级 ID 存在性校验）**：`section_graph.py` 的 `_fetched_ids()` 扫描本次章节所有 `ToolMessage`，收集真实返回过的 `pmid`（`pubmed`）、`ensembl_id`/`disease_id`（`open_targets`）、`target_chembl_id`/`molecule_chembl_id`（`chembl`）、`nct_id`（`clinicaltrials`）。引用未检索过的 ID 或无引用的结论会直接标记为 `needs_review`。
2. **第二道（语义级证据核查）**：父图的 `output_guardrail` 节点按 `source:id` 从 `evidence` 取出对应原始证据片段，交由独立 LLM 逐条核对结论是否被原文直接支持；若不支持或缺少原文，保留结论并标 `needs_review`（在 HITL 模式下暂停等待人工确认）。
