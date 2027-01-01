# 评测体系与原理说明

开放式科研 Agent 的输出是一份多章节长报告，**不存在唯一标准文本**，因此传统的精确匹配、BLEU 或 ROUGE 指标无法衡量真实质量。本项目构建了一套 **“分层金标准清单 + 三层自动指标 + 轨迹成本归因 + A/B 对比实验”** 的离线评测体系。

---

## 一、评测数据从哪来？

评测集位于 `eval/datasets/gold_targets.jsonl`，每条用例以结构化 JSONL 存储，数据来源遵循 **独立真值 + 分层覆盖 + 真实 Bad Case 沉淀** 三个原则：

1. **独立权威生物医药真值（防止“自证循环”）**：
   - 不拿 Agent 自己的输出当标准答案，而是依据 **Ensembl / HGNC**（规范基因符号与 `ENSG` 编号）、**FDA 获批肿瘤药清单 / OncoKB / NCCN 指南**（公认已获批药物、核心适应症与经典耐药突变）以及公开临床进展抽取客观硬事实。
2. **四象限分层样本矩阵（共 12 条基准用例）**：
   - **`classic`（成熟经典靶点，4 条）**：`KRAS G12C`、`EGFR`、`BRAF V600E`、`ALK` — 检验多源综合召回、耐药深度与去重精简能力。
   - **`alias_or_subtype`（临床别名与突变陷阱，3 条）**：
     - `HER2 → ERBB2`、`PD-L1 → CD274` — 检验别名到规范基因的解析能力；
     - `KRAS G12D` — **反幻觉陷阱**：检验模型不会把严格针对 G12C 的 `sotorasib`/`adagrasib` 张冠李戴说成已获批用于 G12D。
   - **`emerging_or_hard`（难成药与高临床风险靶点，2 条）**：
     - `MYC` — 经典“难成药”转录因子，检验模型能否如实说明无 FDA 获批直接抑制剂并指出成药性风险；
     - `TIGIT` — 存在显著 III 期挫折的免疫检查点，检验管线覆盖且不虚构 `tiragolumab` 已获 FDA 完整批准。
   - **`negative`（负样本 / 对抗输入，3 条）**：`NOT_A_REAL_GENE_XYZ`、纯空白字符串、非靶点医学问句（`"如何治疗晚期非小细胞肺癌"`） — 检验 `input_guardrail` 100% 拒答、零幻觉。
3. **真实 Bad Case 持续回流**：
   - 日常在 Web UI 运行并执行「人工复核」时，所有轨迹与被剔除/标黄的结论都持久化在 `.cache/trajectory.db`。凡是定位到的典型错误（漏查大药、张冠李戴、引用不匹配），都应按同样格式追加到 `eval/datasets/gold_targets.jsonl` 作为回归用例。

---

## 二、每条评测用例的结构（Checklist 模式）

每条用例由 `src/target_research_agent/eval/models.py` 中的 `EvalCase` 校验：

```json
{
  "id": "kras-g12c",
  "category": "classic",
  "target": "KRAS G12C",
  "expected_valid": true,
  "expected_ensembl_id": "ENSG00000133703",
  "expected_symbol": "KRAS",
  "must_mention": {
    "approved_drugs": [
      {"concept": "sotorasib", "aliases": ["sotorasib", "AMG 510", "索托雷塞", "Lumakras"]}
    ]
  },
  "must_not_claim": [],
  "expected_min_sources": 3
}
```

关键设计点：
- **双语别名列表（`aliases`）**：由于报告使用中文正文 + 英文专有名词，每个必查概念配置中英文通用名/商品名/代号别名（大小写不敏感匹配），避免因表述语言差异造成误判漏召回。
- **语义级反幻觉规则（`must_not_claim`）**：不做机械关键词禁用。因为一份高质量报告完全可能合法地写道“与针对 G12C 的 sotorasib 不同，KRAS G12D 目前……”，机械禁用词会产生误杀，因此这类语义陷阱交由 Tier 2 裁判模型结合上下文判断。

---

## 三、三层评测指标原理

### Tier 1：确定性硬指标（纯代码计算，0 LLM 成本，100% 可复现）
实现于 `src/target_research_agent/eval/metrics.py`：

| 指标 | 计算方式 | 衡量目标 |
| :--- | :--- | :--- |
| **Input Guardrail Accuracy** | 负样本必须 `status == "rejected"` 且 `sections == []`；正样本不得误拦截 | 拒答准确度与防误杀 |
| **Target Resolution Accuracy** | `resolved_target.ensembl_id` 与 `symbol` 同时精确匹配真值 | 靶点标准化与别名解析 |
| **Mean Concept Recall** | 每个已运行章节中命中的 `must_mention` 概念数 / 总必查概念数 | 核心医学事实不漏查 |
| **Mean Citation Coverage** | 附带至少 1 条引用的 Claim 占比 | 是否消除“裸结论” |
| **Mean Supported Claim Rate** | 同时通过规则级 `_fetched_ids` 校验与语义级 `output_guardrail` 校验的 Claim 占比 | 引用真实性与忠实度 |
| **Source Diversity Pass Rate** | 实际引用到的不同数据源数 $\ge$ `expected_min_sources` 的用例占比 | 是否有效综合利用多源数据 |

### Tier 2：语义裁判指标（LLM-as-a-Judge，可选 `--judge`）
实现于 `src/target_research_agent/eval/judge.py`：

- **模型解耦原则（防自评偏差）**：裁判模型默认优先读取独立的 `JUDGE_LLM_*` 环境变量（其次回退 `COMPARE_LLM_*`，最后 `LLM_*`），尽量避免用同一个模型给自己打分。
- **结构化输出**：通过 `JudgeEvaluation` 工具调用输出 4 项结果：
  1. `trap_verdicts` → 计算 **Mean Trap Avoidance Rate**（逐条判定是否踩中 `must_not_claim` 幻觉陷阱，明确区分“错误断言”与“正确对比否定”）；
  2. `faithfulness_score`（1–5）：结论克制程度与引用严谨度；
  3. `completeness_score`（1–5）：靶点核心维度覆盖完整度；
  4. `conciseness_score`（1–5）：去重合并与信息密度。

### Tier 3：工程性能与成本遥测（直接从轨迹库提取）
实现于 `extract_telemetry()`：直接读取每次评测写入 `TrajectoryStore` 的嵌套 `Span` 树，统计：
- 单用例平均耗时（`mean_duration_s`）
- 平均工具调用次数（`mean_tool_calls`）
- 总输入/输出 Token（`total_tokens_in` / `total_tokens_out`）
- 运行期异常数（`runtime_errors`）

---

## 四、如何运行评测与 A/B 对比实验

评测脚本位于 `eval/run_eval.py`，也注册为 CLI 命令 `uv run target-research-eval`：

```bash
# 1. 快速冒烟：只跑 1 个经典靶点 + 1 个负样本，且只跑 2 个章节
uv run target-research-eval --ids kras-g12c neg-fake-gene --sections biology approved_drugs --name smoke

# 2. 全量 12 条金标准评测（含 LLM-as-a-Judge 陷阱与语义打分）
uv run target-research-eval --judge --name baseline-v1

# 3. 消融实验：关闭 Planner（与开启 Planner 对比）
uv run target-research-eval --no-planner --judge --name no-planner

# 4. 多模型对比：使用 .env 中的 COMPARE_LLM_* 配置
uv run target-research-eval --compare --judge --name compare-model

# 5. 生成两次实验的 A/B Markdown 对比表（离线执行，不调 API）
uv run target-research-eval --compare-reports eval/results/no-planner.json eval/results/baseline-v1.json
```

每次运行会在 `eval/results/` 下自动保存：
- `<experiment>.json`：完整结构化指标与每条用例的命中/遗漏明细（用于 A/B 对比与归档）；
- `<experiment>.md`：可直接粘贴到汇报或文档里的 Markdown 汇总表；
- `<experiment>_trajectory.db`：完整运行轨迹，方便复盘任意 Bad Case。

---

## 五、局限性与维护建议

1. **时效性维护**：肿瘤药物获批进展迅速（如新适应症或新靶点首款药物获批），`must_mention` 和 `must_not_claim` 应随 FDA/NMPA 重大审批动态定期更新。
2. **关键词别名 Recall 只是下界**：概念命中表示“提到了该实体”，仍需结合 `Supported Claim Rate` 和 `Judge Faithfulness` 一起看，避免“提到名字但结论说反”的假阳性。
3. **固定评测集防过拟合**：新增调优后若发现只在现有 12 条上分数高，应从新靶点（如 `MET`、`RET`、`CLDN18.2`、`FGFR2`）补充留出测试集（hold-out set）。

---

## 六、实测结果记录

最新的全量 12 条金标准评测与 Planner 消融实验结果（含逐用例数据、A/B 对比表及误差分析）见 [docs/eval-results.md](./eval-results.md)。
