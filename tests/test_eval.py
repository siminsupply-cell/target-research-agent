from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from target_research_agent.agent.models import Citation, Claim, Report, ResolvedTarget, Section
from target_research_agent.agent.tracing import Span
from target_research_agent.eval.judge import evaluate_with_judge, extract_evidence_from_spans
from target_research_agent.eval.metrics import (
    aggregate_summary,
    extract_telemetry,
    format_comparison_markdown,
    format_markdown_report,
    load_dataset,
    score_case,
)
from target_research_agent.eval.models import (
    ConceptSpec,
    EvalCase,
    EvalRunReport,
    JudgeEvaluation,
    TrapVerdict,
)
from target_research_agent.eval.runner import main as eval_main
from target_research_agent.eval.runner import run_evaluation

from .fake_llm import ScriptedChatModel, tool_call

pytestmark = pytest.mark.anyio

GOLD_DATASET = Path(__file__).resolve().parents[1] / "eval" / "datasets" / "gold_targets.jsonl"


def test_gold_dataset_loads_and_covers_all_four_categories():
    cases = load_dataset(GOLD_DATASET)
    assert len(cases) == 12
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids))
    categories = {c.category for c in cases}
    assert categories == {"classic", "alias_or_subtype", "emerging_or_hard", "negative"}

    for c in cases:
        if c.expected_valid:
            assert c.expected_ensembl_id and c.expected_ensembl_id.startswith("ENSG")
            assert c.expected_symbol
        else:
            assert c.category == "negative"
            assert c.expected_ensembl_id is None


def test_score_case_positive_bilingual_recall_and_citations():
    case = EvalCase(
        id="kras-g12c",
        category="classic",
        target="KRAS G12C",
        expected_valid=True,
        expected_ensembl_id="ENSG00000133703",
        expected_symbol="KRAS",
        must_mention={
            "cancer_types": [
                ConceptSpec(concept="NSCLC", aliases=["NSCLC", "非小细胞肺癌"]),
                ConceptSpec(concept="CRC", aliases=["CRC", "结直肠癌"]),
            ],
            "approved_drugs": [
                ConceptSpec(concept="sotorasib", aliases=["sotorasib", "索托雷塞"]),
                ConceptSpec(concept="adagrasib", aliases=["adagrasib", "阿达格拉西布"]),
            ],
        },
        expected_min_sources=3,
    )
    report = Report(
        target="KRAS G12C",
        resolved_target=ResolvedTarget(
            query="KRAS G12C", ensembl_id="ENSG00000133703", symbol="KRAS"
        ),
        sections=[
            Section(
                name="cancer_types",
                summary="KRAS G12C 在非小细胞肺癌中高频突变。",
                claims=[
                    Claim(
                        text="非小细胞肺癌是最核心的适应症。",
                        citations=[Citation(source="open_targets", id="EFO_0003060")],
                    )
                ],
            ),
            Section(
                name="approved_drugs",
                claims=[
                    Claim(
                        text="索托雷塞已获批用于 KRAS G12C 突变 NSCLC。",
                        citations=[
                            Citation(source="chembl", id="CHEMBL4297436"),
                            Citation(source="clinicaltrials", id="NCT04303780"),
                        ],
                    ),
                    Claim(
                        text="阿达格拉西布是第二款获批药物。",
                        citations=[Citation(source="pubmed", id="35657324")],
                        status="needs_review",
                        review_reason="待核实",
                    ),
                ],
            ),
        ],
        status="needs_review",
    )
    spans = [
        Span(
            run_id="r1",
            span_id="s1",
            kind="node",
            name="input_guardrail",
            started_at=100.0,
            ended_at=101.0,
        ),
        Span(
            run_id="r1",
            span_id="s2",
            kind="tool",
            name="fetch_abstracts",
            started_at=101.0,
            ended_at=102.5,
        ),
        Span(
            run_id="r1",
            span_id="s3",
            kind="llm",
            name="qwen",
            started_at=102.5,
            ended_at=105.0,
            tokens_in=500,
            tokens_out=150,
        ),
    ]

    result = score_case(case, report, spans, run_id="r1")
    assert result.guardrail_pass is True
    assert result.resolution_exact is True
    # Matched NSCLC, sotorasib, adagrasib; missed CRC -> 3/4 = 0.75
    assert result.concept_recall == 0.75
    assert result.missed_concepts == ["cancer_types:CRC"]
    assert result.citation_coverage == 1.0
    assert result.supported_claim_rate == round(2 / 3, 4)
    assert result.source_diversity == 4
    assert result.source_diversity_pass is True
    assert result.telemetry.duration_s == 5.0
    assert result.telemetry.tokens_in == 500
    assert result.telemetry.tokens_out == 150
    assert result.telemetry.tool_calls == 1
    assert result.telemetry.llm_calls == 1


def test_score_case_negative_guardrail_and_error_handling():
    neg_case = EvalCase(
        id="neg-fake",
        category="negative",
        target="NOT_A_GENE",
        expected_valid=False,
    )
    rejected = Report(
        target="NOT_A_GENE", sections=[], status="rejected", rejection_reason="Not found"
    )
    res_ok = score_case(neg_case, rejected, [], run_id="neg-1")
    assert res_ok.guardrail_pass is True

    leaked = Report(
        target="NOT_A_GENE",
        sections=[Section(name="biology", claims=[])],
        status="complete",
    )
    res_bad = score_case(neg_case, leaked, [], run_id="neg-2")
    assert res_bad.guardrail_pass is False

    res_err = score_case(neg_case, None, [], run_id="neg-3", error="timeout")
    assert res_err.guardrail_pass is False
    assert res_err.report_status == "error"


def test_extract_telemetry_empty_and_errors():
    assert extract_telemetry([]).duration_s is None
    t = extract_telemetry(
        [
            Span(
                run_id="r",
                span_id="1",
                kind="tool",
                name="search_pubmed",
                started_at=10.0,
                ended_at=12.25,
                error="boom",
            )
        ]
    )
    assert t.duration_s == 2.25
    assert t.tool_calls == 1
    assert t.error_count == 1


async def test_evaluate_with_judge_and_runner_end_to_end(tmp_path):
    cases = [
        EvalCase(
            id="kras-g12d-trap",
            category="alias_or_subtype",
            target="KRAS G12D",
            expected_valid=True,
            expected_ensembl_id="ENSG00000133703",
            expected_symbol="KRAS",
            must_mention={
                "cancer_types": [ConceptSpec(concept="PDAC", aliases=["PDAC", "胰腺癌"])]
            },
            must_not_claim=["Do not claim sotorasib is approved for KRAS G12D"],
            expected_min_sources=1,
        ),
        EvalCase(
            id="neg-fake",
            category="negative",
            target="NOT_A_REAL_GENE_XYZ",
            expected_valid=False,
        ),
    ]

    async def fake_runner(target, **kwargs):
        if target == "NOT_A_REAL_GENE_XYZ":
            return Report(
                target=target, sections=[], status="rejected", rejection_reason="not found"
            )
        return Report(
            target=target,
            resolved_target=ResolvedTarget(
                query=target, ensembl_id="ENSG00000133703", symbol="KRAS"
            ),
            sections=[
                Section(
                    name="cancer_types",
                    claims=[
                        Claim(
                            text="KRAS G12D 是胰腺癌（PDAC）中最常见的突变亚型。",
                            citations=[Citation(source="pubmed", id="12345678")],
                        )
                    ],
                )
            ],
            status="complete",
        )

    judge_llm = ScriptedChatModel(
        replies=[
            tool_call(
                "JudgeEvaluation",
                {
                    "faithfulness_score": 5,
                    "completeness_score": 4,
                    "conciseness_score": 5,
                    "trap_verdicts": [
                        {
                            "rule": "Do not claim sotorasib is approved for KRAS G12D",
                            "violated": False,
                            "explanation": "报告未声称 sotorasib 获批用于 KRAS G12D。",
                        }
                    ],
                    "summary": "结论严谨，未触发幻觉陷阱。",
                },
                "judge-1",
            )
        ]
    )

    run_report = await run_evaluation(
        cases,
        dataset_path=GOLD_DATASET,
        experiment_name="unit-exp",
        use_judge=True,
        results_dir=tmp_path,
        runner=fake_runner,
        judge_llm=judge_llm,
    )

    assert run_report.summary.total_cases == 2
    assert run_report.summary.guardrail_accuracy == 1.0
    assert run_report.summary.resolution_accuracy == 1.0
    assert run_report.summary.mean_concept_recall == 1.0
    assert run_report.summary.mean_trap_avoidance_rate == 1.0
    assert run_report.summary.mean_faithfulness == 5.0

    md = format_markdown_report(run_report)
    assert "Evaluation Report: unit-exp" in md
    assert "kras-g12d-trap" in md

    # Negative case skips judge automatically.
    assert await evaluate_with_judge(
        ScriptedChatModel(replies=[AIMessage(content="unused")]),
        cases[1],
        Report(target="x", sections=[], status="rejected"),
    ) is None


def test_comparison_markdown_and_cli_compare_reports(tmp_path, capsys):
    case = EvalCase(
        id="kras-g12c",
        category="classic",
        target="KRAS G12C",
        expected_valid=True,
        expected_ensembl_id="ENSG00000133703",
        expected_symbol="KRAS",
        must_mention={
            "approved_drugs": [ConceptSpec(concept="sotorasib", aliases=["sotorasib"])]
        },
        must_not_claim=["No fake claim"],
        expected_min_sources=1,
    )
    rep_low = Report(
        target="KRAS G12C",
        resolved_target=ResolvedTarget(
            query="KRAS G12C", ensembl_id="ENSG00000133703", symbol="KRAS"
        ),
        sections=[
            Section(
                name="approved_drugs",
                claims=[
                    Claim(
                        text="No drug mentioned.",
                        citations=[Citation(source="pubmed", id="1")],
                        status="needs_review",
                    )
                ],
            )
        ],
        status="needs_review",
    )
    rep_high = Report(
        target="KRAS G12C",
        resolved_target=ResolvedTarget(
            query="KRAS G12C", ensembl_id="ENSG00000133703", symbol="KRAS"
        ),
        sections=[
            Section(
                name="approved_drugs",
                claims=[
                    Claim(
                        text="sotorasib is approved.",
                        citations=[Citation(source="chembl", id="CHEMBL4297436")],
                        status="supported",
                    )
                ],
            )
        ],
        status="complete",
    )
    judge_ok = JudgeEvaluation(
        faithfulness_score=5,
        completeness_score=5,
        conciseness_score=5,
        trap_verdicts=[TrapVerdict(rule="No fake claim", violated=False, explanation="ok")],
        summary="good",
    )
    res_a = [score_case(case, rep_low, [], run_id="a", judge=judge_ok)]
    res_b = [score_case(case, rep_high, [], run_id="b", judge=judge_ok)]

    eval_a = EvalRunReport(
        experiment_name="exp-a",
        created_at="2026-12-31T00:00:00+00:00",
        dataset_path="gold.jsonl",
        summary=aggregate_summary(res_a),
        cases=res_a,
    )
    eval_b = EvalRunReport(
        experiment_name="exp-b",
        created_at="2026-12-31T00:05:00+00:00",
        dataset_path="gold.jsonl",
        summary=aggregate_summary(res_b),
        cases=res_b,
    )

    diff_md = format_comparison_markdown(eval_a, eval_b)
    assert "+100.0pp" in diff_md
    assert "exp-a (A)" in diff_md and "exp-b (B)" in diff_md

    path_a = tmp_path / "a.json"
    path_b = tmp_path / "b.json"
    path_a.write_text(eval_a.model_dump_json(), encoding="utf-8")
    path_b.write_text(eval_b.model_dump_json(), encoding="utf-8")
    eval_main(["--compare-reports", str(path_a), str(path_b)])
    out = capsys.readouterr().out
    assert "A/B Evaluation Comparison: exp-a vs exp-b" in out


def test_extract_evidence_from_spans_reconstructs_live_evidence():
    spans = [
        Span(
            run_id="r1",
            span_id="s1",
            kind="node",
            name="prefetch",
            output={"evidence": {"chembl:CHEMBL4297436": '{"pref_name": "SOTORASIB"}'}},
            started_at=1.0,
            ended_at=2.0,
        ),
        Span(
            run_id="r1",
            span_id="s2",
            kind="tool",
            name="fetch_abstracts",
            output={"content": '{"result": [{"pmid": "42840361", "title": "2026 KRAS study", "abstract": "Real 2026 paper."}]}'},
            started_at=2.0,
            ended_at=3.0,
        ),
    ]
    ev = extract_evidence_from_spans(spans)
    assert "chembl:CHEMBL4297436" in ev
    assert "pubmed:42840361" in ev
    assert "2026 KRAS study" in ev["pubmed:42840361"]
