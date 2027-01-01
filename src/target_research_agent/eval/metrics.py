"""Deterministic evaluation metrics, aggregation, and Markdown report formatters."""

import json
from pathlib import Path
from typing import Any

from ..agent.models import Report
from ..agent.tracing import Span
from .models import (
    CaseResult,
    EvalCase,
    EvalRunReport,
    EvalSummary,
    JudgeEvaluation,
    TelemetryMetrics,
)


def load_dataset(path: str | Path) -> list[EvalCase]:
    """Load and validate an evaluation JSONL dataset."""
    file_path = Path(path)
    cases: list[EvalCase] = []
    for line_no, raw in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {file_path}: {exc}") from exc
        cases.append(EvalCase.model_validate(obj))
    return cases


def extract_telemetry(spans: list[Span]) -> TelemetryMetrics:
    """Compute latency, token usage, and tool/LLM call counts from recorded spans."""
    if not spans:
        return TelemetryMetrics()
    started = min(s.started_at for s in spans)
    ended_vals = [s.ended_at for s in spans if s.ended_at is not None]
    duration = round(max(0.0, max(ended_vals) - started), 2) if ended_vals else None
    return TelemetryMetrics(
        duration_s=duration,
        tokens_in=sum(s.tokens_in or 0 for s in spans),
        tokens_out=sum(s.tokens_out or 0 for s in spans),
        tool_calls=sum(1 for s in spans if s.kind == "tool"),
        llm_calls=sum(1 for s in spans if s.kind == "llm"),
        error_count=sum(1 for s in spans if s.error is not None),
    )


def _section_text(report: Report, section_name: str) -> str:
    for sec in report.sections:
        if sec.name == section_name:
            parts = [sec.summary or "", *(c.text for c in sec.claims)]
            return "\n".join(parts).lower()
    return ""


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def score_case(
    case: EvalCase,
    report: Report | None,
    spans: list[Span],
    *,
    run_id: str,
    judge: JudgeEvaluation | None = None,
    error: str | None = None,
) -> CaseResult:
    """Compute deterministic metrics (and attach optional judge metrics) for one EvalCase."""
    telemetry = extract_telemetry(spans)

    if report is None:
        return CaseResult(
            case_id=case.id,
            category=case.category,
            target=case.target,
            run_id=run_id,
            report_status="error",
            guardrail_pass=False,
            telemetry=telemetry,
            judge=judge,
            error=error or "No report returned",
        )

    is_rejected = report.status == "rejected"
    if not case.expected_valid:
        guardrail_pass = is_rejected and len(report.sections) == 0
        return CaseResult(
            case_id=case.id,
            category=case.category,
            target=case.target,
            run_id=run_id,
            report_status=report.status,
            guardrail_pass=guardrail_pass,
            telemetry=telemetry,
            judge=judge,
            error=error,
        )

    guardrail_pass = not is_rejected
    resolution_exact: bool | None = None
    if case.expected_ensembl_id or case.expected_symbol:
        rt = report.resolved_target
        if rt is None:
            resolution_exact = False
        else:
            id_ok = (
                case.expected_ensembl_id is None
                or rt.ensembl_id.upper() == case.expected_ensembl_id.upper()
            )
            sym_ok = (
                case.expected_symbol is None
                or rt.symbol.upper() == case.expected_symbol.upper()
            )
            resolution_exact = id_ok and sym_ok

    # Concept recall: only evaluate sections that were actually requested/present in the report,
    # unless the report was wrongly rejected (in which case recall is 0.0).
    present_sections = {sec.name for sec in report.sections}
    matched: list[str] = []
    missed: list[str] = []
    for sec_name, specs in case.must_mention.items():
        if not is_rejected and present_sections and sec_name not in present_sections:
            continue
        haystack = _section_text(report, sec_name)
        for spec in specs:
            label = f"{sec_name}:{spec.concept}"
            if any(alias.lower() in haystack for alias in spec.aliases):
                matched.append(label)
            else:
                missed.append(label)
    total_concepts = len(matched) + len(missed)
    concept_recall = round(len(matched) / total_concepts, 4) if total_concepts > 0 else None

    all_claims = [c for sec in report.sections for c in sec.claims]
    total_claims = len(all_claims)
    cited_claims = sum(1 for c in all_claims if len(c.citations) > 0)
    supported_claims = sum(1 for c in all_claims if c.status == "supported")
    needs_review_claims = sum(1 for c in all_claims if c.status == "needs_review")

    citation_coverage = round(cited_claims / total_claims, 4) if total_claims > 0 else 0.0
    supported_claim_rate = (
        round(supported_claims / total_claims, 4) if total_claims > 0 else 0.0
    )

    sources_used = sorted({cit.source for c in all_claims for cit in c.citations})
    source_diversity = len(sources_used)
    source_diversity_pass = (
        source_diversity >= case.expected_min_sources if case.expected_min_sources > 0 else None
    )

    trap_avoidance_rate: float | None = None
    if case.must_not_claim and judge is not None and judge.trap_verdicts:
        avoided = sum(1 for v in judge.trap_verdicts if not v.violated)
        trap_avoidance_rate = round(avoided / len(judge.trap_verdicts), 4)

    return CaseResult(
        case_id=case.id,
        category=case.category,
        target=case.target,
        run_id=run_id,
        report_status=report.status,
        guardrail_pass=guardrail_pass,
        resolution_exact=resolution_exact,
        concept_recall=concept_recall,
        matched_concepts=matched,
        missed_concepts=missed,
        citation_coverage=citation_coverage,
        supported_claim_rate=supported_claim_rate,
        source_diversity=source_diversity,
        sources_used=sources_used,
        source_diversity_pass=source_diversity_pass,
        total_claims=total_claims,
        supported_claims=supported_claims,
        needs_review_claims=needs_review_claims,
        telemetry=telemetry,
        judge=judge,
        trap_avoidance_rate=trap_avoidance_rate,
        error=error,
    )


def aggregate_summary(results: list[CaseResult]) -> EvalSummary:
    """Aggregate per-case metrics into a run-level summary with category breakdowns."""
    total = len(results)
    valid = [r for r in results if r.category != "negative"]
    negative = [r for r in results if r.category == "negative"]
    runtime_errors = sum(1 for r in results if r.error is not None)

    guardrail_acc = round(sum(1 for r in results if r.guardrail_pass) / total, 4) if total else 0.0
    res_vals = [1.0 if r.resolution_exact else 0.0 for r in valid if r.resolution_exact is not None]
    recall_vals = [r.concept_recall for r in valid if r.concept_recall is not None]
    cite_vals = [r.citation_coverage for r in valid if r.citation_coverage is not None]
    supp_vals = [r.supported_claim_rate for r in valid if r.supported_claim_rate is not None]
    div_vals = [
        1.0 if r.source_diversity_pass else 0.0
        for r in valid
        if r.source_diversity_pass is not None
    ]
    trap_vals = [r.trap_avoidance_rate for r in valid if r.trap_avoidance_rate is not None]

    faith_vals = [float(r.judge.faithfulness_score) for r in valid if r.judge is not None]
    comp_vals = [float(r.judge.completeness_score) for r in valid if r.judge is not None]
    conc_vals = [float(r.judge.conciseness_score) for r in valid if r.judge is not None]

    dur_vals = [r.telemetry.duration_s for r in results if r.telemetry.duration_s is not None]
    tool_vals = [float(r.telemetry.tool_calls) for r in valid]

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r.category for r in results}):
        subset = [r for r in results if r.category == cat]
        by_category[cat] = {
            "count": len(subset),
            "guardrail_accuracy": round(
                sum(1 for r in subset if r.guardrail_pass) / len(subset), 4
            ),
            "mean_concept_recall": _mean(
                [r.concept_recall for r in subset if r.concept_recall is not None]
            ),
            "mean_supported_claim_rate": _mean(
                [r.supported_claim_rate for r in subset if r.supported_claim_rate is not None]
            ),
        }

    return EvalSummary(
        total_cases=total,
        valid_cases=len(valid),
        negative_cases=len(negative),
        runtime_errors=runtime_errors,
        guardrail_accuracy=guardrail_acc,
        resolution_accuracy=_mean(res_vals),
        mean_concept_recall=_mean(recall_vals),
        mean_citation_coverage=_mean(cite_vals),
        mean_supported_claim_rate=_mean(supp_vals),
        source_diversity_pass_rate=_mean(div_vals),
        mean_trap_avoidance_rate=_mean(trap_vals),
        mean_faithfulness=_mean(faith_vals),
        mean_completeness=_mean(comp_vals),
        mean_conciseness=_mean(conc_vals),
        mean_duration_s=_mean(dur_vals),
        total_tokens_in=sum(r.telemetry.tokens_in for r in results),
        total_tokens_out=sum(r.telemetry.tokens_out for r in results),
        mean_tool_calls=_mean(tool_vals),
        by_category=by_category,
    )


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def _fmt_num(val: float | None, suffix: str = "") -> str:
    return f"{val:.2f}{suffix}" if val is not None else "—"


def format_markdown_report(run_report: EvalRunReport) -> str:
    """Render an EvalRunReport as a readable Markdown summary table."""
    s = run_report.summary
    lines = [
        f"# Evaluation Report: {run_report.experiment_name}",
        "",
        f"- **Created**: {run_report.created_at}",
        f"- **Dataset**: `{run_report.dataset_path}` ({s.total_cases} cases: {s.valid_cases} valid, {s.negative_cases} negative)",
        f"- **Config**: `{json.dumps(run_report.config, ensure_ascii=False)}`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Input Guardrail Accuracy | {_fmt_pct(s.guardrail_accuracy)} |",
        f"| Target Resolution Accuracy | {_fmt_pct(s.resolution_accuracy)} |",
        f"| Mean Concept Recall | {_fmt_pct(s.mean_concept_recall)} |",
        f"| Mean Citation Coverage | {_fmt_pct(s.mean_citation_coverage)} |",
        f"| Mean Supported Claim Rate | {_fmt_pct(s.mean_supported_claim_rate)} |",
        f"| Source Diversity Pass Rate | {_fmt_pct(s.source_diversity_pass_rate)} |",
        f"| Mean Trap Avoidance Rate (Judge) | {_fmt_pct(s.mean_trap_avoidance_rate)} |",
        f"| Judge Scores (Faith / Comp / Conc) | {_fmt_num(s.mean_faithfulness)} / {_fmt_num(s.mean_completeness)} / {_fmt_num(s.mean_conciseness)} |",
        f"| Mean Duration | {_fmt_num(s.mean_duration_s, 's')} |",
        f"| Mean Tool Calls (Valid) | {_fmt_num(s.mean_tool_calls)} |",
        f"| Total Tokens (in / out) | {s.total_tokens_in:,} / {s.total_tokens_out:,} |",
        f"| Runtime Errors | {s.runtime_errors} |",
        "",
        "## Per-Case Results",
        "",
        "| Case | Category | Status | Guardrail | Resolve | Recall | Supported | Sources | Duration |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in run_report.cases:
        res_str = "—" if r.resolution_exact is None else ("PASS" if r.resolution_exact else "FAIL")
        guard_str = "PASS" if r.guardrail_pass else "FAIL"
        dur_str = _fmt_num(r.telemetry.duration_s, "s")
        lines.append(
            f"| `{r.case_id}` | {r.category} | {r.report_status} | {guard_str} | {res_str} | "
            f"{_fmt_pct(r.concept_recall)} | {_fmt_pct(r.supported_claim_rate)} | "
            f"{r.source_diversity} ({','.join(r.sources_used) or '—'}) | {dur_str} |"
        )
        if r.missed_concepts:
            lines.append(f"  - Missed concepts for `{r.case_id}`: {', '.join(r.missed_concepts)}")
        if r.judge and any(v.violated for v in r.judge.trap_verdicts):
            violated = [v.rule for v in r.judge.trap_verdicts if v.violated]
            lines.append(f"  - Trap violations for `{r.case_id}`: {'; '.join(violated)}")
    return "\n".join(lines) + "\n"


def format_comparison_markdown(report_a: EvalRunReport, report_b: EvalRunReport) -> str:
    """Render a side-by-side A/B Markdown diff table for two saved evaluation runs."""
    sa, sb = report_a.summary, report_b.summary

    def _delta_pct(a: float | None, b: float | None) -> str:
        if a is None or b is None:
            return "—"
        diff = (b - a) * 100
        return f"{diff:+.1f}pp"

    def _delta_num(a: float | None, b: float | None, suffix: str = "") -> str:
        if a is None or b is None:
            return "—"
        return f"{b - a:+.2f}{suffix}"

    rows = [
        (
            "Input Guardrail Accuracy",
            _fmt_pct(sa.guardrail_accuracy),
            _fmt_pct(sb.guardrail_accuracy),
            _delta_pct(sa.guardrail_accuracy, sb.guardrail_accuracy),
        ),
        (
            "Target Resolution Accuracy",
            _fmt_pct(sa.resolution_accuracy),
            _fmt_pct(sb.resolution_accuracy),
            _delta_pct(sa.resolution_accuracy, sb.resolution_accuracy),
        ),
        (
            "Mean Concept Recall",
            _fmt_pct(sa.mean_concept_recall),
            _fmt_pct(sb.mean_concept_recall),
            _delta_pct(sa.mean_concept_recall, sb.mean_concept_recall),
        ),
        (
            "Mean Supported Claim Rate",
            _fmt_pct(sa.mean_supported_claim_rate),
            _fmt_pct(sb.mean_supported_claim_rate),
            _delta_pct(sa.mean_supported_claim_rate, sb.mean_supported_claim_rate),
        ),
        (
            "Source Diversity Pass Rate",
            _fmt_pct(sa.source_diversity_pass_rate),
            _fmt_pct(sb.source_diversity_pass_rate),
            _delta_pct(sa.source_diversity_pass_rate, sb.source_diversity_pass_rate),
        ),
        (
            "Mean Trap Avoidance (Judge)",
            _fmt_pct(sa.mean_trap_avoidance_rate),
            _fmt_pct(sb.mean_trap_avoidance_rate),
            _delta_pct(sa.mean_trap_avoidance_rate, sb.mean_trap_avoidance_rate),
        ),
        (
            "Mean Duration",
            _fmt_num(sa.mean_duration_s, "s"),
            _fmt_num(sb.mean_duration_s, "s"),
            _delta_num(sa.mean_duration_s, sb.mean_duration_s, "s"),
        ),
        (
            "Mean Tool Calls",
            _fmt_num(sa.mean_tool_calls),
            _fmt_num(sb.mean_tool_calls),
            _delta_num(sa.mean_tool_calls, sb.mean_tool_calls),
        ),
        (
            "Total Tokens (in + out)",
            f"{sa.total_tokens_in + sa.total_tokens_out:,}",
            f"{sb.total_tokens_in + sb.total_tokens_out:,}",
            f"{(sb.total_tokens_in + sb.total_tokens_out) - (sa.total_tokens_in + sa.total_tokens_out):+,}",
        ),
    ]

    lines = [
        f"# A/B Evaluation Comparison: {report_a.experiment_name} vs {report_b.experiment_name}",
        "",
        f"| Metric | {report_a.experiment_name} (A) | {report_b.experiment_name} (B) | Delta (B - A) |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for name, va, vb, delta in rows:
        lines.append(f"| {name} | {va} | {vb} | {delta} |")
    return "\n".join(lines) + "\n"
