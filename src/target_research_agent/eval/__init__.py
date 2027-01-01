"""Evaluation suite for Target Research Agent."""

from .metrics import (
    aggregate_summary,
    extract_telemetry,
    format_comparison_markdown,
    format_markdown_report,
    load_dataset,
    score_case,
)
from .models import (
    CaseResult,
    ConceptSpec,
    EvalCase,
    EvalRunReport,
    EvalSummary,
    JudgeEvaluation,
    TelemetryMetrics,
    TrapVerdict,
)

__all__ = [
    "CaseResult",
    "ConceptSpec",
    "EvalCase",
    "EvalRunReport",
    "EvalSummary",
    "JudgeEvaluation",
    "TelemetryMetrics",
    "TrapVerdict",
    "aggregate_summary",
    "extract_telemetry",
    "format_comparison_markdown",
    "format_markdown_report",
    "load_dataset",
    "score_case",
]
