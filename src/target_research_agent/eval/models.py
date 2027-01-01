"""Pydantic schemas for evaluation cases, deterministic metrics, LLM judge verdicts, and reports."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from ..agent.models import SectionName

EvalCategory = Literal["classic", "alias_or_subtype", "emerging_or_hard", "negative"]


class ConceptSpec(BaseModel):
    """A required domain concept with bilingual aliases for deterministic recall matching."""

    concept: str
    aliases: list[str] = Field(min_length=1)


class EvalCase(BaseModel):
    """One test case in the gold evaluation dataset."""

    id: str
    category: EvalCategory
    target: str
    expected_valid: bool = True
    expected_ensembl_id: str | None = None
    expected_symbol: str | None = None
    must_mention: dict[SectionName, list[ConceptSpec]] = Field(default_factory=dict)
    must_not_claim: list[str] = Field(default_factory=list)
    expected_min_sources: int = 0
    notes: str | None = None


class TelemetryMetrics(BaseModel):
    """Execution cost and latency extracted from TrajectoryStore spans."""

    duration_s: float | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    tool_calls: int = 0
    llm_calls: int = 0
    error_count: int = 0


class TrapVerdict(BaseModel):
    """LLM-as-a-Judge check for one anti-hallucination rule."""

    rule: str = Field(description="The exact must_not_claim rule being checked")
    violated: bool = Field(
        description="True ONLY if the report actually asserts the forbidden claim (not when it correctly contrasts or negates it)"
    )
    explanation: str = Field(description="One-sentence explanation in concise Chinese")


class JudgeEvaluation(BaseModel):
    """Structured LLM-as-a-Judge assessment for one target research report."""

    faithfulness_score: int = Field(
        ge=1, le=5, description="1-5 score for factual grounding and citation discipline"
    )
    completeness_score: int = Field(
        ge=1, le=5, description="1-5 score for covering key biology, therapy, and risk aspects"
    )
    conciseness_score: int = Field(
        ge=1, le=5, description="1-5 score for deduplication and high signal-to-noise ratio"
    )
    trap_verdicts: list[TrapVerdict] = Field(default_factory=list)
    summary: str = Field(description="1-2 sentence overall evaluation in concise Chinese")


class CaseResult(BaseModel):
    """Full evaluation result for one EvalCase."""

    case_id: str
    category: EvalCategory
    target: str
    run_id: str
    report_status: str
    guardrail_pass: bool
    resolution_exact: bool | None = None
    concept_recall: float | None = None
    matched_concepts: list[str] = Field(default_factory=list)
    missed_concepts: list[str] = Field(default_factory=list)
    citation_coverage: float | None = None
    supported_claim_rate: float | None = None
    source_diversity: int = 0
    sources_used: list[str] = Field(default_factory=list)
    source_diversity_pass: bool | None = None
    total_claims: int = 0
    supported_claims: int = 0
    needs_review_claims: int = 0
    telemetry: TelemetryMetrics = Field(default_factory=TelemetryMetrics)
    judge: JudgeEvaluation | None = None
    trap_avoidance_rate: float | None = None
    error: str | None = None


class EvalSummary(BaseModel):
    """Aggregated scores across all evaluated cases."""

    total_cases: int
    valid_cases: int
    negative_cases: int
    runtime_errors: int
    guardrail_accuracy: float
    resolution_accuracy: float | None = None
    mean_concept_recall: float | None = None
    mean_citation_coverage: float | None = None
    mean_supported_claim_rate: float | None = None
    source_diversity_pass_rate: float | None = None
    mean_trap_avoidance_rate: float | None = None
    mean_faithfulness: float | None = None
    mean_completeness: float | None = None
    mean_conciseness: float | None = None
    mean_duration_s: float | None = None
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    mean_tool_calls: float | None = None
    by_category: dict[str, dict[str, Any]] = Field(default_factory=dict)


class EvalRunReport(BaseModel):
    """Serializable artifact for one complete evaluation run."""

    experiment_name: str
    created_at: str
    dataset_path: str
    config: dict[str, Any] = Field(default_factory=dict)
    summary: EvalSummary
    cases: list[CaseResult]
