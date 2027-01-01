"""Pydantic models for report sections, plans, claims, citations, and verification."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

SectionName = Literal[
    "biology", "cancer_types", "approved_drugs", "pipeline", "resistance", "risks"
]

ALL_SECTIONS: tuple[SectionName, ...] = (
    "biology",
    "cancer_types",
    "approved_drugs",
    "pipeline",
    "resistance",
    "risks",
)


class Citation(BaseModel):
    source: Literal["pubmed", "open_targets", "chembl", "clinicaltrials"] = Field(
        description=(
            "Evidence source: pubmed (PMID), open_targets (Ensembl/EFO ID), "
            "chembl (ChEMBL ID), or clinicaltrials (NCT ID)"
        )
    )
    id: str = Field(
        description=(
            "Identifier: PMID for pubmed, Ensembl/disease ID for open_targets, "
            "ChEMBL ID for chembl, NCT ID for clinicaltrials"
        )
    )


class Claim(BaseModel):
    text: str = Field(description="A single factual finding, one sentence")
    citations: list[Citation] = Field(default_factory=list)
    status: Literal["supported", "needs_review"] = "supported"
    review_reason: str | None = None

    @model_validator(mode="after")
    def _flag_uncited(self) -> "Claim":
        if not self.citations:
            self.status = "needs_review"
            if not self.review_reason:
                self.review_reason = "未提供引用来源"
        return self


class SectionDraft(BaseModel):
    """The draft content the model produces for one report section.

    Include a concise 1-2 sentence summary plus 5-8 deduplicated, high-signal
    claims supported by evidence fetched during this session.
    """

    summary: str | None = Field(
        default=None,
        description="1-2 sentence executive summary of this section in concise Chinese",
    )
    claims: list[Claim]


class Section(BaseModel):
    name: SectionName
    summary: str | None = None
    claims: list[Claim]
    status: Literal["complete", "needs_review"] = "complete"
    note: str | None = None


class ResolvedTarget(BaseModel):
    query: str
    ensembl_id: str
    symbol: str
    name: str | None = None
    biotype: str | None = None


class PlanStep(BaseModel):
    section: SectionName
    focus: str = Field(description="Specific research questions to answer for this section")
    status: Literal["pending", "done", "skipped"] = "pending"


class ResearchPlan(BaseModel):
    """Structured research plan covering the requested report sections."""

    steps: list[PlanStep]


class ClaimVerdict(BaseModel):
    claim_key: str = Field(description="Identifier of the claim being checked (e.g. 'biology:0')")
    supported: bool = Field(
        description="True only if the cited evidence directly supports the claim"
    )
    reason: str = Field(description="Brief one-sentence explanation")


class CitationCheckResult(BaseModel):
    """Verification verdicts for claims against their cited evidence."""

    verdicts: list[ClaimVerdict]


class DeduplicationPlan(BaseModel):
    """Cross-section deduplication decision identifying redundant claim keys to drop."""

    drop_keys: list[str] = Field(
        default_factory=list,
        description="List of redundant claim_keys (e.g. 'risks:3') that duplicate another section",
    )
    rationale: str | None = Field(
        default=None, description="Brief one-sentence explanation in Chinese"
    )


class Report(BaseModel):
    target: str
    resolved_target: ResolvedTarget | None = None
    sections: list[Section]
    status: Literal["complete", "needs_review", "rejected"] = "complete"
    rejection_reason: str | None = None
    plan: list[PlanStep] = Field(default_factory=list)
