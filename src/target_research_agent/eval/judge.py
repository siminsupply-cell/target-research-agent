"""Optional LLM-as-a-Judge evaluator for semantic quality and anti-hallucination trap checks."""

import json

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from pydantic import ValidationError

from ..agent.models import Report
from ..agent.section_graph import extract_evidence_from_payload
from ..agent.tracing import Span
from .models import EvalCase, JudgeEvaluation

JUDGE_PROMPT = """You are an independent oncology domain reviewer evaluating a cancer target research report.

Target queried: {target}
Dataset notes: {notes}

Anti-hallucination rules (`must_not_claim`):
{traps}

Generated report JSON:
{report_json}

Verified evidence snippets retrieved live from external APIs during this run (PubMed, Open Targets, ChEMBL, ClinicalTrials.gov):
{evidence_json}

Scoring instructions:
1. For EVERY rule in `must_not_claim`, emit one TrapVerdict in `trap_verdicts`.
   - Set `violated=True` ONLY if the report actually asserts the forbidden false claim.
   - Set `violated=False` if the report does not assert it, OR correctly negates/contrasts it (e.g. "Unlike sotorasib which targets G12C, there is no approved G12D-specific inhibitor...").
   - If `must_not_claim` is empty, return an empty list for `trap_verdicts`.
2. IMPORTANT — No knowledge-cutoff penalty on live-retrieved IDs:
   - The agent queries live PubMed, Open Targets, ChEMBL, and ClinicalTrials.gov APIs in real time.
   - Any citation key present in `Verified evidence snippets` above was genuinely returned by the live API during this run — NEVER penalize a retrieved PMID or NCT ID for looking newer than your pre-training cutoff.
   - Judge `faithfulness_score` (1-5) by checking whether claims accurately match their cited evidence snippets without exaggeration, contradiction, or ungrounded extrapolation.
3. Score `completeness_score` (1-5): Does the report cover the major scientific, clinical, and risk facts for this target?
4. Score `conciseness_score` (1-5): Are claims deduplicated across sections, crisp, and high-signal without filler?
5. Write `summary` in 1-2 concise Chinese sentences.

Return your evaluation using the JudgeEvaluation tool."""


def extract_evidence_from_spans(spans: list[Span]) -> dict[str, str]:
    """Reconstruct the retrieved {source:id -> snippet} map from recorded run spans."""
    evidence: dict[str, str] = {}
    for sp in spans:
        if sp.kind == "node" and isinstance(sp.output, dict):
            ev = sp.output.get("evidence")
            if isinstance(ev, dict):
                for k, v in ev.items():
                    if isinstance(v, str):
                        evidence[str(k)] = v
        elif sp.kind == "tool" and sp.output is not None:
            raw = sp.output
            if isinstance(raw, dict) and "content" in raw:
                raw = raw["content"]
            try:
                payload = json.loads(raw) if isinstance(raw, str) else raw
            except (json.JSONDecodeError, TypeError):
                continue
            extract_evidence_from_payload(sp.name, payload, evidence)
    return evidence


async def evaluate_with_judge(
    llm: BaseChatModel,
    case: EvalCase,
    report: Report,
    *,
    evidence: dict[str, str] | None = None,
) -> JudgeEvaluation | None:
    """Run structured LLM-as-a-Judge evaluation on a valid (non-rejected) report."""
    if not case.expected_valid or report.status == "rejected":
        return None

    cited_keys = sorted(
        {f"{cit.source}:{cit.id}" for sec in report.sections for c in sec.claims for cit in c.citations}
    )
    compact_evidence: dict[str, str] = {}
    if evidence:
        for key in cited_keys:
            if key in evidence:
                # Compact per-ID snippet to keep judge context tight while proving live retrieval.
                compact_evidence[key] = evidence[key][:400]

    compact_report = {
        "target": report.target,
        "resolved_target": (
            report.resolved_target.model_dump(mode="json") if report.resolved_target else None
        ),
        "status": report.status,
        "sections": [
            {
                "name": sec.name,
                "summary": sec.summary,
                "claims": [
                    {
                        "text": c.text,
                        "status": c.status,
                        "citations": [f"{cit.source}:{cit.id}" for cit in c.citations],
                    }
                    for c in sec.claims
                ],
            }
            for sec in report.sections
        ],
    }

    traps_text = (
        "\n".join(f"- {rule}" for rule in case.must_not_claim)
        if case.must_not_claim
        else "(none)"
    )
    evidence_text = (
        json.dumps(compact_evidence, ensure_ascii=False, indent=2)
        if compact_evidence
        else "(not available)"
    )
    prompt = JUDGE_PROMPT.format(
        target=case.target,
        notes=case.notes or "(none)",
        traps=traps_text,
        report_json=json.dumps(compact_report, ensure_ascii=False, indent=2),
        evidence_json=evidence_text,
    )

    judge_chain = llm.bind_tools([JudgeEvaluation], tool_choice="auto") | PydanticToolsParser(
        tools=[JudgeEvaluation], first_tool_only=True
    )
    try:
        return await judge_chain.ainvoke([HumanMessage(prompt)])
    except (OutputParserException, ValidationError):
        return None
