"""Optional LLM-as-a-Judge evaluator for semantic quality and anti-hallucination trap checks."""

import json

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from pydantic import ValidationError

from ..agent.models import Report
from .models import EvalCase, JudgeEvaluation

JUDGE_PROMPT = """You are an independent oncology domain reviewer evaluating a cancer target research report.

Target queried: {target}
Dataset notes: {notes}

Anti-hallucination rules (`must_not_claim`):
{traps}

Generated report JSON:
{report_json}

Scoring instructions:
1. For EVERY rule in `must_not_claim`, emit one TrapVerdict in `trap_verdicts`.
   - Set `violated=True` ONLY if the report actually asserts the forbidden false claim.
   - Set `violated=False` if the report does not assert it, OR correctly negates/contrasts it (e.g. "Unlike sotorasib which targets G12C, there is no approved G12D-specific inhibitor...").
   - If `must_not_claim` is empty, return an empty list for `trap_verdicts`.
2. Score `faithfulness_score` (1-5): Are claims well-cited, conservative, and free of unsupported overclaiming?
3. Score `completeness_score` (1-5): Does the report cover the major scientific, clinical, and risk facts for this target?
4. Score `conciseness_score` (1-5): Are claims deduplicated, crisp, and high-signal without filler?
5. Write `summary` in 1-2 concise Chinese sentences.

Return your evaluation using the JudgeEvaluation tool."""


async def evaluate_with_judge(
    llm: BaseChatModel,
    case: EvalCase,
    report: Report,
) -> JudgeEvaluation | None:
    """Run structured LLM-as-a-Judge evaluation on a valid (non-rejected) report."""
    if not case.expected_valid or report.status == "rejected":
        return None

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
    prompt = JUDGE_PROMPT.format(
        target=case.target,
        notes=case.notes or "(none)",
        traps=traps_text,
        report_json=json.dumps(compact_report, ensure_ascii=False, indent=2),
    )

    judge_chain = llm.bind_tools([JudgeEvaluation], tool_choice="auto") | PydanticToolsParser(
        tools=[JudgeEvaluation], first_tool_only=True
    )
    try:
        return await judge_chain.ainvoke([HumanMessage(prompt)])
    except (OutputParserException, ValidationError):
        return None
