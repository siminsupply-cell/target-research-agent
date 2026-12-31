"""Parent LangGraph report workflow: guardrails, planner, section subgraphs, human review."""

import json
from typing import Any, TypedDict

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from .models import (
    ALL_SECTIONS,
    CitationCheckResult,
    PlanStep,
    Report,
    ResearchPlan,
    ResolvedTarget,
    Section,
    SectionName,
)
from .prompts import OUTPUT_GUARDRAIL_PROMPT, PLANNER_PROMPT, SECTION_SCOPES
from .section_graph import build_section_graph


class ReportState(TypedDict):
    """JSON-serializable state so any LangGraph checkpointer persists without custom serde."""

    target: str
    sections_to_run: list[SectionName]
    resolved_target: dict[str, Any] | None
    rejection_reason: str | None
    plan: list[dict[str, Any]]
    current_index: int
    sections: list[dict[str, Any]]
    evidence: dict[str, str]
    report: dict[str, Any] | None


def initial_report_state(
    target: str, sections: list[SectionName] | None = None
) -> ReportState:
    return {
        "target": target.strip(),
        "sections_to_run": list(sections) if sections is not None else list(ALL_SECTIONS),
        "resolved_target": None,
        "rejection_reason": None,
        "plan": [],
        "current_index": 0,
        "sections": [],
        "evidence": {},
        "report": None,
    }


def parse_report(state: dict[str, Any]) -> Report:
    """Validate and return the Report model from finished graph state."""
    raw = state.get("report")
    if raw is None:
        raise ValueError("Graph state does not contain a finalized report")
    return Report.model_validate(raw)


def _compute_report_status(sections: list[Section]) -> str:
    for sec in sections:
        if sec.status == "needs_review":
            return "needs_review"
        if any(claim.status == "needs_review" for claim in sec.claims):
            return "needs_review"
    return "complete"


def _pick_hit(query: str, hits: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not hits:
        return None
    q_upper = query.strip().upper()
    base_upper = q_upper.split()[0] if q_upper else ""
    for hit in hits:
        symbol = str(hit.get("symbol") or "").upper()
        if symbol in (q_upper, base_upper):
            return hit
    return hits[0]


async def _call_resolve_tool(tool: BaseTool, query: str) -> tuple[list[dict[str, Any]], str | None]:
    raw = await tool.ainvoke({"query": query, "max_results": 5})
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return [], str(raw)
    if not isinstance(data, dict) or "hits" not in data:
        return [], str(raw)
    return list(data.get("hits") or []), None


def build_report_graph(
    llm: BaseChatModel,
    tools: list[BaseTool],
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    use_planner: bool = True,
    human_in_the_loop: bool = False,
    max_section_turns: int = 6,
    section_graph: Any | None = None,
):
    """Compile the full multi-section report graph."""
    compiled_section = section_graph or build_section_graph(
        llm, tools, max_turns=max_section_turns
    )
    resolve_tool = next((t for t in tools if t.name == "resolve_target"), None)

    planner_llm = llm.bind_tools([ResearchPlan], tool_choice="auto") | PydanticToolsParser(
        tools=[ResearchPlan], first_tool_only=True
    )
    verifier_llm = llm.bind_tools(
        [CitationCheckResult], tool_choice="auto"
    ) | PydanticToolsParser(tools=[CitationCheckResult], first_tool_only=True)

    async def input_guardrail(state: ReportState) -> dict[str, Any]:
        target = state["target"].strip()
        if not target:
            reason = "Target name is empty."
            return {
                "rejection_reason": reason,
                "report": Report(
                    target=target, sections=[], status="rejected", rejection_reason=reason
                ).model_dump(mode="json"),
            }
        if resolve_tool is None:
            reason = "Input guardrail cannot validate target: resolve_target tool is unavailable."
            return {
                "rejection_reason": reason,
                "report": Report(
                    target=target, sections=[], status="rejected", rejection_reason=reason
                ).model_dump(mode="json"),
            }

        hits, err = await _call_resolve_tool(resolve_tool, target)
        # Mutation-qualified targets like "KRAS G12C" may need base-gene lookup ("KRAS").
        if not hits and not err and " " in target:
            base_symbol = target.split()[0]
            hits, err = await _call_resolve_tool(resolve_tool, base_symbol)

        if err:
            reason = f"Could not validate target '{target}': {err}"
            return {
                "rejection_reason": reason,
                "report": Report(
                    target=target, sections=[], status="rejected", rejection_reason=reason
                ).model_dump(mode="json"),
            }

        hit = _pick_hit(target, hits)
        if hit is None or not hit.get("ensembl_id") or not hit.get("symbol"):
            reason = f"Target '{target}' was not found in Open Targets."
            return {
                "rejection_reason": reason,
                "report": Report(
                    target=target, sections=[], status="rejected", rejection_reason=reason
                ).model_dump(mode="json"),
            }

        resolved = ResolvedTarget(
            query=target,
            ensembl_id=str(hit["ensembl_id"]),
            symbol=str(hit["symbol"]),
            name=hit.get("name"),
            biotype=hit.get("biotype"),
        )
        return {"resolved_target": resolved.model_dump(mode="json"), "rejection_reason": None}

    def route_after_input_guardrail(state: ReportState) -> str:
        return "end" if state.get("rejection_reason") else "planner"

    async def planner(state: ReportState) -> dict[str, Any]:
        requested = list(state["sections_to_run"])
        resolved = state["resolved_target"] or {}
        default_steps = {
            sec: PlanStep(section=sec, focus=SECTION_SCOPES.get(sec, "")) for sec in requested
        }

        steps_by_section: dict[SectionName, PlanStep] = {}
        if use_planner and requested:
            prompt = PLANNER_PROMPT.format(
                target=state["target"],
                symbol=resolved.get("symbol", state["target"]),
                ensembl_id=resolved.get("ensembl_id", ""),
                sections=", ".join(requested),
            )
            try:
                plan_obj = await planner_llm.ainvoke([HumanMessage(prompt)])
                if plan_obj is not None:
                    for step in plan_obj.steps:
                        if step.section in default_steps and step.section not in steps_by_section:
                            steps_by_section[step.section] = PlanStep(
                                section=step.section, focus=step.focus, status="pending"
                            )
            except (OutputParserException, ValidationError):
                pass

        ordered = [steps_by_section.get(sec, default_steps[sec]) for sec in requested]
        return {
            "plan": [step.model_dump(mode="json") for step in ordered],
            "current_index": 0,
        }

    def route_after_planner(state: ReportState) -> str:
        return "run_section" if state["plan"] else "assemble_report"

    async def run_section(state: ReportState) -> dict[str, Any]:
        idx = state["current_index"]
        plan = [PlanStep.model_validate(step) for step in state["plan"]]
        step = plan[idx]

        sub_state = await compiled_section.ainvoke(
            {
                "target": state["target"],
                "section": step.section,
                "messages": [],
                "turns": 0,
                "plan_focus": step.focus,
                "resolved_target": state.get("resolved_target"),
            }
        )
        section_obj = sub_state["result"]
        section_dict = (
            section_obj.model_dump(mode="json")
            if isinstance(section_obj, Section)
            else Section.model_validate(section_obj).model_dump(mode="json")
        )

        step.status = "done"
        plan[idx] = step

        merged_evidence = dict(state.get("evidence") or {})
        for k, v in (sub_state.get("evidence") or {}).items():
            if k not in merged_evidence:
                merged_evidence[k] = v
            elif v not in merged_evidence[k]:
                merged_evidence[k] = (merged_evidence[k] + "\n" + v)[:3500]

        return {
            "plan": [p.model_dump(mode="json") for p in plan],
            "sections": [*state.get("sections", []), section_dict],
            "evidence": merged_evidence,
            "current_index": idx + 1,
        }

    def route_after_section(state: ReportState) -> str:
        if state["current_index"] < len(state["plan"]):
            return "run_section"
        return "assemble_report"

    async def assemble_report(state: ReportState) -> dict[str, Any]:
        sections = [Section.model_validate(s) for s in state["sections"]]
        plan = [PlanStep.model_validate(p) for p in state["plan"]]
        resolved = (
            ResolvedTarget.model_validate(state["resolved_target"])
            if state.get("resolved_target")
            else None
        )
        report = Report(
            target=state["target"],
            resolved_target=resolved,
            sections=sections,
            status=_compute_report_status(sections),
            plan=plan,
        )
        return {"report": report.model_dump(mode="json")}

    async def output_guardrail(state: ReportState) -> dict[str, Any]:
        report = Report.model_validate(state["report"])
        evidence = state.get("evidence") or {}

        items_to_verify: list[dict[str, Any]] = []
        claim_index: dict[str, tuple[int, int]] = {}

        for s_idx, sec in enumerate(report.sections):
            for c_idx, claim in enumerate(sec.claims):
                if claim.status != "supported":
                    continue
                snippets = {}
                missing = False
                for cit in claim.citations:
                    key = f"{cit.source}:{cit.id}"
                    if key in evidence:
                        snippets[key] = evidence[key]
                    else:
                        missing = True
                if missing or not snippets:
                    claim.status = "needs_review"
                    claim.review_reason = "缺少对应的引用证据原文"
                    continue
                claim_key = f"{sec.name}:{c_idx}"
                claim_index[claim_key] = (s_idx, c_idx)
                items_to_verify.append(
                    {
                        "claim_key": claim_key,
                        "claim": claim.text,
                        "cited_evidence": snippets,
                    }
                )

        if items_to_verify:
            prompt = OUTPUT_GUARDRAIL_PROMPT.format(
                payload=json.dumps(items_to_verify, ensure_ascii=False, indent=2)
            )
            try:
                check = await verifier_llm.ainvoke([HumanMessage(prompt)])
            except (OutputParserException, ValidationError):
                check = None
            if check is not None:
                for verdict in check.verdicts:
                    loc = claim_index.get(verdict.claim_key)
                    if loc is not None and not verdict.supported:
                        s_idx, c_idx = loc
                        flagged = report.sections[s_idx].claims[c_idx]
                        flagged.status = "needs_review"
                        flagged.review_reason = verdict.reason or "引用证据未直接支持该结论"

        report.status = _compute_report_status(report.sections)
        return {
            "sections": [s.model_dump(mode="json") for s in report.sections],
            "report": report.model_dump(mode="json"),
        }

    def route_after_output_guardrail(state: ReportState) -> str:
        if not human_in_the_loop:
            return "end"
        report = Report.model_validate(state["report"])
        has_review_claims = any(
            claim.status == "needs_review"
            for sec in report.sections
            for claim in sec.claims
        )
        return "human_review" if has_review_claims else "end"

    async def human_review(state: ReportState) -> dict[str, Any]:
        report = Report.model_validate(state["report"])
        pending = [
            {
                "claim_key": f"{sec.name}:{c_idx}",
                "section": sec.name,
                "index": c_idx,
                "text": claim.text,
                "review_reason": claim.review_reason,
                "citations": [c.model_dump(mode="json") for c in claim.citations],
            }
            for sec in report.sections
            for c_idx, claim in enumerate(sec.claims)
            if claim.status == "needs_review"
        ]
        response = interrupt({"target": report.target, "claims_needing_review": pending})
        decisions = {
            item["claim_key"]: item["action"]
            for item in (response.get("decisions") or [])
            if isinstance(item, dict) and "claim_key" in item and "action" in item
        }

        approved = 0
        rejected = 0
        kept = 0
        for sec in report.sections:
            updated_claims = []
            for c_idx, claim in enumerate(sec.claims):
                action = decisions.get(f"{sec.name}:{c_idx}")
                if action == "approve":
                    claim.status = "supported"
                    claim.review_reason = None
                    updated_claims.append(claim)
                    approved += 1
                elif action == "reject":
                    rejected += 1
                    continue
                else:
                    if claim.status == "needs_review":
                        kept += 1
                    updated_claims.append(claim)
            sec.claims = updated_claims

        report.status = _compute_report_status(report.sections)
        return {
            "sections": [s.model_dump(mode="json") for s in report.sections],
            "report": report.model_dump(mode="json"),
            "review_summary": {"approved": approved, "rejected": rejected, "kept": kept},
        }

    graph = StateGraph(ReportState)
    graph.add_node("input_guardrail", input_guardrail)
    graph.add_node("planner", planner)
    graph.add_node("run_section", run_section)
    graph.add_node("assemble_report", assemble_report)
    graph.add_node("output_guardrail", output_guardrail)
    graph.add_node("human_review", human_review)

    graph.set_entry_point("input_guardrail")
    graph.add_conditional_edges(
        "input_guardrail", route_after_input_guardrail, {"planner": "planner", "end": END}
    )
    graph.add_conditional_edges(
        "planner",
        route_after_planner,
        {"run_section": "run_section", "assemble_report": "assemble_report"},
    )
    graph.add_conditional_edges(
        "run_section",
        route_after_section,
        {"run_section": "run_section", "assemble_report": "assemble_report"},
    )
    graph.add_edge("assemble_report", "output_guardrail")
    graph.add_conditional_edges(
        "output_guardrail",
        route_after_output_guardrail,
        {"human_review": "human_review", "end": END},
    )
    graph.add_edge("human_review", END)

    return graph.compile(checkpointer=checkpointer)
