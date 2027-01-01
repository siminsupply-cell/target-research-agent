"""Parent LangGraph report workflow: guardrails, shared prefetch, planner, parallel sections, HITL."""

import asyncio
import json
from typing import Annotated, Any, TypedDict

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, StateGraph
from langgraph.types import Send, interrupt
from pydantic import ValidationError

from .models import (
    ALL_SECTIONS,
    CitationCheckResult,
    DeduplicationPlan,
    PlanStep,
    Report,
    ResearchPlan,
    ResolvedTarget,
    Section,
    SectionName,
)
from .prompts import (
    DEDUPLICATE_PROMPT,
    OUTPUT_GUARDRAIL_PROMPT,
    PLANNER_PROMPT,
    SECTION_SCOPES,
)
from .section_graph import (
    build_section_graph,
    collect_ids_from_payload,
    extract_evidence_from_payload,
    merge_evidence_snippet,
)


def _merge_sections(
    existing: list[dict[str, Any]], update: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if not update:
        return list(existing or [])
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for sec in existing or []:
        name = str(sec["name"])
        merged[name] = sec
        order.append(name)
    for sec in update:
        name = str(sec["name"])
        if name not in merged:
            order.append(name)
        merged[name] = sec
    return [merged[name] for name in order]


def _merge_plan(
    existing: list[dict[str, Any]], update: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if not update:
        return list(existing or [])
    if not existing:
        return list(update)
    by_sec: dict[str, dict[str, Any]] = {str(s["section"]): dict(s) for s in existing}
    order = [str(s["section"]) for s in existing]
    for step in update:
        sec = str(step["section"])
        if sec in by_sec:
            by_sec[sec].update(step)
        else:
            by_sec[sec] = dict(step)
            order.append(sec)
    return [by_sec[sec] for sec in order]


def _merge_evidence(existing: dict[str, str], update: dict[str, str]) -> dict[str, str]:
    merged = dict(existing or {})
    for k, v in (update or {}).items():
        merge_evidence_snippet(merged, k, v)
    return merged


class ReportState(TypedDict):
    """JSON-serializable state so any LangGraph checkpointer persists without custom serde."""

    target: str
    sections_to_run: list[SectionName]
    resolved_target: dict[str, Any] | None
    rejection_reason: str | None
    prefetched: dict[str, Any]
    plan: Annotated[list[dict[str, Any]], _merge_plan]
    sections: Annotated[list[dict[str, Any]], _merge_sections]
    evidence: Annotated[dict[str, str], _merge_evidence]
    report: dict[str, Any] | None


class SectionTaskState(TypedDict):
    """Payload dispatched to each parallel `run_section` branch via LangGraph Send."""

    target: str
    resolved_target: dict[str, Any] | None
    prefetched: dict[str, Any]
    section_step: dict[str, Any]


def initial_report_state(
    target: str, sections: list[SectionName] | None = None
) -> ReportState:
    return {
        "target": target.strip(),
        "sections_to_run": list(sections) if sections is not None else list(ALL_SECTIONS),
        "resolved_target": None,
        "rejection_reason": None,
        "prefetched": {},
        "plan": [],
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


async def _safe_invoke_json(tool: BaseTool, args: dict[str, Any]) -> dict[str, Any] | None:
    try:
        raw = await tool.ainvoke(args)
    except Exception:  # noqa: BLE001
        return None
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except (json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _summarize_prefetch(prefetched: dict[str, Any]) -> str:
    parts: list[str] = []
    if diseases := prefetched.get("diseases"):
        top = [d.get("disease_name") for d in (diseases.get("diseases") or [])[:4] if d.get("disease_name")]
        count = diseases.get("total_count", len(diseases.get("diseases") or []))
        parts.append(f"Open Targets associated diseases: {count} total (top: {', '.join(top)})")
    if drugs := prefetched.get("chembl_drugs"):
        drug_list = drugs.get("drugs") or []
        approved = [
            d.get("pref_name") or d.get("molecule_chembl_id")
            for d in drug_list
            if (d.get("max_phase") or 0) >= 4
        ]
        clinical = [d for d in drug_list if d.get("max_phase") is not None and d["max_phase"] < 4]
        parts.append(
            f"ChEMBL drugs: {len(approved)} approved ({', '.join(approved[:6]) or 'none'}), "
            f"{len(clinical)} clinical-stage candidates"
        )
    if trials := prefetched.get("trials"):
        total = trials.get("total_count", len(trials.get("studies") or []))
        parts.append(f"ClinicalTrials.gov: {total} matching studies found")
    return "\n".join(parts)


def build_section_prefetch(
    section: SectionName, prefetched: dict[str, Any]
) -> tuple[str | None, dict[str, list[str]]]:
    """Slice shared prefetched data to only what `section` needs, plus its valid citation IDs."""
    if not prefetched:
        return None, {}

    fetched: dict[str, set[str]] = {
        "pubmed": set(),
        "open_targets": set(),
        "chembl": set(),
        "clinicaltrials": set(),
    }
    blocks: list[str] = []

    profile = prefetched.get("profile")
    diseases = prefetched.get("diseases")
    chembl_drugs = prefetched.get("chembl_drugs")
    trials = prefetched.get("trials")

    if section == "biology" and isinstance(profile, dict):
        slice_data = {
            "ensembl_id": profile.get("ensembl_id"),
            "symbol": profile.get("symbol"),
            "name": profile.get("name"),
            "biotype": profile.get("biotype"),
            "function_descriptions": profile.get("function_descriptions") or [],
            "tractability": profile.get("tractability") or {},
        }
        collect_ids_from_payload("get_target_profile", slice_data, fetched)
        blocks.append("Open Targets profile:\n" + json.dumps(slice_data, ensure_ascii=False))

    elif section == "cancer_types" and isinstance(diseases, dict):
        slice_data = {
            "ensembl_id": diseases.get("ensembl_id"),
            "symbol": diseases.get("symbol"),
            "total_count": diseases.get("total_count"),
            "diseases": (diseases.get("diseases") or [])[:15],
        }
        collect_ids_from_payload("get_target_diseases", slice_data, fetched)
        blocks.append(
            "Open Targets associated diseases:\n" + json.dumps(slice_data, ensure_ascii=False)
        )

    elif section == "approved_drugs":
        if isinstance(chembl_drugs, dict):
            approved = [
                d
                for d in (chembl_drugs.get("drugs") or [])
                if d.get("max_phase") is not None and d["max_phase"] >= 4
            ]
            slice_data = {
                "target_chembl_id": chembl_drugs.get("target_chembl_id"),
                "approved_count": len(approved),
                "approved_drugs": approved,
            }
            collect_ids_from_payload("get_target_drugs", slice_data, fetched)
            blocks.append(
                "ChEMBL approved drugs (max_phase=4):\n" + json.dumps(slice_data, ensure_ascii=False)
            )
        if isinstance(trials, dict):
            late_phase = [
                s
                for s in (trials.get("studies") or [])
                if any(p in ("PHASE3", "PHASE4") for p in (s.get("phases") or []))
            ][:8]
            if late_phase:
                slice_trials = {"studies": late_phase}
                collect_ids_from_payload("search_clinical_trials", slice_trials, fetched)
                blocks.append(
                    "ClinicalTrials.gov Phase 3/4 studies:\n"
                    + json.dumps(slice_trials, ensure_ascii=False)
                )

    elif section == "pipeline":
        if isinstance(chembl_drugs, dict):
            investigational = [
                d
                for d in (chembl_drugs.get("drugs") or [])
                if d.get("max_phase") is None or d["max_phase"] < 4
            ][:15]
            slice_data = {
                "target_chembl_id": chembl_drugs.get("target_chembl_id"),
                "investigational_drugs": investigational,
            }
            collect_ids_from_payload("get_target_drugs", slice_data, fetched)
            blocks.append(
                "ChEMBL investigational/clinical candidates:\n"
                + json.dumps(slice_data, ensure_ascii=False)
            )
        if isinstance(trials, dict):
            slice_trials = {
                "query": trials.get("query"),
                "total_count": trials.get("total_count"),
                "studies": (trials.get("studies") or [])[:15],
            }
            collect_ids_from_payload("search_clinical_trials", slice_trials, fetched)
            blocks.append(
                "ClinicalTrials.gov studies overview:\n"
                + json.dumps(slice_trials, ensure_ascii=False)
            )

    elif section == "resistance":
        if isinstance(chembl_drugs, dict) and chembl_drugs.get("drugs"):
            brief_drugs = [
                {
                    "molecule_chembl_id": d.get("molecule_chembl_id"),
                    "pref_name": d.get("pref_name"),
                    "max_phase": d.get("max_phase"),
                    "mechanism_of_action": d.get("mechanism_of_action"),
                }
                for d in (chembl_drugs.get("drugs") or [])[:10]
            ]
            slice_data = {
                "target_chembl_id": chembl_drugs.get("target_chembl_id"),
                "known_drugs": brief_drugs,
            }
            collect_ids_from_payload("get_target_drugs", slice_data, fetched)
            blocks.append(
                "Known ChEMBL drugs for this target (use to focus resistance & combination queries):\n"
                + json.dumps(slice_data, ensure_ascii=False)
            )

    elif section == "risks":
        if isinstance(profile, dict):
            slice_profile = {
                "ensembl_id": profile.get("ensembl_id"),
                "symbol": profile.get("symbol"),
                "tractability": profile.get("tractability") or {},
                "safety_liabilities": profile.get("safety_liabilities") or [],
            }
            collect_ids_from_payload("get_target_profile", slice_profile, fetched)
            blocks.append(
                "Open Targets tractability & safety liabilities:\n"
                + json.dumps(slice_profile, ensure_ascii=False)
            )
        if isinstance(chembl_drugs, dict):
            flagged = [
                {
                    "molecule_chembl_id": d.get("molecule_chembl_id"),
                    "pref_name": d.get("pref_name"),
                    "black_box_warning": d.get("black_box_warning"),
                    "withdrawn_flag": d.get("withdrawn_flag"),
                }
                for d in (chembl_drugs.get("drugs") or [])
                if d.get("black_box_warning") or d.get("withdrawn_flag")
            ]
            slice_drugs = {
                "target_chembl_id": chembl_drugs.get("target_chembl_id"),
                "total_drugs": chembl_drugs.get("total_count", 0),
                "flagged_safety_drugs": flagged,
            }
            collect_ids_from_payload("get_target_drugs", slice_drugs, fetched)
            blocks.append(
                "ChEMBL drug safety flags:\n" + json.dumps(slice_drugs, ensure_ascii=False)
            )
        if isinstance(trials, dict):
            stopped = [
                s
                for s in (trials.get("studies") or [])
                if s.get("status") in ("TERMINATED", "SUSPENDED", "WITHDRAWN")
                or s.get("why_stopped")
            ]
            if stopped:
                slice_trials = {"stopped_studies": stopped}
                collect_ids_from_payload("search_clinical_trials", slice_trials, fetched)
                blocks.append(
                    "ClinicalTrials.gov terminated/suspended studies:\n"
                    + json.dumps(slice_trials, ensure_ascii=False)
                )

    if not blocks:
        return None, {}
    ids_out = {src: sorted(vals) for src, vals in fetched.items() if vals}
    return "\n\n".join(blocks), ids_out


def build_report_graph(
    llm: BaseChatModel,
    tools: list[BaseTool],
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    use_planner: bool = True,
    deduplicate: bool = False,
    human_in_the_loop: bool = False,
    max_section_turns: int = 6,
    section_graph: Any | None = None,
):
    """Compile the full multi-section report graph with shared prefetch and parallel sections."""
    compiled_section = section_graph or build_section_graph(
        llm, tools, max_turns=max_section_turns
    )
    tools_by_name = {t.name: t for t in tools}
    resolve_tool = tools_by_name.get("resolve_target")

    planner_llm = llm.bind_tools([ResearchPlan], tool_choice="auto") | PydanticToolsParser(
        tools=[ResearchPlan], first_tool_only=True
    )
    dedup_llm = llm.bind_tools([DeduplicationPlan], tool_choice="auto") | PydanticToolsParser(
        tools=[DeduplicationPlan], first_tool_only=True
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
        return "end" if state.get("rejection_reason") else "prefetch"

    async def prefetch(state: ReportState) -> dict[str, Any]:
        """Concurrently fetch shared structured baseline data across sources (0 LLM calls)."""
        resolved = state.get("resolved_target") or {}
        ensembl_id = str(resolved.get("ensembl_id") or "")
        symbol = str(resolved.get("symbol") or state["target"])
        target_query = state["target"]

        prefetched: dict[str, Any] = {}
        evidence: dict[str, str] = {}

        async def _fetch_profile() -> None:
            tool = tools_by_name.get("get_target_profile")
            if tool and ensembl_id:
                data = await _safe_invoke_json(tool, {"ensembl_id": ensembl_id})
                if data:
                    prefetched["profile"] = data
                    extract_evidence_from_payload("get_target_profile", data, evidence)

        async def _fetch_diseases() -> None:
            tool = tools_by_name.get("get_target_diseases")
            if tool and ensembl_id:
                data = await _safe_invoke_json(
                    tool, {"ensembl_id": ensembl_id, "max_results": 20}
                )
                if data:
                    prefetched["diseases"] = data
                    extract_evidence_from_payload("get_target_diseases", data, evidence)

        async def _fetch_chembl() -> None:
            search_tool = tools_by_name.get("search_chembl_targets")
            drugs_tool = tools_by_name.get("get_target_drugs")
            if not search_tool:
                return
            search_data = await _safe_invoke_json(
                search_tool, {"query": symbol, "max_results": 5}
            )
            if not search_data:
                return
            extract_evidence_from_payload("search_chembl_targets", search_data, evidence)
            targets = search_data.get("targets") or []
            if not targets:
                return
            top_target = targets[0]
            prefetched["chembl_target"] = top_target
            tid = top_target.get("target_chembl_id")
            if drugs_tool and tid:
                drugs_data = await _safe_invoke_json(
                    drugs_tool, {"target_chembl_id": str(tid), "max_results": 25}
                )
                if drugs_data:
                    prefetched["chembl_drugs"] = drugs_data
                    extract_evidence_from_payload("get_target_drugs", drugs_data, evidence)

        async def _fetch_trials() -> None:
            tool = tools_by_name.get("search_clinical_trials")
            if not tool:
                return
            data = await _safe_invoke_json(tool, {"query": target_query, "max_results": 15})
            if (
                (not data or not data.get("studies"))
                and target_query.strip().upper() != symbol.strip().upper()
            ):
                data = await _safe_invoke_json(tool, {"query": symbol, "max_results": 15})
            if data:
                prefetched["trials"] = data
                extract_evidence_from_payload("search_clinical_trials", data, evidence)

        await asyncio.gather(
            _fetch_profile(),
            _fetch_diseases(),
            _fetch_chembl(),
            _fetch_trials(),
        )
        return {"prefetched": prefetched, "evidence": evidence}

    async def planner(state: ReportState) -> dict[str, Any]:
        requested = list(state["sections_to_run"])
        resolved = state["resolved_target"] or {}
        default_steps = {
            sec: PlanStep(section=sec, focus=SECTION_SCOPES.get(sec, "")) for sec in requested
        }

        steps_by_section: dict[SectionName, PlanStep] = {}
        if use_planner and requested:
            prefetch_summary = _summarize_prefetch(state.get("prefetched") or {})
            prompt = PLANNER_PROMPT.format(
                target=state["target"],
                symbol=resolved.get("symbol", state["target"]),
                ensembl_id=resolved.get("ensembl_id", ""),
                sections=", ".join(requested),
            )
            if prefetch_summary:
                prompt = f"{prompt}\n\nPrefetched baseline overview:\n{prefetch_summary}"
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
        return {"plan": [step.model_dump(mode="json") for step in ordered]}

    def route_after_planner(state: ReportState) -> list[Send] | str:
        plan = state.get("plan") or []
        if not plan:
            return "assemble_report"
        return [
            Send(
                "run_section",
                {
                    "target": state["target"],
                    "resolved_target": state.get("resolved_target"),
                    "prefetched": state.get("prefetched") or {},
                    "section_step": step,
                },
            )
            for step in plan
        ]

    async def run_section(state: SectionTaskState) -> dict[str, Any]:
        step = PlanStep.model_validate(state["section_step"])
        prefetched_context, prefetched_ids = build_section_prefetch(
            step.section, state.get("prefetched") or {}
        )

        sub_state = await compiled_section.ainvoke(
            {
                "target": state["target"],
                "section": step.section,
                "messages": [],
                "turns": 0,
                "plan_focus": step.focus,
                "resolved_target": state.get("resolved_target"),
                "prefetched_context": prefetched_context,
                "prefetched_ids": prefetched_ids,
            }
        )
        section_obj = sub_state["result"]
        section_dict = (
            section_obj.model_dump(mode="json")
            if isinstance(section_obj, Section)
            else Section.model_validate(section_obj).model_dump(mode="json")
        )

        return {
            "plan": [{"section": step.section, "status": "done"}],
            "sections": [section_dict],
            "evidence": sub_state.get("evidence") or {},
        }

    async def assemble_report(state: ReportState) -> dict[str, Any]:
        plan = [PlanStep.model_validate(p) for p in state["plan"]]
        sections_by_name = {
            sec.name: sec
            for sec in (Section.model_validate(s) for s in state["sections"])
        }
        ordered_sections = [
            sections_by_name[step.section]
            for step in plan
            if step.section in sections_by_name
        ]
        # Preserve any section not listed in plan (defensive fallback).
        plan_names = {step.section for step in plan}
        for name, sec in sections_by_name.items():
            if name not in plan_names:
                ordered_sections.append(sec)

        dedup_dropped = 0
        if deduplicate and len(ordered_sections) >= 2:
            compact_sections = [
                {
                    "section": sec.name,
                    "claims": [
                        {"claim_key": f"{sec.name}:{idx}", "text": c.text}
                        for idx, c in enumerate(sec.claims)
                    ],
                }
                for sec in ordered_sections
                if sec.claims
            ]
            if len(compact_sections) >= 2:
                try:
                    dedup_plan = await dedup_llm.ainvoke(
                        [
                            HumanMessage(
                                DEDUPLICATE_PROMPT.format(
                                    payload=json.dumps(
                                        compact_sections, ensure_ascii=False, indent=2
                                    )
                                )
                            )
                        ]
                    )
                except (OutputParserException, ValidationError):
                    dedup_plan = None
                if dedup_plan and dedup_plan.drop_keys:
                    drop_set = set(dedup_plan.drop_keys)
                    for sec in ordered_sections:
                        if len(sec.claims) <= 3:
                            continue
                        kept_claims = []
                        remaining = len(sec.claims)
                        for idx, claim in enumerate(sec.claims):
                            key = f"{sec.name}:{idx}"
                            if key in drop_set and remaining > 3:
                                dedup_dropped += 1
                                remaining -= 1
                                continue
                            kept_claims.append(claim)
                        sec.claims = kept_claims

        resolved = (
            ResolvedTarget.model_validate(state["resolved_target"])
            if state.get("resolved_target")
            else None
        )
        report = Report(
            target=state["target"],
            resolved_target=resolved,
            sections=ordered_sections,
            status=_compute_report_status(ordered_sections),
            plan=plan,
        )
        return {
            "sections": [s.model_dump(mode="json") for s in ordered_sections],
            "report": report.model_dump(mode="json"),
            "dedup_dropped": dedup_dropped,
        }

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
    graph.add_node("prefetch", prefetch)
    graph.add_node("planner", planner)
    graph.add_node("run_section", run_section)
    graph.add_node("assemble_report", assemble_report)
    graph.add_node("output_guardrail", output_guardrail)
    graph.add_node("human_review", human_review)

    graph.set_entry_point("input_guardrail")
    graph.add_conditional_edges(
        "input_guardrail", route_after_input_guardrail, {"prefetch": "prefetch", "end": END}
    )
    graph.add_edge("prefetch", "planner")
    graph.add_conditional_edges(
        "planner",
        route_after_planner,
        ["run_section", "assemble_report"],
    )
    graph.add_edge("run_section", "assemble_report")
    graph.add_edge("assemble_report", "output_guardrail")
    graph.add_conditional_edges(
        "output_guardrail",
        route_after_output_guardrail,
        {"human_review": "human_review", "end": END},
    )
    graph.add_edge("human_review", END)

    return graph.compile(checkpointer=checkpointer)
