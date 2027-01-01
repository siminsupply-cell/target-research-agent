"""LangGraph subgraph that researches one report section."""

import json
from typing import Annotated, Any, NotRequired, TypedDict

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from langchain_core.tools import BaseTool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import ValidationError

from .models import Section, SectionDraft, SectionName
from .prompts import FINALIZE_PROMPT, SECTION_SCOPES, SYSTEM_PROMPT


class SectionState(TypedDict):
    target: str
    section: SectionName
    messages: Annotated[list, add_messages]
    turns: int
    result: NotRequired[Section | None]
    plan_focus: NotRequired[str | None]
    resolved_target: NotRequired[dict[str, Any] | None]
    prefetched_context: NotRequired[str | None]
    prefetched_ids: NotRequired[dict[str, list[str]] | None]
    evidence: NotRequired[dict[str, str]]


def _system_message(state: SectionState) -> SystemMessage:
    section = state["section"]
    scope = SECTION_SCOPES.get(section, "")
    if plan_focus := state.get("plan_focus"):
        scope = f"{scope}\nResearch plan focus: {plan_focus}".strip()
    if resolved := state.get("resolved_target"):
        symbol = resolved.get("symbol", "")
        ensembl_id = resolved.get("ensembl_id", "")
        name = resolved.get("name", "")
        scope = (
            f"{scope}\nResolved Open Targets entry: {symbol} ({ensembl_id})"
            + (f" - {name}" if name else "")
        ).strip()
    if prefetched := state.get("prefetched_context"):
        scope = (
            f"{scope}\n\nPrefetched structured baseline data for this section "
            "(already fetched — DO NOT re-call tools just to refetch this same baseline; "
            "cite these IDs directly and spend your tool turns on deeper section-specific evidence):\n"
            f"{prefetched}"
        ).strip()
    return SystemMessage(
        SYSTEM_PROMPT.format(
            section=section,
            target=state["target"],
            scope=scope,
        )
    )


def _collect_field(node: Any, keys: set[str], out: set[str]) -> None:
    if isinstance(node, dict):
        for key in keys:
            if key in node and node[key] is not None:
                out.add(str(node[key]))
        for value in node.values():
            _collect_field(value, keys, out)
    elif isinstance(node, list):
        for item in node:
            _collect_field(item, keys, out)


def collect_ids_from_payload(
    tool_name: str, payload: Any, fetched: dict[str, set[str]]
) -> None:
    """Collect valid citation IDs from one parsed tool payload into `fetched`."""
    if tool_name == "fetch_abstracts":
        _collect_field(payload, {"pmid"}, fetched["pubmed"])
    elif tool_name in ("resolve_target", "get_target_profile", "get_target_diseases"):
        _collect_field(payload, {"ensembl_id", "disease_id"}, fetched["open_targets"])
        _collect_field(payload, {"literature"}, fetched["pubmed"])
    elif tool_name in ("search_chembl_targets", "get_target_drugs", "get_molecule_details"):
        _collect_field(payload, {"target_chembl_id", "molecule_chembl_id"}, fetched["chembl"])
    elif tool_name in ("search_clinical_trials", "get_trial_details"):
        _collect_field(payload, {"nct_id"}, fetched["clinicaltrials"])


def _fetched_ids(
    messages: list, prefetched_ids: dict[str, list[str]] | None = None
) -> dict[str, set[str]]:
    """Evidence IDs returned by tool calls (or prefetched) in this session, grouped by source."""
    fetched: dict[str, set[str]] = {
        "pubmed": set(),
        "open_targets": set(),
        "chembl": set(),
        "clinicaltrials": set(),
    }
    for src, ids in (prefetched_ids or {}).items():
        if src in fetched:
            fetched[src].update(str(i) for i in ids)
    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        try:
            payload = json.loads(msg.content)
        except (json.JSONDecodeError, TypeError):
            continue
        collect_ids_from_payload(str(msg.name or ""), payload, fetched)
    return fetched


def merge_evidence_snippet(
    evidence: dict[str, str], key: str, snippet: str, cap: int = 3500
) -> None:
    if key not in evidence:
        evidence[key] = snippet[:cap]
    elif snippet not in evidence[key]:
        evidence[key] = (evidence[key] + "\n" + snippet)[:cap]


def extract_evidence_from_payload(
    tool_name: str, payload: Any, evidence: dict[str, str]
) -> None:
    """Extract compact {source:id -> snippet} entries from one parsed tool payload."""
    if tool_name == "fetch_abstracts":
        items = payload.get("result", payload) if isinstance(payload, dict) else payload
        if isinstance(items, list):
            for art in items:
                if isinstance(art, dict) and art.get("pmid"):
                    pmid = str(art["pmid"])
                    title = art.get("title", "")
                    abstract = art.get("abstract", "")
                    evidence[f"pubmed:{pmid}"] = f"{title}\n{abstract}".strip()[:2000]
    elif tool_name in ("resolve_target", "get_target_profile", "get_target_diseases"):
        if not isinstance(payload, dict):
            return
        if ensembl_id := payload.get("ensembl_id"):
            merge_evidence_snippet(
                evidence,
                f"open_targets:{ensembl_id}",
                json.dumps(payload, ensure_ascii=False)[:2000],
            )
        for hit in payload.get("hits") or []:
            if isinstance(hit, dict) and hit.get("ensembl_id"):
                key = f"open_targets:{hit['ensembl_id']}"
                evidence.setdefault(key, json.dumps(hit, ensure_ascii=False)[:1000])
        for disease in payload.get("diseases") or []:
            if isinstance(disease, dict) and disease.get("disease_id"):
                key = f"open_targets:{disease['disease_id']}"
                evidence[key] = json.dumps(disease, ensure_ascii=False)[:1000]
        for liab in payload.get("safety_liabilities") or []:
            if isinstance(liab, dict) and liab.get("literature"):
                evidence.setdefault(
                    f"pubmed:{liab['literature']}",
                    json.dumps(liab, ensure_ascii=False)[:1000],
                )
    elif tool_name in ("search_chembl_targets", "get_target_drugs", "get_molecule_details"):
        if not isinstance(payload, dict):
            return
        for target in payload.get("targets") or []:
            if isinstance(target, dict) and target.get("target_chembl_id"):
                key = f"chembl:{target['target_chembl_id']}"
                evidence.setdefault(key, json.dumps(target, ensure_ascii=False)[:1000])
        if tid := payload.get("target_chembl_id"):
            merge_evidence_snippet(
                evidence,
                f"chembl:{tid}",
                json.dumps(payload, ensure_ascii=False)[:2500],
            )
        for drug in payload.get("drugs") or []:
            if isinstance(drug, dict) and drug.get("molecule_chembl_id"):
                merge_evidence_snippet(
                    evidence,
                    f"chembl:{drug['molecule_chembl_id']}",
                    json.dumps(drug, ensure_ascii=False)[:1500],
                )
        if mid := payload.get("molecule_chembl_id"):
            merge_evidence_snippet(
                evidence,
                f"chembl:{mid}",
                json.dumps(payload, ensure_ascii=False)[:2500],
            )
    elif tool_name in ("search_clinical_trials", "get_trial_details"):
        if not isinstance(payload, dict):
            return
        for study in payload.get("studies") or []:
            if isinstance(study, dict) and study.get("nct_id"):
                merge_evidence_snippet(
                    evidence,
                    f"clinicaltrials:{study['nct_id']}",
                    json.dumps(study, ensure_ascii=False)[:1500],
                )
        if nct_id := payload.get("nct_id"):
            merge_evidence_snippet(
                evidence,
                f"clinicaltrials:{nct_id}",
                json.dumps(payload, ensure_ascii=False)[:2500],
            )


def _extract_evidence_map(messages: list) -> dict[str, str]:
    """Build a compact {source:id -> snippet} map from tool outputs for citation verification."""
    evidence: dict[str, str] = {}
    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        try:
            payload = json.loads(msg.content)
        except (json.JSONDecodeError, TypeError):
            continue
        extract_evidence_from_payload(str(msg.name or ""), payload, evidence)
    return evidence


def _normalize_tool_call_ids(msg: AIMessage) -> AIMessage:
    """Ensure every tool call on an AIMessage has a non-empty, unique id."""
    if not isinstance(msg, AIMessage) or not msg.tool_calls:
        return msg
    seen: set[str] = set()
    needs_fix = False
    fixed_calls = []
    for idx, tc in enumerate(msg.tool_calls):
        cid = str(tc.get("id") or "").strip()
        if not cid or cid in seen:
            needs_fix = True
            cid = f"call-{idx}-{len(seen)}"
            while cid in seen:
                cid = f"{cid}-x"
            fixed_calls.append({**tc, "id": cid})
        else:
            fixed_calls.append(tc)
        seen.add(cid)
    if not needs_fix:
        return msg
    return msg.model_copy(update={"tool_calls": fixed_calls})


def sanitize_tool_messages(messages: list) -> list:
    """Ensure every AIMessage(tool_calls) is followed by matching ToolMessages (prevents 400 errors)."""
    sanitized: list = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if isinstance(msg, AIMessage) and msg.tool_calls:
            expected = [
                (str(tc.get("id") or ""), str(tc.get("name") or "tool"))
                for tc in msg.tool_calls
            ]
            # Gather all immediately following ToolMessages.
            j = i + 1
            tool_msgs: list[ToolMessage] = []
            while j < n and isinstance(messages[j], ToolMessage):
                tool_msgs.append(messages[j])
                j += 1

            # If this is a trailing unanswered AIMessage (e.g., turn limit hit), drop it cleanly.
            if not tool_msgs and j == n:
                break

            seen_ids = {str(tm.tool_call_id) for tm in tool_msgs}
            sanitized.append(msg)
            sanitized.extend(tool_msgs)
            for cid, tname in expected:
                if cid and cid not in seen_ids:
                    sanitized.append(
                        ToolMessage(
                            content="Tool call did not return a response.",
                            tool_call_id=cid,
                            name=tname,
                        )
                    )
            i = j
        elif isinstance(msg, ToolMessage):
            # Drop orphaned ToolMessage with no preceding AIMessage(tool_calls).
            i += 1
        else:
            sanitized.append(msg)
            i += 1
    return sanitized


def build_section_graph(
    llm: BaseChatModel, tools: list[BaseTool], max_turns: int = 8
):
    """Compile a graph: agent <-> tools loop, then a structured finalize node."""
    bound_llm = llm.bind_tools(tools)
    tool_node = ToolNode(tools)
    # Provider-neutral: some relays reject forced tool_choice, so use "auto".
    draft_llm = llm.bind_tools([SectionDraft], tool_choice="auto") | PydanticToolsParser(
        tools=[SectionDraft], first_tool_only=True
    )

    async def agent(state: SectionState) -> dict[str, Any]:
        messages = list(state["messages"])
        new_messages = []
        if not messages:
            new_messages.append(
                HumanMessage(f"Research the {state['section']} section for {state['target']}.")
            )
            messages = new_messages
        safe_history = sanitize_tool_messages(messages)
        turns = state.get("turns", 0)
        call_messages = [_system_message(state), *safe_history]
        if max_turns >= 3 and turns == max_turns - 2:
            call_messages.append(
                HumanMessage(
                    "Note: You have 1 tool round remaining for this section. "
                    "Fetch abstracts/details for IDs you already found rather than starting new broad searches."
                )
            )
        elif max_turns >= 2 and turns == max_turns - 1:
            call_messages.append(
                HumanMessage(
                    "Note: This is your final turn for this section. "
                    "Do NOT call any more tools — reply briefly that you are ready to finalize."
                )
            )
        reply = await bound_llm.ainvoke(call_messages)
        reply = _normalize_tool_call_ids(reply)
        new_messages.append(reply)
        return {"messages": new_messages, "turns": turns + 1}

    def route(state: SectionState) -> str:
        last = state["messages"][-1]
        if (
            isinstance(last, AIMessage)
            and last.tool_calls
            and state.get("turns", 0) < max_turns
        ):
            return "tools"
        return "finalize"

    async def finalize(state: SectionState) -> dict[str, Any]:
        section: SectionName = state["section"]
        raw_messages = list(state["messages"])
        evidence = _extract_evidence_map(raw_messages)
        limit_hit = bool(
            raw_messages
            and isinstance(raw_messages[-1], AIMessage)
            and raw_messages[-1].tool_calls
        )
        safe_messages = sanitize_tool_messages(
            raw_messages[:-1] if limit_hit else raw_messages
        )
        base_prompt = [
            _system_message(state),
            *safe_messages,
            HumanMessage(FINALIZE_PROMPT),
        ]

        draft: SectionDraft | None = None
        error: str | None = None
        prompt = base_prompt
        for attempt in range(2):
            try:
                draft = await draft_llm.ainvoke(prompt)
                if draft is not None:
                    break
                error = "no SectionDraft tool call"
            except (OutputParserException, ValidationError) as exc:
                error = f"{type(exc).__name__}: {exc}"
            if attempt == 0:
                # Give explicit repair feedback so the model doesn't repeat a disabled search tool call.
                prompt = [
                    *base_prompt,
                    HumanMessage(
                        f"Your previous response could not be parsed ({error}). "
                        "All search and fetch tools are DISABLED. "
                        "Do NOT call any other tool — invoke ONLY the `SectionDraft` tool now "
                        "with your summary and claims."
                    ),
                ]
        if draft is None:
            return {
                "result": Section(
                    name=section,
                    claims=[],
                    status="needs_review",
                    note=f"structured output failed: {error}",
                ),
                "evidence": evidence,
            }

        fetched = _fetched_ids(raw_messages, state.get("prefetched_ids"))
        claims = []
        for claim in draft.claims:
            unfetched = [
                f"{c.source}:{c.id}"
                for c in claim.citations
                if c.source in fetched and c.id not in fetched[c.source]
            ]
            if unfetched:
                claim.status = "needs_review"
                claim.review_reason = f"引用 ID 未在本次检索中获取 ({', '.join(unfetched)})"
            claims.append(claim)

        if limit_hit:
            return {
                "result": Section(
                    name=section,
                    summary=draft.summary,
                    claims=claims,
                    status="needs_review",
                    note="turn limit reached",
                ),
                "evidence": evidence,
            }
        return {
            "result": Section(name=section, summary=draft.summary, claims=claims),
            "evidence": evidence,
        }

    graph = StateGraph(SectionState)
    graph.add_node("agent", agent)
    graph.add_node("tools", tool_node)
    graph.add_node("finalize", finalize)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", "finalize": "finalize"})
    graph.add_edge("tools", "agent")
    graph.add_edge("finalize", END)
    return graph.compile()
