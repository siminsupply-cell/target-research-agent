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


def _fetched_ids(messages: list) -> dict[str, set[str]]:
    """Evidence IDs returned by tool calls in this session, grouped by citation source."""
    fetched: dict[str, set[str]] = {"pubmed": set(), "open_targets": set()}
    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        try:
            payload = json.loads(msg.content)
        except (json.JSONDecodeError, TypeError):
            continue
        if msg.name == "fetch_abstracts":
            _collect_field(payload, {"pmid"}, fetched["pubmed"])
        elif msg.name in ("resolve_target", "get_target_profile", "get_target_diseases"):
            _collect_field(payload, {"ensembl_id", "disease_id"}, fetched["open_targets"])
            _collect_field(payload, {"literature"}, fetched["pubmed"])
    return fetched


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

        if msg.name == "fetch_abstracts":
            items = payload.get("result", payload) if isinstance(payload, dict) else payload
            if isinstance(items, list):
                for art in items:
                    if isinstance(art, dict) and art.get("pmid"):
                        pmid = str(art["pmid"])
                        title = art.get("title", "")
                        abstract = art.get("abstract", "")
                        evidence[f"pubmed:{pmid}"] = f"{title}\n{abstract}".strip()[:2000]
        elif msg.name in ("resolve_target", "get_target_profile", "get_target_diseases"):
            if not isinstance(payload, dict):
                continue
            if ensembl_id := payload.get("ensembl_id"):
                key = f"open_targets:{ensembl_id}"
                snippet = json.dumps(payload, ensure_ascii=False)[:2000]
                if key not in evidence:
                    evidence[key] = snippet
                elif snippet not in evidence[key]:
                    evidence[key] = (evidence[key] + "\n" + snippet)[:3500]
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
    return evidence


def build_section_graph(
    llm: BaseChatModel, tools: list[BaseTool], max_turns: int = 6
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
        reply = await bound_llm.ainvoke([_system_message(state), *messages])
        new_messages.append(reply)
        return {"messages": new_messages, "turns": state.get("turns", 0) + 1}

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
        messages = list(state["messages"])
        evidence = _extract_evidence_map(state["messages"])
        limit_hit = bool(
            messages and isinstance(messages[-1], AIMessage) and messages[-1].tool_calls
        )
        if limit_hit:
            # Don't pass unanswered tool_calls to the structured-output call.
            messages = messages[:-1]
        prompt = [
            _system_message(state),
            *messages,
            HumanMessage(FINALIZE_PROMPT),
        ]

        draft: SectionDraft | None = None
        error: str | None = None
        for _ in range(2):
            try:
                draft = await draft_llm.ainvoke(prompt)
                if draft is not None:
                    break
                error = "no SectionDraft tool call"
            except (OutputParserException, ValidationError) as exc:
                error = f"{type(exc).__name__}: {exc}"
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

        fetched = _fetched_ids(state["messages"])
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
