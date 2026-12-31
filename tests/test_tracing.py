import json
from typing import Any, TypedDict

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool, ToolException
from langgraph.graph import END, StateGraph

from target_research_agent.agent.section_graph import build_section_graph
from target_research_agent.agent.tracing import (
    TrajectoryCallbackHandler,
    TrajectoryStore,
    format_trajectory,
)

from .fake_llm import ScriptedChatModel, draft_call, tool_call

pytestmark = pytest.mark.anyio


def _fetch_abstracts(pmids: list[str]) -> str:
    return json.dumps(
        {"result": [{"pmid": p, "title": f"Article {p}", "abstract": "..."} for p in pmids]}
    )


FETCH_TOOL = StructuredTool.from_function(
    _fetch_abstracts, name="fetch_abstracts", description="Fetch PubMed abstracts"
)

CLAIM_111 = {
    "text": "KRAS is a GTPase.",
    "citations": [{"source": "pubmed", "id": "111"}],
}


async def test_records_nested_node_llm_and_tool_spans(tmp_path):
    llm = ScriptedChatModel(
        replies=[
            tool_call("fetch_abstracts", {"pmids": ["111"]}, "c1"),
            AIMessage(
                content="Enough evidence.",
                usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
            ),
            draft_call([CLAIM_111]),
        ]
    )
    graph = build_section_graph(llm, [FETCH_TOOL])

    with TrajectoryStore(tmp_path / "traj.db") as store:
        tracer = TrajectoryCallbackHandler(
            store, run_id="run-1", cost_per_token=(0.001, 0.002)
        )
        await graph.ainvoke(
            {"target": "KRAS", "section": "biology", "messages": [], "turns": 0},
            config={"callbacks": [tracer]},
        )
        spans = store.get_run("run-1")
        runs = store.list_runs()

    # Nodes: agent (turn 1), tools, agent (turn 2), finalize
    # Children: llm under agent #1, tool under tools, llm under agent #2, llm under finalize
    summary = [(s.kind, s.name) for s in spans]
    assert summary == [
        ("node", "agent"),
        ("llm", "ScriptedChatModel"),
        ("node", "tools"),
        ("tool", "fetch_abstracts"),
        ("node", "agent"),
        ("llm", "ScriptedChatModel"),
        ("node", "finalize"),
        ("llm", "ScriptedChatModel"),
    ]

    by_id = {s.span_id: s for s in spans}
    for s in spans:
        assert s.ended_at is not None and s.ended_at >= s.started_at
        assert s.error is None

    # Every llm/tool span should nest cleanly under its LangGraph node (not RunnableSequence).
    llm_spans = [s for s in spans if s.kind == "llm"]
    assert [by_id[s.parent_id].name for s in llm_spans] == ["agent", "agent", "finalize"]

    tool_span = next(s for s in spans if s.kind == "tool")
    assert by_id[tool_span.parent_id].name == "tools"
    assert tool_span.input == {"pmids": ["111"]}

    # Token usage & cost captured on the second LLM call.
    assert llm_spans[1].tokens_in == 120
    assert llm_spans[1].tokens_out == 30
    assert llm_spans[1].cost == pytest.approx(120 * 0.001 + 30 * 0.002)

    assert len(runs) == 1
    assert runs[0]["run_id"] == "run-1"
    assert runs[0]["span_count"] == 8
    assert runs[0]["tokens_in"] == 120
    assert runs[0]["tokens_out"] == 30
    assert runs[0]["error_count"] == 0


async def test_records_handled_tool_error(tmp_path):
    def broken_tool(query: str) -> str:
        raise ToolException("PubMed unavailable after retries")

    tool = StructuredTool.from_function(
        broken_tool, name="search_pubmed", description="search", handle_tool_error=True
    )
    llm = ScriptedChatModel(
        replies=[
            tool_call("search_pubmed", {"query": "KRAS"}, "c1"),
            AIMessage(content="continuing without PubMed"),
            draft_call([]),
        ]
    )
    graph = build_section_graph(llm, [tool])

    with TrajectoryStore(tmp_path / "traj.db") as store:
        tracer = TrajectoryCallbackHandler(store, run_id="run-err")
        await graph.ainvoke(
            {"target": "KRAS", "section": "biology", "messages": [], "turns": 0},
            config={"callbacks": [tracer]},
        )
        spans = store.get_run("run-err")
        runs = store.list_runs()

    tool_span = next(s for s in spans if s.kind == "tool")
    assert tool_span.name == "search_pubmed"
    assert tool_span.error == "PubMed unavailable after retries"
    assert runs[0]["error_count"] == 1


async def test_records_guardrail_kind(tmp_path):
    class SimpleState(TypedDict):
        target: str
        ok: bool

    def input_guardrail(state: SimpleState) -> dict[str, Any]:
        return {"ok": bool(state["target"])}

    g = StateGraph(SimpleState)
    g.add_node("input_guardrail", input_guardrail)
    g.set_entry_point("input_guardrail")
    g.add_edge("input_guardrail", END)
    compiled = g.compile()

    with TrajectoryStore(tmp_path / "traj.db") as store:
        tracer = TrajectoryCallbackHandler(store, run_id="run-guard")
        await compiled.ainvoke({"target": "KRAS", "ok": False}, config={"callbacks": [tracer]})
        spans = store.get_run("run-guard")

    assert len(spans) == 1
    assert spans[0].kind == "guardrail"
    assert spans[0].name == "input_guardrail"
    assert spans[0].output == {"ok": True}

    rendered = format_trajectory(spans)
    assert "Trajectory run-guard (1 spans" in rendered
    assert "- [guardrail] input_guardrail" in rendered
