import json
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from target_research_agent.agent.models import Citation, Claim, Section
from target_research_agent.agent.report_graph import (
    build_report_graph,
    initial_report_state,
    parse_report,
)
from target_research_agent.agent.tracing import TrajectoryCallbackHandler, TrajectoryStore

from .fake_llm import ScriptedChatModel, draft_call, tool_call

pytestmark = pytest.mark.anyio


def _make_tools():
    def resolve_target(query: str, max_results: int = 5) -> str:
        if query.upper() == "KRAS":
            return json.dumps(
                {
                    "query": query,
                    "total": 1,
                    "hits": [
                        {
                            "ensembl_id": "ENSG00000133703",
                            "symbol": "KRAS",
                            "name": "KRAS proto-oncogene, GTPase",
                            "biotype": "protein_coding",
                            "score": 145.0,
                        }
                    ],
                }
            )
        return json.dumps({"query": query, "total": 0, "hits": []})

    def fetch_abstracts(pmids: list[str]) -> str:
        return json.dumps(
            {
                "result": [
                    {
                        "pmid": p,
                        "title": f"KRAS study {p}",
                        "abstract": "KRAS is an oncogenic GTPase frequently mutated in NSCLC.",
                    }
                    for p in pmids
                ]
            }
        )

    return [
        StructuredTool.from_function(
            resolve_target, name="resolve_target", description="Resolve target in Open Targets"
        ),
        StructuredTool.from_function(
            fetch_abstracts, name="fetch_abstracts", description="Fetch PubMed abstracts"
        ),
    ]


def _plan_call(steps: list[dict[str, str]]) -> AIMessage:
    return tool_call("ResearchPlan", {"steps": steps}, "plan-1")


def _verdict_call(verdicts: list[dict[str, Any]]) -> AIMessage:
    return tool_call("CitationCheckResult", {"verdicts": verdicts}, "check-1")


async def test_happy_path_with_planner_guardrails_and_tracing(tmp_path):
    llm = ScriptedChatModel(
        replies=[
            # 1. planner
            _plan_call(
                [
                    {"section": "biology", "focus": "Focus on KRAS GTPase cycling."},
                    {"section": "cancer_types", "focus": "Focus on NSCLC and PDAC prevalence."},
                ]
            ),
            # 2. biology section: tool -> summary -> draft
            tool_call("fetch_abstracts", {"pmids": ["111"]}, "c1"),
            AIMessage(content="Biology done."),
            draft_call(
                [
                    {
                        "text": "KRAS is an oncogenic GTPase.",
                        "citations": [{"source": "pubmed", "id": "111"}],
                    }
                ]
            ),
            # 3. cancer_types section: tool -> summary -> draft
            tool_call("fetch_abstracts", {"pmids": ["222"]}, "c2"),
            AIMessage(content="Cancer types done."),
            draft_call(
                [
                    {
                        "text": "KRAS is frequently mutated in NSCLC.",
                        "citations": [{"source": "pubmed", "id": "222"}],
                    }
                ]
            ),
            # 4. output_guardrail semantic citation verifier
            _verdict_call(
                [
                    {"claim_key": "biology:0", "supported": True, "reason": "Matches abstract."},
                    {
                        "claim_key": "cancer_types:0",
                        "supported": True,
                        "reason": "Matches abstract.",
                    },
                ]
            ),
        ]
    )

    graph = build_report_graph(llm, _make_tools(), use_planner=True)
    with TrajectoryStore(tmp_path / "traj.db") as store:
        tracer = TrajectoryCallbackHandler(store, run_id="report-1")
        state = await graph.ainvoke(
            initial_report_state("KRAS", sections=["biology", "cancer_types"]),
            config={"callbacks": [tracer]},
        )
        spans = store.get_run("report-1")

    report = parse_report(state)
    assert report.status == "complete"
    assert report.resolved_target is not None
    assert report.resolved_target.ensembl_id == "ENSG00000133703"
    assert [s.name for s in report.sections] == ["biology", "cancer_types"]
    assert all(step.status == "done" for step in report.plan)
    assert report.plan[0].focus == "Focus on KRAS GTPase cycling."

    # Guardrail spans and nested tool/llm spans recorded.
    guardrail_names = [s.name for s in spans if s.kind == "guardrail"]
    assert guardrail_names == ["input_guardrail", "output_guardrail"]
    tool_names = [s.name for s in spans if s.kind == "tool"]
    assert "resolve_target" in tool_names
    assert tool_names.count("fetch_abstracts") == 2


async def test_input_guardrail_rejects_unknown_target():
    # LLM has no replies: if planner or any section ran, ScriptedChatModel would raise.
    llm = ScriptedChatModel(replies=[])
    graph = build_report_graph(llm, _make_tools())
    state = await graph.ainvoke(initial_report_state("NOT_A_REAL_GENE_XYZ"))
    report = parse_report(state)

    assert report.status == "rejected"
    assert report.sections == []
    assert "not found" in (report.rejection_reason or "").lower()


async def test_input_guardrail_falls_back_to_base_gene_symbol():
    llm = ScriptedChatModel(
        replies=[
            tool_call("fetch_abstracts", {"pmids": ["111"]}, "c1"),
            AIMessage(content="done"),
            draft_call(
                [
                    {
                        "text": "KRAS G12C is an oncogenic mutation.",
                        "citations": [{"source": "pubmed", "id": "111"}],
                    }
                ]
            ),
            _verdict_call([{"claim_key": "biology:0", "supported": True, "reason": "ok"}]),
        ]
    )
    graph = build_report_graph(llm, _make_tools(), use_planner=False)
    state = await graph.ainvoke(initial_report_state("KRAS G12C", sections=["biology"]))
    report = parse_report(state)

    assert report.status == "complete"
    assert report.resolved_target is not None
    assert report.resolved_target.symbol == "KRAS"
    assert report.resolved_target.query == "KRAS G12C"


async def test_output_guardrail_flags_unsupported_claim_without_dropping():
    llm = ScriptedChatModel(
        replies=[
            tool_call("fetch_abstracts", {"pmids": ["111"]}, "c1"),
            AIMessage(content="done"),
            draft_call(
                [
                    {
                        "text": "KRAS is an oncogenic GTPase.",
                        "citations": [{"source": "pubmed", "id": "111"}],
                    },
                    {
                        "text": "KRAS causes hair loss in mice.",
                        "citations": [{"source": "pubmed", "id": "111"}],
                    },
                ]
            ),
            _verdict_call(
                [
                    {"claim_key": "biology:0", "supported": True, "reason": "Directly stated."},
                    {
                        "claim_key": "biology:1",
                        "supported": False,
                        "reason": "Abstract says nothing about hair loss.",
                    },
                ]
            ),
        ]
    )
    graph = build_report_graph(llm, _make_tools(), use_planner=False)
    state = await graph.ainvoke(initial_report_state("KRAS", sections=["biology"]))
    report = parse_report(state)

    assert report.status == "needs_review"
    claims = report.sections[0].claims
    assert len(claims) == 2  # never silently dropped
    assert claims[0].status == "supported"
    assert claims[1].status == "needs_review"


async def test_sqlite_checkpointer_resumes_after_section_failure(tmp_path):
    called_sections: list[str] = []
    should_fail = {"cancer_types": True}

    class FlakySectionSubgraph:
        async def ainvoke(self, sub_input: dict[str, Any]) -> dict[str, Any]:
            sec = sub_input["section"]
            called_sections.append(sec)
            if should_fail.get(sec):
                should_fail[sec] = False
                raise RuntimeError("transient timeout on cancer_types")
            return {
                "result": Section(
                    name=sec,
                    claims=[
                        Claim(
                            text=f"Verified finding for {sec}.",
                            citations=[Citation(source="pubmed", id="111")],
                        )
                    ],
                ),
                "evidence": {"pubmed:111": f"Evidence supporting {sec}."},
            }

    llm = ScriptedChatModel(
        replies=[
            _verdict_call(
                [
                    {"claim_key": "biology:0", "supported": True, "reason": "ok"},
                    {"claim_key": "cancer_types:0", "supported": True, "reason": "ok"},
                ]
            )
        ]
    )
    db_path = tmp_path / "checkpoints.db"
    cfg = {"configurable": {"thread_id": "resume-thread-1"}}

    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        graph = build_report_graph(
            llm,
            _make_tools(),
            checkpointer=checkpointer,
            use_planner=False,
            section_graph=FlakySectionSubgraph(),
        )

        # First attempt crashes during section 2 (cancer_types), after section 1 (biology) saved.
        with pytest.raises(RuntimeError, match="transient timeout"):
            await graph.ainvoke(
                initial_report_state("KRAS", sections=["biology", "cancer_types"]),
                config=cfg,
            )
        assert called_sections == ["biology", "cancer_types"]

        # Resume with input=None on the same thread_id: biology is NOT re-run!
        state = await graph.ainvoke(None, config=cfg)

    assert called_sections == ["biology", "cancer_types", "cancer_types"]
    report = parse_report(state)
    assert report.status == "complete"
    assert [s.name for s in report.sections] == ["biology", "cancer_types"]


async def test_human_in_the_loop_interrupt_and_resume(tmp_path):
    llm = ScriptedChatModel(
        replies=[
            tool_call("fetch_abstracts", {"pmids": ["111"]}, "c1"),
            AIMessage(content="done"),
            draft_call(
                [
                    {
                        "text": "KRAS is an oncogenic GTPase.",
                        "citations": [{"source": "pubmed", "id": "111"}],
                    },
                    {
                        "text": "Unverified speculative claim.",
                        "citations": [{"source": "pubmed", "id": "111"}],
                    },
                    {
                        "text": "Claim human will reject.",
                        "citations": [{"source": "pubmed", "id": "111"}],
                    },
                ]
            ),
            _verdict_call(
                [
                    {"claim_key": "biology:0", "supported": True, "reason": "ok"},
                    {"claim_key": "biology:1", "supported": False, "reason": "weak"},
                    {"claim_key": "biology:2", "supported": False, "reason": "wrong"},
                ]
            ),
        ]
    )
    db_path = tmp_path / "hitl.db"
    cfg = {"configurable": {"thread_id": "hitl-1"}}

    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        graph = build_report_graph(
            llm,
            _make_tools(),
            checkpointer=checkpointer,
            use_planner=False,
            human_in_the_loop=True,
        )

        # Runs up to human_review and pauses via interrupt().
        paused = await graph.ainvoke(
            initial_report_state("KRAS", sections=["biology"]),
            config=cfg,
        )
        assert "__interrupt__" in paused
        payload = paused["__interrupt__"][0].value
        assert [c["claim_key"] for c in payload["claims_needing_review"]] == [
            "biology:1",
            "biology:2",
        ]

        # Human approves biology:1 and rejects biology:2.
        resumed = await graph.ainvoke(
            Command(
                resume={
                    "decisions": [
                        {"claim_key": "biology:1", "action": "approve"},
                        {"claim_key": "biology:2", "action": "reject"},
                    ]
                }
            ),
            config=cfg,
        )

    report = parse_report(resumed)
    assert report.status == "complete"
    assert [c.text for c in report.sections[0].claims] == [
        "KRAS is an oncogenic GTPase.",
        "Unverified speculative claim.",
    ]
    assert all(c.status == "supported" for c in report.sections[0].claims)
