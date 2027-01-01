import asyncio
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
    build_section_prefetch,
    initial_report_state,
    parse_report,
)
from target_research_agent.agent.tracing import TrajectoryCallbackHandler, TrajectoryStore

from .fake_llm import RoutedChatModel, ScriptedChatModel, draft_call, tool_call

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
    llm = RoutedChatModel(
        queues={
            "planner": [
                _plan_call(
                    [
                        {"section": "biology", "focus": "Focus on KRAS GTPase cycling."},
                        {
                            "section": "cancer_types",
                            "focus": "Focus on NSCLC and PDAC prevalence.",
                        },
                    ]
                )
            ],
            "biology": [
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
            ],
            "cancer_types": [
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
            ],
            "verifier": [
                _verdict_call(
                    [
                        {
                            "claim_key": "biology:0",
                            "supported": True,
                            "reason": "Matches abstract.",
                        },
                        {
                            "claim_key": "cancer_types:0",
                            "supported": True,
                            "reason": "Matches abstract.",
                        },
                    ]
                )
            ],
        }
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

    # Guardrail spans, prefetch node, and nested tool/llm spans recorded.
    guardrail_names = [s.name for s in spans if s.kind == "guardrail"]
    assert guardrail_names == ["input_guardrail", "output_guardrail"]
    node_names = [s.name for s in spans if s.kind == "node"]
    assert "prefetch" in node_names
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


async def test_output_guardrail_verifies_chembl_and_clinicaltrials_evidence():
    def get_target_drugs(target_chembl_id: str) -> str:
        return json.dumps(
            {
                "target_chembl_id": target_chembl_id,
                "total_count": 1,
                "drugs": [
                    {
                        "molecule_chembl_id": "CHEMBL4297436",
                        "pref_name": "SOTORASIB",
                        "max_phase": 4,
                    }
                ],
            }
        )

    def search_clinical_trials(query: str) -> str:
        return json.dumps(
            {
                "query": query,
                "total_count": 1,
                "studies": [
                    {
                        "nct_id": "NCT04303780",
                        "title": "CodeBreaK 200",
                        "phases": ["PHASE3"],
                    }
                ],
            }
        )

    tools = [
        *_make_tools(),
        StructuredTool.from_function(
            get_target_drugs, name="get_target_drugs", description="ChEMBL drugs"
        ),
        StructuredTool.from_function(
            search_clinical_trials,
            name="search_clinical_trials",
            description="ClinicalTrials.gov search",
        ),
    ]
    llm = ScriptedChatModel(
        replies=[
            tool_call("get_target_drugs", {"target_chembl_id": "CHEMBL2189121"}, "c1"),
            tool_call("search_clinical_trials", {"query": "KRAS G12C"}, "c2"),
            AIMessage(content="done"),
            draft_call(
                [
                    {
                        "text": "Sotorasib is approved for KRAS G12C.",
                        "citations": [{"source": "chembl", "id": "CHEMBL4297436"}],
                    },
                    {
                        "text": "CodeBreaK 200 evaluates sotorasib in Phase 3.",
                        "citations": [{"source": "clinicaltrials", "id": "NCT04303780"}],
                    },
                ]
            ),
            _verdict_call(
                [
                    {"claim_key": "approved_drugs:0", "supported": True, "reason": "Matches ChEMBL."},
                    {
                        "claim_key": "approved_drugs:1",
                        "supported": True,
                        "reason": "Matches ClinicalTrials.gov.",
                    },
                ]
            ),
        ]
    )
    graph = build_report_graph(llm, tools, use_planner=False)
    state = await graph.ainvoke(initial_report_state("KRAS", sections=["approved_drugs"]))
    report = parse_report(state)

    assert report.status == "complete"
    assert all(c.status == "supported" for c in report.sections[0].claims)


async def test_shared_prefetch_feeds_sections_without_refetching_and_runs_parallel():
    call_counts = {
        "get_target_profile": 0,
        "get_target_diseases": 0,
        "search_chembl_targets": 0,
        "get_target_drugs": 0,
        "search_clinical_trials": 0,
    }

    def get_target_profile(ensembl_id: str) -> str:
        call_counts["get_target_profile"] += 1
        return json.dumps(
            {
                "ensembl_id": ensembl_id,
                "symbol": "KRAS",
                "function_descriptions": ["KRAS is a small GTPase."],
                "tractability": {"SM": ["Approved Drug"]},
                "safety_liabilities": [],
            }
        )

    def get_target_diseases(ensembl_id: str, max_results: int = 20) -> str:
        call_counts["get_target_diseases"] += 1
        return json.dumps(
            {
                "ensembl_id": ensembl_id,
                "symbol": "KRAS",
                "total_count": 1,
                "diseases": [{"disease_id": "EFO_0003060", "disease_name": "NSCLC", "score": 0.9}],
            }
        )

    def search_chembl_targets(query: str, max_results: int = 5) -> str:
        call_counts["search_chembl_targets"] += 1
        return json.dumps(
            {
                "query": query,
                "total": 1,
                "targets": [{"target_chembl_id": "CHEMBL2189121", "pref_name": "GTPase KRas"}],
            }
        )

    def get_target_drugs(target_chembl_id: str, max_results: int = 25) -> str:
        call_counts["get_target_drugs"] += 1
        return json.dumps(
            {
                "target_chembl_id": target_chembl_id,
                "total_count": 1,
                "drugs": [
                    {
                        "molecule_chembl_id": "CHEMBL4297436",
                        "pref_name": "SOTORASIB",
                        "max_phase": 4,
                        "first_approval": 2021,
                    }
                ],
            }
        )

    def search_clinical_trials(query: str, max_results: int = 15) -> str:
        call_counts["search_clinical_trials"] += 1
        return json.dumps(
            {
                "query": query,
                "total_count": 1,
                "studies": [
                    {
                        "nct_id": "NCT04303780",
                        "title": "CodeBreaK 200",
                        "phases": ["PHASE3"],
                        "status": "ACTIVE_NOT_RECRUITING",
                    }
                ],
            }
        )

    tools = [
        *_make_tools(),
        StructuredTool.from_function(get_target_profile, name="get_target_profile", description="p"),
        StructuredTool.from_function(get_target_diseases, name="get_target_diseases", description="d"),
        StructuredTool.from_function(
            search_chembl_targets, name="search_chembl_targets", description="st"
        ),
        StructuredTool.from_function(get_target_drugs, name="get_target_drugs", description="td"),
        StructuredTool.from_function(
            search_clinical_trials, name="search_clinical_trials", description="ct"
        ),
    ]

    # Sections cite prefetched Open Targets / ChEMBL / ClinicalTrials IDs directly with 0 extra tool calls!
    llm = RoutedChatModel(
        queues={
            "biology": [
                AIMessage(content="Prefetched profile is sufficient."),
                draft_call(
                    [
                        {
                            "text": "KRAS is a small GTPase.",
                            "citations": [{"source": "open_targets", "id": "ENSG00000133703"}],
                        }
                    ]
                ),
            ],
            "approved_drugs": [
                AIMessage(content="Prefetched ChEMBL & Phase 3 trial are sufficient."),
                draft_call(
                    [
                        {
                            "text": "Sotorasib was approved in 2021.",
                            "citations": [
                                {"source": "chembl", "id": "CHEMBL4297436"},
                                {"source": "clinicaltrials", "id": "NCT04303780"},
                            ],
                        }
                    ]
                ),
            ],
            "verifier": [
                _verdict_call(
                    [
                        {"claim_key": "biology:0", "supported": True, "reason": "Matches profile."},
                        {
                            "claim_key": "approved_drugs:0",
                            "supported": True,
                            "reason": "Matches ChEMBL and ClinicalTrials.",
                        },
                    ]
                )
            ],
        }
    )

    graph = build_report_graph(llm, tools, use_planner=False)
    state = await graph.ainvoke(
        initial_report_state("KRAS", sections=["biology", "approved_drugs"])
    )
    report = parse_report(state)

    # Every prefetched baseline tool was invoked exactly once.
    assert all(cnt == 1 for cnt in call_counts.values())
    assert report.status == "complete"
    assert [s.name for s in report.sections] == ["biology", "approved_drugs"]
    assert all(c.status == "supported" for s in report.sections for c in s.claims)


async def test_parallel_sections_run_concurrently_and_preserve_plan_order():
    in_flight = 0
    max_in_flight = 0
    both_started = asyncio.Event()

    class ConcurrentSectionSubgraph:
        async def ainvoke(self, sub_input: dict[str, Any]) -> dict[str, Any]:
            nonlocal in_flight, max_in_flight
            sec = sub_input["section"]
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            if in_flight >= 2:
                both_started.set()
            # Ensure biology finishes AFTER cancer_types to test canonical ordering.
            if sec == "biology":
                await asyncio.wait_for(both_started.wait(), timeout=2.0)
                await asyncio.sleep(0.05)
            else:
                await asyncio.wait_for(both_started.wait(), timeout=2.0)
            in_flight -= 1
            return {
                "result": Section(
                    name=sec,
                    claims=[
                        Claim(
                            text=f"Finding for {sec}.",
                            citations=[Citation(source="pubmed", id="111")],
                        )
                    ],
                ),
                "evidence": {"pubmed:111": f"Evidence for {sec}."},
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
    graph = build_report_graph(
        llm,
        _make_tools(),
        use_planner=False,
        section_graph=ConcurrentSectionSubgraph(),
    )
    state = await graph.ainvoke(
        initial_report_state("KRAS", sections=["biology", "cancer_types"])
    )
    report = parse_report(state)

    assert max_in_flight == 2
    assert [s.name for s in report.sections] == ["biology", "cancer_types"]


def test_build_section_prefetch_slices_only_relevant_data():
    prefetched = {
        "profile": {
            "ensembl_id": "ENSG00000133703",
            "symbol": "KRAS",
            "function_descriptions": ["GTPase"],
            "tractability": {"SM": ["Approved Drug"]},
            "safety_liabilities": [{"event": "hepatotoxicity", "literature": "31658955"}],
        },
        "diseases": {
            "ensembl_id": "ENSG00000133703",
            "total_count": 1,
            "diseases": [{"disease_id": "EFO_0003060", "disease_name": "NSCLC"}],
        },
        "chembl_drugs": {
            "target_chembl_id": "CHEMBL2189121",
            "total_count": 2,
            "drugs": [
                {"molecule_chembl_id": "CHEMBL4297436", "pref_name": "SOTORASIB", "max_phase": 4},
                {"molecule_chembl_id": "CHEMBL5000001", "pref_name": "PHASE2", "max_phase": 2},
            ],
        },
    }
    bio_ctx, bio_ids = build_section_prefetch("biology", prefetched)
    assert bio_ctx and "GTPase" in bio_ctx and "hepatotoxicity" not in bio_ctx
    assert bio_ids == {"open_targets": ["ENSG00000133703"]}

    app_ctx, app_ids = build_section_prefetch("approved_drugs", prefetched)
    assert app_ctx and "SOTORASIB" in app_ctx and "PHASE2" not in app_ctx
    assert app_ids == {"chembl": ["CHEMBL2189121", "CHEMBL4297436"]}

    risk_ctx, risk_ids = build_section_prefetch("risks", prefetched)
    assert risk_ctx and "hepatotoxicity" in risk_ctx
    assert "31658955" in risk_ids["pubmed"]


async def test_cross_section_deduplication_drops_redundant_claims_respecting_min_floor():
    def _sec(name: str, count: int) -> Section:
        return Section(
            name=name,
            claims=[
                Claim(
                    text=f"{name} finding {i}",
                    citations=[Citation(source="pubmed", id="111")],
                )
                for i in range(count)
            ],
        )

    class FixedSubgraph:
        async def ainvoke(self, sub_input: dict[str, Any]) -> dict[str, Any]:
            sec = sub_input["section"]
            return {
                "result": _sec(sec, 4 if sec == "risks" else 3),
                "evidence": {"pubmed:111": "Evidence supporting findings."},
            }

    llm = ScriptedChatModel(
        replies=[
            # DeduplicationPlan asks to drop 2 claims in risks (4 -> min floor 3, so only 1 dropped!)
            # and 1 claim in resistance (already at 3 -> protected, 0 dropped).
            tool_call(
                "DeduplicationPlan",
                {
                    "drop_keys": ["risks:2", "risks:3", "resistance:0"],
                    "rationale": "Removed duplicate resistance claim from risks.",
                },
                "dedup-1",
            ),
            _verdict_call(
                [
                    {"claim_key": "resistance:0", "supported": True, "reason": "ok"},
                    {"claim_key": "resistance:1", "supported": True, "reason": "ok"},
                    {"claim_key": "resistance:2", "supported": True, "reason": "ok"},
                    {"claim_key": "risks:0", "supported": True, "reason": "ok"},
                    {"claim_key": "risks:1", "supported": True, "reason": "ok"},
                    {"claim_key": "risks:2", "supported": True, "reason": "ok"},
                ]
            ),
        ]
    )
    graph = build_report_graph(
        llm,
        _make_tools(),
        use_planner=False,
        deduplicate=True,
        section_graph=FixedSubgraph(),
    )
    state = await graph.ainvoke(
        initial_report_state("KRAS", sections=["resistance", "risks"])
    )
    report = parse_report(state)

    assert len(report.sections[0].claims) == 3  # resistance protected at floor=3
    assert len(report.sections[1].claims) == 3  # risks dropped risks:2, kept risks:3 to honor floor=3
    assert [c.text for c in report.sections[1].claims] == [
        "risks finding 0",
        "risks finding 1",
        "risks finding 3",
    ]
