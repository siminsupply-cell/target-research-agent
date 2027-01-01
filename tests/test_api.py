import asyncio
import json

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from target_research_agent.agent.report_graph import build_report_graph, initial_report_state
from target_research_agent.agent.tracing import TrajectoryCallbackHandler, TrajectoryStore
from target_research_agent.api.app import create_app

from .fake_llm import ScriptedChatModel, draft_call, tool_call

pytestmark = pytest.mark.anyio


def _tools():
    def resolve_target(query: str, max_results: int = 5) -> str:
        return json.dumps(
            {
                "query": query,
                "total": 1,
                "hits": [
                    {
                        "ensembl_id": "ENSG00000133703",
                        "symbol": "KRAS",
                        "name": "KRAS proto-oncogene, GTPase",
                    }
                ],
            }
        )

    def fetch_abstracts(pmids: list[str]) -> str:
        return json.dumps(
            {"result": [{"pmid": p, "title": "KRAS", "abstract": "KRAS is a GTPase."} for p in pmids]}
        )

    return [
        StructuredTool.from_function(resolve_target, name="resolve_target", description="resolve"),
        StructuredTool.from_function(fetch_abstracts, name="fetch_abstracts", description="fetch"),
    ]


async def test_api_serves_ui_and_distilled_run(tmp_path):
    db_path = tmp_path / "traj.db"
    llm = ScriptedChatModel(
        replies=[
            tool_call("fetch_abstracts", {"pmids": ["111"]}, "c1"),
            AIMessage(content="done"),
            draft_call(
                [
                    {
                        "text": "KRAS is a GTPase.",
                        "citations": [{"source": "pubmed", "id": "111"}],
                    }
                ]
            ),
            tool_call(
                "CitationCheckResult",
                {"verdicts": [{"claim_key": "biology:0", "supported": True, "reason": "ok"}]},
                "chk-1",
            ),
        ]
    )
    graph = build_report_graph(llm, _tools(), use_planner=False)
    with TrajectoryStore(db_path) as store:
        tracer = TrajectoryCallbackHandler(store, run_id="demo-run")
        await graph.ainvoke(
            initial_report_state("KRAS", sections=["biology"]),
            config={"callbacks": [tracer]},
        )

    app = create_app(trajectory_db=db_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        index_res = await client.get("/")
        assert index_res.status_code == 200
        assert "Target Research" in index_res.text

        runs_res = await client.get("/api/runs")
        assert runs_res.status_code == 200
        runs = runs_res.json()["runs"]
        assert len(runs) == 1
        assert runs[0]["run_id"] == "demo-run"
        assert runs[0]["target"] == "KRAS"
        assert runs[0]["status"] == "complete"

        detail_res = await client.get("/api/runs/demo-run")
        assert detail_res.status_code == 200
        detail = detail_res.json()
        assert detail["status"] == "complete"
        assert [s["name"] for s in detail["steps"]] == [
            "input_guardrail",
            "prefetch",
            "planner",
            "biology",
            "assemble_report",
            "output_guardrail",
        ]
        bio_step = detail["steps"][3]
        assert len(bio_step["tools"]) == 1
        assert bio_step["tools"][0]["name"] == "fetch_abstracts"
        assert detail["report"]["sections"][0]["claims"][0]["text"] == "KRAS is a GTPase."


async def test_api_start_run_triggers_background_job(tmp_path):
    called = asyncio.Event()

    async def fake_runner(
        target, *, sections, use_planner, human_in_the_loop, thread_id, checkpoint_db, store, run_id
    ):
        assert human_in_the_loop is True
        called.set()

    app = create_app(trajectory_db=tmp_path / "traj.db", runner=fake_runner)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        res = await client.post("/api/runs", json={"target": "KRAS", "sections": ["biology"]})
        assert res.status_code == 200
        run_id = res.json()["run_id"]
        await asyncio.wait_for(called.wait(), timeout=2.0)

        detail = await client.get(f"/api/runs/{run_id}")
        assert detail.status_code == 200
        assert detail.json()["target"] == "KRAS"


async def test_api_hitl_pause_and_review_resume(tmp_path):
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    from langgraph.types import Command

    traj_db = tmp_path / "traj.db"
    ckpt_db = tmp_path / "ckpt.db"

    llm = ScriptedChatModel(
        replies=[
            tool_call("fetch_abstracts", {"pmids": ["111"]}, "c1"),
            AIMessage(content="done"),
            draft_call(
                [
                    {
                        "text": "KRAS is a GTPase.",
                        "citations": [{"source": "pubmed", "id": "111"}],
                    },
                    {
                        "text": "KRAS cures baldness.",
                        "citations": [{"source": "pubmed", "id": "111"}],
                    },
                ]
            ),
            tool_call(
                "CitationCheckResult",
                {
                    "verdicts": [
                        {"claim_key": "biology:0", "supported": True, "reason": "Matches."},
                        {
                            "claim_key": "biology:1",
                            "supported": False,
                            "reason": "Abstract does not mention baldness.",
                        },
                    ]
                },
                "chk-1",
            ),
        ]
    )

    with TrajectoryStore(traj_db) as store:
        tracer = TrajectoryCallbackHandler(store, run_id="hitl-api")
        async with AsyncSqliteSaver.from_conn_string(str(ckpt_db)) as checkpointer:
            graph = build_report_graph(
                llm, _tools(), checkpointer=checkpointer, use_planner=False, human_in_the_loop=True
            )
            await graph.ainvoke(
                initial_report_state("KRAS", sections=["biology"]),
                config={"configurable": {"thread_id": "hitl-api"}, "callbacks": [tracer]},
            )

    async def fake_resumer(thread_id, decisions, *, checkpoint_db, store, run_id):
        tracer = TrajectoryCallbackHandler(store, run_id=run_id)
        async with AsyncSqliteSaver.from_conn_string(str(checkpoint_db)) as checkpointer:
            graph = build_report_graph(
                ScriptedChatModel(replies=[]), [], checkpointer=checkpointer, human_in_the_loop=True
            )
            await graph.ainvoke(
                Command(resume={"decisions": decisions}),
                config={"configurable": {"thread_id": thread_id}, "callbacks": [tracer]},
            )

    app = create_app(trajectory_db=traj_db, checkpoint_db=ckpt_db, resumer=fake_resumer)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        paused = (await client.get("/api/runs/hitl-api")).json()
        assert paused["status"] == "awaiting_review"
        assert len(paused["pending_review"]) == 1
        assert paused["pending_review"][0]["claim_key"] == "biology:1"
        assert paused["pending_review"][0]["review_reason"] == "Abstract does not mention baldness."
        assert paused["steps"][-1]["name"] == "human_review"
        assert paused["steps"][-1]["status"] == "awaiting_review"

        resumed_res = await client.post(
            "/api/runs/hitl-api/review",
            json={"decisions": [{"claim_key": "biology:1", "action": "reject"}]},
        )
        assert resumed_res.status_code == 200
        resumed = resumed_res.json()
        assert resumed["status"] == "complete"
        assert resumed["pending_review"] is None
        assert [c["text"] for c in resumed["report"]["sections"][0]["claims"]] == [
            "KRAS is a GTPase."
        ]
        hr_steps = [s for s in resumed["steps"] if s["name"] == "human_review"]
        assert len(hr_steps) == 1
        assert hr_steps[0]["status"] == "done"
        assert "剔除 1 条" in hr_steps[0]["summary"]
