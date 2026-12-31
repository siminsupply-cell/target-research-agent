"""Entry points for researching a single section or a full target report."""

import os
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from .llm import make_llm
from .mcp_tools import mcp_tools, open_targets_server_params, pubmed_server_params
from .models import Report, Section, SectionName
from .report_graph import build_report_graph, initial_report_state, parse_report
from .section_graph import build_section_graph
from .tracing import TrajectoryCallbackHandler, TrajectoryStore


def _default_checkpoint_path() -> Path:
    if env_path := os.environ.get("CHECKPOINT_DB"):
        return Path(env_path)
    return Path(os.environ.get("CACHE_DIR", ".cache")) / "checkpoints.db"


async def research_section(
    target: str,
    section: SectionName = "biology",
    llm_prefix: str = "LLM",
    *,
    store: TrajectoryStore | None = None,
    run_id: str | None = None,
) -> Section:
    load_dotenv()
    llm = make_llm(llm_prefix)
    store_cm = nullcontext(store) if store is not None else TrajectoryStore()
    with store_cm as active_store:
        tracer = TrajectoryCallbackHandler(active_store, run_id=run_id)
        async with mcp_tools(pubmed_server_params(), open_targets_server_params()) as tools:
            graph = build_section_graph(llm, tools)
            state = await graph.ainvoke(
                {"target": target, "section": section, "messages": [], "turns": 0},
                config={"callbacks": [tracer]},
            )
            return state["result"]


async def research_target(
    target: str,
    *,
    sections: list[SectionName] | None = None,
    llm_prefix: str = "LLM",
    use_planner: bool = True,
    human_in_the_loop: bool = False,
    thread_id: str | None = None,
    resume_value: Any | None = None,
    checkpoint_db: str | Path | None = None,
    store: TrajectoryStore | None = None,
    run_id: str | None = None,
) -> Report:
    """Run (or resume) the full multi-section report graph with SQLite checkpointing."""
    load_dotenv()
    llm = make_llm(llm_prefix)
    ckpt_path = Path(checkpoint_db) if checkpoint_db else _default_checkpoint_path()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tid = thread_id or uuid.uuid4().hex

    store_cm = nullcontext(store) if store is not None else TrajectoryStore()
    with store_cm as active_store:
        tracer = TrajectoryCallbackHandler(active_store, run_id=run_id or tid)
        async with (
            AsyncSqliteSaver.from_conn_string(str(ckpt_path)) as checkpointer,
            mcp_tools(pubmed_server_params(), open_targets_server_params()) as tools,
        ):
            graph = build_report_graph(
                llm,
                tools,
                checkpointer=checkpointer,
                use_planner=use_planner,
                human_in_the_loop=human_in_the_loop,
            )
            config = {"configurable": {"thread_id": tid}, "callbacks": [tracer]}

            if resume_value is not None:
                graph_input: Any = Command(resume=resume_value)
            else:
                existing = await graph.aget_state(config)
                # If a prior run on this thread_id crashed mid-way, pass None to resume.
                graph_input = (
                    None
                    if existing.next
                    else initial_report_state(target, sections=sections)
                )

            state = await graph.ainvoke(graph_input, config=config)
            return parse_report(state)


async def resume_human_review(
    thread_id: str,
    decisions: list[dict[str, str]],
    *,
    llm_prefix: str = "LLM",
    checkpoint_db: str | Path | None = None,
    store: TrajectoryStore | None = None,
    run_id: str | None = None,
) -> Report:
    """Resume a report run paused at human_review without restarting MCP servers."""
    load_dotenv()
    llm = make_llm(llm_prefix)
    ckpt_path = Path(checkpoint_db) if checkpoint_db else _default_checkpoint_path()
    store_cm = nullcontext(store) if store is not None else TrajectoryStore()
    with store_cm as active_store:
        tracer = TrajectoryCallbackHandler(active_store, run_id=run_id or thread_id)
        async with AsyncSqliteSaver.from_conn_string(str(ckpt_path)) as checkpointer:
            graph = build_report_graph(
                llm,
                [],
                checkpointer=checkpointer,
                human_in_the_loop=True,
            )
            config = {"configurable": {"thread_id": thread_id}, "callbacks": [tracer]}
            state = await graph.ainvoke(
                Command(resume={"decisions": decisions}), config=config
            )
            return parse_report(state)
