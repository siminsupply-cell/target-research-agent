import argparse
import asyncio
import sys
import uuid
from typing import get_args

from .agent.models import SectionName


def main() -> None:
    parser = argparse.ArgumentParser(prog="target-research-agent")
    parser.add_argument("target", nargs="?", help="Cancer drug target, e.g. 'KRAS G12C'")
    parser.add_argument(
        "--section",
        choices=get_args(SectionName),
        help="Run only a single section subgraph (fast smoke mode)",
    )
    parser.add_argument(
        "--sections",
        nargs="+",
        choices=get_args(SectionName),
        help="Run the full report graph for specific sections (default: all 6 sections)",
    )
    parser.add_argument(
        "--no-planner",
        action="store_true",
        help="Skip the LLM planner and use default section scopes",
    )
    parser.add_argument(
        "--thread-id",
        help="Checkpoint thread ID (reuse the same ID to resume after an error)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Use the COMPARE_LLM_* env vars instead of LLM_*",
    )
    parser.add_argument(
        "--show-trace",
        action="store_true",
        help="Print the recorded trajectory tree to stderr after finishing",
    )
    parser.add_argument(
        "--list-runs",
        action="store_true",
        help="List recorded runs in the trajectory SQLite database and exit",
    )
    parser.add_argument(
        "--trace",
        metavar="RUN_ID",
        help="Print the recorded trajectory tree for a past run ID and exit",
    )
    args = parser.parse_args()

    from .agent.tracing import TrajectoryStore, format_trajectory

    if args.list_runs:
        with TrajectoryStore() as store:
            runs = store.list_runs()
        if not runs:
            print("No runs recorded yet.")
            return
        for r in runs:
            dur = (
                f"{r['ended_at'] - r['started_at']:.2f}s"
                if r["ended_at"] is not None
                else "incomplete"
            )
            print(
                f"{r['run_id']}  spans={r['span_count']}  "
                f"tokens={r['tokens_in']}/{r['tokens_out']}  "
                f"errors={r['error_count']}  dur={dur}"
            )
        return

    if args.trace:
        with TrajectoryStore() as store:
            spans = store.get_run(args.trace)
        print(format_trajectory(spans))
        return

    if not args.target:
        parser.error("target is required unless --list-runs or --trace is specified")

    from .agent.run import research_section, research_target

    prefix = "COMPARE_LLM" if args.compare else "LLM"
    run_id = args.thread_id or uuid.uuid4().hex

    with TrajectoryStore() as store:
        if args.section:
            result = asyncio.run(
                research_section(
                    args.target,
                    section=args.section,
                    llm_prefix=prefix,
                    store=store,
                    run_id=run_id,
                )
            )
        else:
            result = asyncio.run(
                research_target(
                    args.target,
                    sections=args.sections,
                    llm_prefix=prefix,
                    use_planner=not args.no_planner,
                    thread_id=run_id,
                    store=store,
                    run_id=run_id,
                )
            )
        print(result.model_dump_json(indent=2))
        if args.show_trace:
            print("\n" + format_trajectory(store.get_run(run_id)), file=sys.stderr)
        else:
            print(f"\nRun ID: {run_id} (inspect with --trace {run_id})", file=sys.stderr)
