"""Async evaluation runner and CLI for gold dataset benchmarking and A/B comparisons."""

import argparse
import asyncio
import os
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

from dotenv import load_dotenv

from ..agent.llm import make_llm
from ..agent.models import Report, SectionName
from ..agent.run import research_target
from ..agent.tracing import TrajectoryStore
from .judge import evaluate_with_judge, extract_evidence_from_spans
from .metrics import (
    aggregate_summary,
    format_comparison_markdown,
    format_markdown_report,
    load_dataset,
    score_case,
)
from .models import CaseResult, EvalCase, EvalCategory, EvalRunReport


def _default_dataset_path() -> Path:
    return Path(__file__).resolve().parents[3] / "eval" / "datasets" / "gold_targets.jsonl"


def _default_results_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "eval" / "results"


def _select_judge_prefix(explicit_prefix: str | None) -> str:
    if explicit_prefix:
        return explicit_prefix
    if os.environ.get("JUDGE_LLM_API_KEY"):
        return "JUDGE_LLM"
    if os.environ.get("COMPARE_LLM_API_KEY"):
        return "COMPARE_LLM"
    return "LLM"


async def run_evaluation(
    cases: list[EvalCase],
    *,
    dataset_path: str | Path,
    experiment_name: str,
    sections: list[SectionName] | None = None,
    use_planner: bool = True,
    llm_prefix: str = "LLM",
    use_judge: bool = False,
    judge_prefix: str | None = None,
    results_dir: str | Path | None = None,
    runner=research_target,
    judge_llm: Any | None = None,
) -> EvalRunReport:
    """Execute an evaluation suite over `cases` and return a structured EvalRunReport."""
    load_dotenv()
    out_dir = Path(results_dir) if results_dir else _default_results_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    traj_db = out_dir / f"{experiment_name}_trajectory.db"
    ckpt_db = out_dir / f"{experiment_name}_checkpoints.db"

    active_judge_llm = judge_llm
    resolved_judge_prefix: str | None = None
    if use_judge and active_judge_llm is None:
        resolved_judge_prefix = _select_judge_prefix(judge_prefix)
        active_judge_llm = make_llm(resolved_judge_prefix)

    results: list[CaseResult] = []
    with TrajectoryStore(traj_db) as store:
        for case in cases:
            run_id = f"{experiment_name}-{case.id}-{uuid.uuid4().hex[:6]}"
            report: Report | None = None
            err: str | None = None
            try:
                report = await runner(
                    case.target,
                    sections=sections,
                    llm_prefix=llm_prefix,
                    use_planner=use_planner,
                    human_in_the_loop=False,
                    thread_id=run_id,
                    checkpoint_db=ckpt_db,
                    store=store,
                    run_id=run_id,
                )
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"

            spans = store.get_run(run_id)
            judge_eval = None
            if use_judge and active_judge_llm is not None and report is not None:
                evidence = extract_evidence_from_spans(spans)
                judge_eval = await evaluate_with_judge(
                    active_judge_llm, case, report, evidence=evidence
                )

            results.append(
                score_case(
                    case,
                    report,
                    spans,
                    run_id=run_id,
                    judge=judge_eval,
                    error=err,
                )
            )

    summary = aggregate_summary(results)
    return EvalRunReport(
        experiment_name=experiment_name,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        dataset_path=str(dataset_path),
        config={
            "sections": list(sections) if sections else "all",
            "use_planner": use_planner,
            "llm_prefix": llm_prefix,
            "use_judge": use_judge,
            "judge_prefix": resolved_judge_prefix,
        },
        summary=summary,
        cases=results,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="target-research-eval")
    parser.add_argument(
        "--dataset",
        default=str(_default_dataset_path()),
        help="Path to JSONL evaluation dataset (default: eval/datasets/gold_targets.jsonl)",
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        help="Run only specific case IDs (e.g. --ids kras-g12c neg-fake-gene)",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=get_args(EvalCategory),
        help="Filter cases by category",
    )
    parser.add_argument(
        "--sections",
        nargs="+",
        choices=get_args(SectionName),
        help="Limit each valid case to specific sections (fast smoke evaluation)",
    )
    parser.add_argument(
        "--no-planner",
        action="store_true",
        help="Disable LLM planner (for with-planner vs without-planner ablation)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Use COMPARE_LLM_* env vars instead of LLM_*",
    )
    parser.add_argument(
        "--llm-prefix",
        help="Explicit env prefix for the agent LLM (overrides --compare)",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Run optional LLM-as-a-Judge scoring and anti-hallucination trap checks",
    )
    parser.add_argument(
        "--judge-prefix",
        help="Env prefix for the judge LLM (default: JUDGE_LLM -> COMPARE_LLM -> LLM)",
    )
    parser.add_argument(
        "--name",
        help="Experiment name used for saved report files (default: timestamped name)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(_default_results_dir()),
        help="Directory to write JSON and Markdown evaluation reports",
    )
    parser.add_argument(
        "--compare-reports",
        nargs=2,
        metavar=("REPORT_A", "REPORT_B"),
        help="Compare two previously saved JSON eval reports and print a Markdown diff table",
    )
    args = parser.parse_args(argv)

    if args.compare_reports:
        rep_a = EvalRunReport.model_validate_json(Path(args.compare_reports[0]).read_text("utf-8"))
        rep_b = EvalRunReport.model_validate_json(Path(args.compare_reports[1]).read_text("utf-8"))
        print(format_comparison_markdown(rep_a, rep_b))
        return

    cases = load_dataset(args.dataset)
    if args.ids:
        wanted = set(args.ids)
        cases = [c for c in cases if c.id in wanted]
    if args.categories:
        wanted_cats = set(args.categories)
        cases = [c for c in cases if c.category in wanted_cats]
    if not cases:
        print("No evaluation cases matched the provided filters.", file=sys.stderr)
        raise SystemExit(1)

    llm_prefix = args.llm_prefix or ("COMPARE_LLM" if args.compare else "LLM")
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    exp_name = args.name or f"eval-{llm_prefix.lower()}-{stamp}"

    report = asyncio.run(
        run_evaluation(
            cases,
            dataset_path=args.dataset,
            experiment_name=exp_name,
            sections=args.sections,
            use_planner=not args.no_planner,
            llm_prefix=llm_prefix,
            use_judge=args.judge,
            judge_prefix=args.judge_prefix,
            results_dir=args.output_dir,
        )
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{exp_name}.json"
    md_path = out_dir / f"{exp_name}.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_text = format_markdown_report(report)
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Saved JSON report: {json_path}", file=sys.stderr)
    print(f"Saved Markdown report: {md_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
