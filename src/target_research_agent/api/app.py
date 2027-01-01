"""FastAPI backend serving the report & trajectory viewer UI."""

import asyncio
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..agent.models import ALL_SECTIONS, SectionName
from ..agent.run import research_target, resume_human_review
from ..agent.tracing import Span, TrajectoryStore

SECTION_LABELS: dict[str, str] = {
    "biology": "生物学机制",
    "cancer_types": "相关癌种",
    "approved_drugs": "已获批药物",
    "pipeline": "在研管线",
    "resistance": "耐药机制",
    "risks": "风险评估",
}


class StartRunRequest(BaseModel):
    target: str = Field(min_length=1, max_length=200)
    sections: list[SectionName] | None = None
    use_planner: bool = True
    human_in_the_loop: bool = True


class ReviewDecision(BaseModel):
    claim_key: str
    action: Literal["approve", "reject", "keep"]


class SubmitReviewRequest(BaseModel):
    decisions: list[ReviewDecision]


def _web_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "web"


def _duration(span: Span) -> float | None:
    if span.ended_at is None:
        return None
    return round(max(0.0, span.ended_at - span.started_at), 2)


def _format_tool_args(args: Any) -> str:
    if not isinstance(args, dict):
        text = str(args or "").strip()
        return text[:100] + ("…" if len(text) > 100 else "")
    parts = []
    for k, v in args.items():
        if isinstance(v, list):
            parts.append(f"{k}=[{len(v)} items]")
        else:
            s = str(v)
            if len(s) > 60:
                s = s[:60] + "…"
            parts.append(f"{k}={s}")
    return ", ".join(parts)


def _extract_target_from_spans(spans: list[Span]) -> str:
    for s in spans:
        if (
            isinstance(s.output, dict)
            and isinstance(s.output.get("report"), dict)
            and (t := s.output["report"].get("target"))
        ):
            return str(t)
        if isinstance(s.input, dict) and s.input.get("target"):
            return str(s.input["target"])
    return "Unknown"


def _extract_report_from_spans(spans: list[Span]) -> dict[str, Any] | None:
    for s in reversed(spans):
        if isinstance(s.output, dict) and isinstance(s.output.get("report"), dict):
            return s.output["report"]
    # Fallback for single-section CLI runs (--section): wrap Section into a Report shape.
    for s in reversed(spans):
        if s.name == "finalize" and isinstance(s.output, dict) and isinstance(
            s.output.get("result"), dict
        ):
            sec = s.output["result"]
            target = _extract_target_from_spans(spans)
            claims = sec.get("claims") or []
            needs_review = sec.get("status") == "needs_review" or any(
                c.get("status") == "needs_review" for c in claims
            )
            return {
                "target": target,
                "resolved_target": None,
                "sections": [sec],
                "status": "needs_review" if needs_review else "complete",
                "rejection_reason": None,
                "plan": [],
            }
    return None


def _extract_pending_review(spans: list[Span]) -> list[dict[str, Any]] | None:
    """Return pending claims if the run is currently paused at human_review."""
    review_spans = [s for s in spans if s.name == "human_review"]
    if not review_spans:
        return None
    last = review_spans[-1]
    if isinstance(last.output, dict) and last.output.get("interrupted"):
        payload = last.output.get("payload") or []
        if payload and isinstance(payload[0], dict):
            return list(payload[0].get("claims_needing_review") or [])
        return []
    return None


def _collect_descendants(
    root_id: str, children_map: dict[str | None, list[Span]]
) -> list[Span]:
    result: list[Span] = []
    stack = list(reversed(children_map.get(root_id, [])))
    while stack:
        cur = stack.pop()
        result.append(cur)
        stack.extend(reversed(children_map.get(cur.span_id, [])))
    return result


def _distill_steps(spans: list[Span]) -> list[dict[str, Any]]:
    """Turn raw nested trajectory spans into a concise, noise-free pipeline timeline."""
    if not spans:
        return []

    by_id = {s.span_id: s for s in spans}
    children_map: dict[str | None, list[Span]] = {}
    for s in spans:
        parent = s.parent_id if s.parent_id in by_id else None
        children_map.setdefault(parent, []).append(s)

    top_spans = children_map.get(None, [])
    has_parent_graph = any(
        s.name
        in (
            "input_guardrail",
            "prefetch",
            "planner",
            "run_section",
            "assemble_report",
            "output_guardrail",
        )
        for s in top_spans
    )

    if not has_parent_graph:
        tools = [
            {
                "name": s.name,
                "args": _format_tool_args(s.input),
                "duration_s": _duration(s),
                "error": s.error,
            }
            for s in spans
            if s.kind == "tool"
        ]
        llms = [s for s in spans if s.kind == "llm"]
        section_name = "section"
        for s in spans:
            if isinstance(s.input, dict) and s.input.get("section"):
                section_name = str(s.input["section"])
                break
        started = spans[0].started_at
        ended = max((s.ended_at for s in spans if s.ended_at is not None), default=None)
        dur = round(max(0.0, ended - started), 2) if ended is not None else None
        return [
            {
                "id": spans[0].span_id,
                "kind": "section",
                "name": section_name,
                "title": f"章节调研 · {SECTION_LABELS.get(section_name, section_name)}",
                "status": "running" if ended is None else "done",
                "duration_s": dur,
                "summary": f"{len(tools)} 次工具调用 · {len(llms)} 次模型推理",
                "tools": tools,
                "error": next((s.error for s in spans if s.error), None),
            }
        ]

    steps: list[dict[str, Any]] = []
    for s in top_spans:
        desc = _collect_descendants(s.span_id, children_map)
        tools = [
            {
                "name": d.name,
                "args": _format_tool_args(d.input),
                "duration_s": _duration(d),
                "error": d.error,
            }
            for d in desc
            if d.kind == "tool"
        ]
        llms = [d for d in desc if d.kind == "llm"]
        dur = _duration(s)
        status = "error" if s.error else ("running" if s.ended_at is None else "done")
        out = s.output if isinstance(s.output, dict) else {}
        inp = s.input if isinstance(s.input, dict) else {}

        if s.name == "input_guardrail":
            if out.get("rejection_reason"):
                status = "rejected"
                summary = str(out["rejection_reason"])
            elif resolved := out.get("resolved_target"):
                summary = f"已识别靶点 {resolved.get('symbol')} ({resolved.get('ensembl_id')})"
            else:
                summary = "正在校验靶点…"
            steps.append(
                {
                    "id": s.span_id,
                    "kind": "guardrail",
                    "name": s.name,
                    "title": "输入校验",
                    "status": status,
                    "duration_s": dur,
                    "summary": summary,
                    "tools": tools,
                    "error": s.error,
                }
            )
        elif s.name == "prefetch":
            prefetched = out.get("prefetched") or {}
            parts = []
            if prefetched.get("profile") or prefetched.get("diseases"):
                d_cnt = len((prefetched.get("diseases") or {}).get("diseases") or [])
                parts.append(f"Open Targets（{d_cnt} 项关联疾病）" if d_cnt else "Open Targets")
            if drugs := prefetched.get("chembl_drugs"):
                parts.append(f"ChEMBL（{len(drugs.get('drugs') or [])} 个药物）")
            if trials := prefetched.get("trials"):
                parts.append(f"ClinicalTrials（{len(trials.get('studies') or [])} 项试验）")
            if parts:
                summary = "共享底表预取完成：" + " · ".join(parts)
            elif s.ended_at is None:
                summary = "正在并发预取基础底表…"
            else:
                summary = f"预取完成（{len(tools)} 次并发检索）" if tools else "跳过预取（无可用基础工具）"
            steps.append(
                {
                    "id": s.span_id,
                    "kind": "node",
                    "name": s.name,
                    "title": "共享数据预取",
                    "status": status,
                    "duration_s": dur,
                    "summary": summary,
                    "tools": tools,
                    "error": s.error,
                }
            )
        elif s.name == "planner":
            plan = out.get("plan") or []
            names = [SECTION_LABELS.get(p.get("section", ""), p.get("section", "")) for p in plan]
            summary = f"规划 {len(plan)} 个章节：" + "、".join(names) if plan else "正在生成研究计划…"
            steps.append(
                {
                    "id": s.span_id,
                    "kind": "node",
                    "name": s.name,
                    "title": "研究计划",
                    "status": status,
                    "duration_s": dur,
                    "summary": summary,
                    "plan": [
                        {
                            "section": p.get("section"),
                            "label": SECTION_LABELS.get(p.get("section", ""), p.get("section", "")),
                            "focus": p.get("focus", ""),
                        }
                        for p in plan
                    ],
                    "tools": [],
                    "error": s.error,
                }
            )
        elif s.name == "run_section":
            sec_name = ""
            claims_count = None
            if isinstance(inp.get("section_step"), dict) and inp["section_step"].get("section"):
                sec_name = str(inp["section_step"]["section"])
            if sections := out.get("sections"):
                last_sec = sections[-1]
                sec_name = str(last_sec.get("name", "")) or sec_name
                claims_count = len(last_sec.get("claims") or [])
            elif not sec_name and isinstance(inp.get("plan"), list):
                idx = int(inp.get("current_index") or 0)
                if 0 <= idx < len(inp["plan"]):
                    sec_name = str(inp["plan"][idx].get("section", ""))
            label = SECTION_LABELS.get(sec_name, sec_name or "章节")
            parts = []
            if claims_count is not None:
                parts.append(f"产出 {claims_count} 条结论")
            parts.append(f"{len(tools)} 次工具检索")
            parts.append(f"{len(llms)} 轮推理")
            steps.append(
                {
                    "id": s.span_id,
                    "kind": "section",
                    "name": sec_name or "section",
                    "title": f"章节调研 · {label}",
                    "status": status,
                    "duration_s": dur,
                    "summary": " · ".join(parts),
                    "tools": tools,
                    "error": s.error,
                }
            )
        elif s.name == "assemble_report":
            rep = out.get("report") or {}
            sec_cnt = len(rep.get("sections") or [])
            claim_cnt = sum(len(sec.get("claims") or []) for sec in (rep.get("sections") or []))
            dropped = int(out.get("dedup_dropped") or 0)
            dedup_note = f"（跨章节去重 {dropped} 条）" if dropped else ""
            summary = (
                f"汇总 {sec_cnt} 个章节，共 {claim_cnt} 条结论{dedup_note}"
                if rep
                else "正在汇总报告…"
            )
            steps.append(
                {
                    "id": s.span_id,
                    "kind": "node",
                    "name": s.name,
                    "title": "汇总报告",
                    "status": status,
                    "duration_s": dur,
                    "summary": summary,
                    "tools": [],
                    "error": s.error,
                }
            )
        elif s.name == "output_guardrail":
            rep = out.get("report") or {}
            claims = [c for sec in (rep.get("sections") or []) for c in (sec.get("claims") or [])]
            supported = sum(1 for c in claims if c.get("status") == "supported")
            review = sum(1 for c in claims if c.get("status") == "needs_review")
            summary = (
                f"语义核查完成：{supported} 条已验证，{review} 条待人工复核"
                if rep
                else "正在核查引用证据…"
            )
            steps.append(
                {
                    "id": s.span_id,
                    "kind": "guardrail",
                    "name": s.name,
                    "title": "引用核查",
                    "status": status,
                    "duration_s": dur,
                    "summary": summary,
                    "tools": [],
                    "error": s.error,
                }
            )
        elif s.name == "human_review":
            # Collapse an earlier interrupted human_review span once resumed & completed.
            if steps and steps[-1]["name"] == "human_review":
                steps.pop()
            if out.get("interrupted"):
                payload = out.get("payload") or []
                cnt = (
                    len(payload[0].get("claims_needing_review") or [])
                    if payload and isinstance(payload[0], dict)
                    else 0
                )
                hr_status = "awaiting_review"
                hr_summary = f"已暂停，{cnt} 条待复核结论等待人工确认"
            else:
                rs = out.get("review_summary")
                if isinstance(rs, dict):
                    hr_summary = (
                        f"人工复核完成：通过 {rs.get('approved', 0)} 条，"
                        f"剔除 {rs.get('rejected', 0)} 条，保留 {rs.get('kept', 0)} 条"
                    )
                else:
                    hr_summary = "人工复核完成" if s.ended_at else "等待人工复核…"
                hr_status = status
            steps.append(
                {
                    "id": s.span_id,
                    "kind": "node",
                    "name": s.name,
                    "title": "人工复核",
                    "status": hr_status,
                    "duration_s": None if hr_status == "awaiting_review" else dur,
                    "summary": hr_summary,
                    "tools": [],
                    "error": s.error,
                }
            )

    return steps


def create_app(
    *,
    trajectory_db: str | Path | None = None,
    checkpoint_db: str | Path | None = None,
    runner=research_target,
    resumer=resume_human_review,
) -> FastAPI:
    app = FastAPI(title="Target Research Agent")
    store = TrajectoryStore(trajectory_db)
    active_jobs: dict[str, dict[str, Any]] = {}

    web_root = _web_dir()
    if web_root.is_dir():
        app.mount("/static", StaticFiles(directory=str(web_root)), name="static")

    def _build_run_detail(run_id: str) -> dict[str, Any]:
        spans = store.get_run(run_id)
        job = active_jobs.get(run_id)
        if not spans and job is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

        report = _extract_report_from_spans(spans)
        pending_review = _extract_pending_review(spans)
        steps = _distill_steps(spans)
        target = job["target"] if job else _extract_target_from_spans(spans)
        error = job.get("error") if job else None

        if job and job["status"] == "running":
            status = "running"
        elif pending_review is not None:
            status = "awaiting_review"
        elif error:
            status = "error"
        elif report:
            status = report.get("status", "complete")
        else:
            status = "incomplete"

        started = spans[0].started_at if spans else (job["started_at"] if job else None)
        ended = max((s.ended_at for s in spans if s.ended_at is not None), default=None)
        dur = (
            round(max(0.0, ended - started), 2)
            if started is not None
            and ended is not None
            and status not in ("running", "awaiting_review")
            else None
        )

        return {
            "run_id": run_id,
            "target": target,
            "status": status,
            "duration_s": dur,
            "error": error,
            "steps": steps,
            "pending_review": pending_review,
            "report": report,
        }

    @app.get("/")
    async def index():
        html_path = web_root / "index.html"
        if not html_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend web/index.html not found")
        return FileResponse(html_path)

    @app.get("/api/runs")
    async def list_runs():
        items: list[dict[str, Any]] = []
        seen: set[str] = set()

        for run_id, job in reversed(list(active_jobs.items())):
            seen.add(run_id)
            spans = store.get_run(run_id)
            report = _extract_report_from_spans(spans)
            pending = _extract_pending_review(spans)
            status = job["status"]
            if status != "running":
                if pending is not None:
                    status = "awaiting_review"
                elif status == "done" and report:
                    status = report.get("status", "complete")
            items.append(
                {
                    "run_id": run_id,
                    "target": job["target"],
                    "status": status,
                    "started_at": job["started_at"],
                    "duration_s": None if status == "awaiting_review" else job.get("duration_s"),
                }
            )

        for row in store.list_runs(limit=30):
            rid = row["run_id"]
            if rid in seen:
                continue
            spans = store.get_run(rid)
            report = _extract_report_from_spans(spans)
            pending = _extract_pending_review(spans)
            target = _extract_target_from_spans(spans)
            dur = (
                round(max(0.0, row["ended_at"] - row["started_at"]), 2)
                if row["ended_at"] is not None and pending is None
                else None
            )
            if pending is not None:
                status = "awaiting_review"
            elif report:
                status = report.get("status", "complete")
            else:
                status = "error" if row["error_count"] else "incomplete"
            items.append(
                {
                    "run_id": rid,
                    "target": target,
                    "status": status,
                    "started_at": row["started_at"],
                    "duration_s": dur,
                }
            )

        return {"runs": items}

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str):
        return _build_run_detail(run_id)

    @app.post("/api/runs")
    async def start_run(req: StartRunRequest):
        target = req.target.strip()
        if not target:
            raise HTTPException(status_code=400, detail="Target cannot be empty")
        sections = req.sections if req.sections else list(ALL_SECTIONS)
        run_id = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        started_at = loop.time()

        job: dict[str, Any] = {
            "run_id": run_id,
            "target": target,
            "status": "running",
            "started_at": time.time(),
            "error": None,
        }
        active_jobs[run_id] = job

        async def _execute() -> None:
            try:
                await runner(
                    target,
                    sections=sections,
                    use_planner=req.use_planner,
                    human_in_the_loop=req.human_in_the_loop,
                    thread_id=run_id,
                    checkpoint_db=checkpoint_db,
                    store=store,
                    run_id=run_id,
                )
                job["status"] = "done"
            except Exception as exc:  # noqa: BLE001
                job["status"] = "error"
                job["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                job["duration_s"] = round(loop.time() - started_at, 2)

        job["task"] = asyncio.create_task(_execute())
        return {"run_id": run_id, "status": "running"}

    @app.post("/api/runs/{run_id}/review")
    async def submit_review(run_id: str, req: SubmitReviewRequest):
        spans = store.get_run(run_id)
        if not spans:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        if _extract_pending_review(spans) is None:
            raise HTTPException(
                status_code=400, detail="Run is not currently awaiting human review"
            )
        try:
            await resumer(
                run_id,
                [d.model_dump() for d in req.decisions],
                checkpoint_db=checkpoint_db,
                store=store,
                run_id=run_id,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Resume failed: {type(exc).__name__}: {exc}"
            ) from exc

        if job := active_jobs.get(run_id):
            job["status"] = "done"
            job["error"] = None
        return _build_run_detail(run_id)

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run(
        "target_research_agent.api.app:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    main()
