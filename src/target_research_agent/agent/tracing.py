"""Lifecycle hooks and SQLite trajectory tracing (trace -> spans)."""

import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal, Self
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult
from langgraph.errors import GraphInterrupt
from pydantic import BaseModel

SpanKind = Literal["node", "llm", "tool", "guardrail"]


class Span(BaseModel):
    """One recorded execution span inside a run."""

    run_id: str
    span_id: str
    parent_id: str | None = None
    kind: SpanKind
    name: str
    input: Any = None
    output: Any = None
    started_at: float
    ended_at: float | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost: float | None = None
    error: str | None = None


def _default_db_path() -> Path:
    if env_path := os.environ.get("TRAJECTORY_DB"):
        return Path(env_path)
    return Path(os.environ.get("CACHE_DIR", ".cache")) / "trajectory.db"


def _serialize(value: Any) -> Any:
    """Convert LangChain / Pydantic objects into plain JSON-serializable data."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, BaseMessage):
        data: dict[str, Any] = {"type": value.type, "content": value.content}
        if getattr(value, "name", None):
            data["name"] = value.name
        if getattr(value, "tool_calls", None):
            data["tool_calls"] = value.tool_calls
        if getattr(value, "status", None) == "error":
            data["status"] = "error"
        return data
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): _serialize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize(v) for v in value]
    return str(value)


def _to_json(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(_serialize(value), ensure_ascii=False, default=str)


def _from_json(raw: str | None) -> Any:
    if raw is None:
        return None
    return json.loads(raw)


class TrajectoryStore:
    """SQLite-backed store for agent run trajectories."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else _default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._db.executescript(
                """
                CREATE TABLE IF NOT EXISTS trajectory (
                    run_id TEXT NOT NULL,
                    span_id TEXT PRIMARY KEY,
                    parent_id TEXT,
                    kind TEXT NOT NULL,
                    name TEXT NOT NULL,
                    input TEXT,
                    output TEXT,
                    started_at REAL NOT NULL,
                    ended_at REAL,
                    tokens_in INTEGER,
                    tokens_out INTEGER,
                    cost REAL,
                    error TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_trajectory_run
                    ON trajectory (run_id, started_at);
                """
            )

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def upsert_span(self, span: Span) -> None:
        with self._lock:
            self._db.execute(
                """
                INSERT INTO trajectory (
                    run_id, span_id, parent_id, kind, name,
                    input, output, started_at, ended_at,
                    tokens_in, tokens_out, cost, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(span_id) DO UPDATE SET
                    output = excluded.output,
                    ended_at = excluded.ended_at,
                    tokens_in = excluded.tokens_in,
                    tokens_out = excluded.tokens_out,
                    cost = excluded.cost,
                    error = excluded.error
                """,
                (
                    span.run_id,
                    span.span_id,
                    span.parent_id,
                    span.kind,
                    span.name,
                    _to_json(span.input),
                    _to_json(span.output),
                    span.started_at,
                    span.ended_at,
                    span.tokens_in,
                    span.tokens_out,
                    span.cost,
                    span.error,
                ),
            )
            self._db.commit()

    def get_run(self, run_id: str) -> list[Span]:
        with self._lock:
            rows = self._db.execute(
                """
                SELECT run_id, span_id, parent_id, kind, name,
                       input, output, started_at, ended_at,
                       tokens_in, tokens_out, cost, error
                FROM trajectory
                WHERE run_id = ?
                ORDER BY started_at ASC, rowid ASC
                """,
                (run_id,),
            ).fetchall()
        return [
            Span(
                run_id=row["run_id"],
                span_id=row["span_id"],
                parent_id=row["parent_id"],
                kind=row["kind"],
                name=row["name"],
                input=_from_json(row["input"]),
                output=_from_json(row["output"]),
                started_at=row["started_at"],
                ended_at=row["ended_at"],
                tokens_in=row["tokens_in"],
                tokens_out=row["tokens_out"],
                cost=row["cost"],
                error=row["error"],
            )
            for row in rows
        ]

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                """
                SELECT
                    run_id,
                    MIN(started_at) AS started_at,
                    MAX(ended_at) AS ended_at,
                    COUNT(*) AS span_count,
                    COALESCE(SUM(tokens_in), 0) AS tokens_in,
                    COALESCE(SUM(tokens_out), 0) AS tokens_out,
                    SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END) AS error_count
                FROM trajectory
                GROUP BY run_id
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]


def _extract_model_name(serialized: dict[str, Any] | None, metadata: dict[str, Any] | None) -> str:
    meta = metadata or {}
    if model := meta.get("ls_model_name"):
        return str(model)
    ser = serialized or {}
    kwargs = ser.get("kwargs") or {}
    if model := kwargs.get("model_name") or kwargs.get("model"):
        return str(model)
    if name := ser.get("name"):
        return str(name)
    if id_parts := ser.get("id"):
        return str(id_parts[-1])
    return "llm"


def _extract_tokens(response: LLMResult) -> tuple[int | None, int | None]:
    tokens_in: int | None = None
    tokens_out: int | None = None
    if response.generations and response.generations[0]:
        msg = getattr(response.generations[0][0], "message", None)
        usage = getattr(msg, "usage_metadata", None)
        if isinstance(usage, dict):
            tokens_in = usage.get("input_tokens")
            tokens_out = usage.get("output_tokens")
    if tokens_in is None and tokens_out is None and isinstance(response.llm_output, dict):
        usage = response.llm_output.get("token_usage") or response.llm_output.get("usage")
        if isinstance(usage, dict):
            tokens_in = usage.get("prompt_tokens") or usage.get("input_tokens")
            tokens_out = usage.get("completion_tokens") or usage.get("output_tokens")
    return tokens_in, tokens_out


def _extract_llm_output(response: LLMResult) -> Any:
    if not response.generations or not response.generations[0]:
        return None
    gen = response.generations[0][0]
    msg = getattr(gen, "message", None)
    return msg if msg is not None else getattr(gen, "text", None)


class TrajectoryCallbackHandler(BaseCallbackHandler):
    """LangChain/LangGraph callback handler that records nested spans to TrajectoryStore."""

    def __init__(
        self,
        store: TrajectoryStore,
        *,
        run_id: str | None = None,
        cost_per_token: tuple[float, float] | None = None,
    ):
        super().__init__()
        self.store = store
        self.run_id = run_id or uuid.uuid4().hex
        self.cost_per_token = cost_per_token
        self._lock = threading.Lock()
        self._active: dict[str, Span] = {}
        # Maps every LangChain run_id (including skipped wrappers) to the
        # nearest recorded ancestor span_id.
        self._ancestor_map: dict[str, str | None] = {}

    def _resolve_parent(self, parent_run_id: UUID | None) -> str | None:
        if parent_run_id is None:
            return None
        key = str(parent_run_id)
        with self._lock:
            if key in self._active:
                return key
            return self._ancestor_map.get(key)

    def _start_span(
        self,
        *,
        lc_run_id: UUID,
        parent_run_id: UUID | None,
        kind: SpanKind,
        name: str,
        input_data: Any,
    ) -> None:
        span_id = str(lc_run_id)
        parent_id = self._resolve_parent(parent_run_id)
        span = Span(
            run_id=self.run_id,
            span_id=span_id,
            parent_id=parent_id,
            kind=kind,
            name=name,
            input=_serialize(input_data),
            started_at=time.time(),
        )
        with self._lock:
            self._active[span_id] = span
            self._ancestor_map[span_id] = span_id
        self.store.upsert_span(span)

    def _finish_span(
        self,
        lc_run_id: UUID,
        *,
        output_data: Any = None,
        tokens_in: int | None = None,
        tokens_out: int | None = None,
        error: str | None = None,
    ) -> None:
        span_id = str(lc_run_id)
        with self._lock:
            span = self._active.pop(span_id, None)
        if span is None:
            return
        span.ended_at = time.time()
        span.output = _serialize(output_data)
        span.tokens_in = tokens_in
        span.tokens_out = tokens_out
        if self.cost_per_token and tokens_in is not None and tokens_out is not None:
            in_price, out_price = self.cost_per_token
            span.cost = tokens_in * in_price + tokens_out * out_price
        span.error = error
        self.store.upsert_span(span)

    # -- Graph nodes & guardrails ------------------------------------------------

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        node_name = (metadata or {}).get("langgraph_node")
        if node_name and name == node_name:
            kind: SpanKind = "guardrail" if "guardrail" in node_name else "node"
            self._start_span(
                lc_run_id=run_id,
                parent_run_id=parent_run_id,
                kind=kind,
                name=node_name,
                input_data=inputs,
            )
            return
        # Skipped wrapper (e.g. root LangGraph, route, RunnableSequence): pass ancestor through.
        parent_id = self._resolve_parent(parent_run_id)
        with self._lock:
            self._ancestor_map[str(run_id)] = parent_id

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._finish_span(run_id, output_data=outputs)

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        if isinstance(error, GraphInterrupt):
            interrupts = error.args[0] if error.args else ()
            payload = [getattr(item, "value", item) for item in interrupts]
            self._finish_span(
                run_id, output_data={"interrupted": True, "payload": payload}
            )
            return
        self._finish_span(run_id, error=f"{type(error).__name__}: {error}")

    # -- LLM calls ---------------------------------------------------------------

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        model_name = _extract_model_name(serialized, metadata)
        input_msgs = messages[0] if len(messages) == 1 else messages
        self._start_span(
            lc_run_id=run_id,
            parent_run_id=parent_run_id,
            kind="llm",
            name=model_name,
            input_data=input_msgs,
        )

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        tokens_in, tokens_out = _extract_tokens(response)
        self._finish_span(
            run_id,
            output_data=_extract_llm_output(response),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._finish_span(run_id, error=f"{type(error).__name__}: {error}")

    # -- Tool calls --------------------------------------------------------------

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        inputs: dict[str, Any] | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        tool_name = (serialized or {}).get("name") or name or "tool"
        self._start_span(
            lc_run_id=run_id,
            parent_run_id=parent_run_id,
            kind="tool",
            name=str(tool_name),
            input_data=inputs if inputs is not None else input_str,
        )

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        error: str | None = None
        if getattr(output, "status", None) == "error":
            error = str(getattr(output, "content", output))
        self._finish_span(run_id, output_data=output, error=error)

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._finish_span(run_id, error=f"{type(error).__name__}: {error}")


def format_trajectory(spans: list[Span]) -> str:
    """Format a run's spans as an indented tree for CLI inspection."""
    if not spans:
        return "(no spans recorded)"

    run_id = spans[0].run_id
    total_in = sum(s.tokens_in or 0 for s in spans)
    total_out = sum(s.tokens_out or 0 for s in spans)
    errors = sum(1 for s in spans if s.error)

    by_id = {s.span_id: s for s in spans}
    children: dict[str | None, list[Span]] = {}
    for s in spans:
        parent = s.parent_id if s.parent_id in by_id else None
        children.setdefault(parent, []).append(s)

    lines = [
        f"Trajectory {run_id} ({len(spans)} spans, tokens: {total_in} in / {total_out} out, errors: {errors})"
    ]

    def _walk(parent_id: str | None, depth: int) -> None:
        for s in children.get(parent_id, []):
            indent = "  " * depth
            dur = f"{s.ended_at - s.started_at:.2f}s" if s.ended_at is not None else "running"
            extras = []
            if s.tokens_in is not None or s.tokens_out is not None:
                extras.append(f"tokens={s.tokens_in or 0}/{s.tokens_out or 0}")
            if s.error:
                extras.append(f"ERROR: {s.error[:80]}")
            suffix = f"  ({', '.join(extras)})" if extras else ""
            lines.append(f"{indent}- [{s.kind}] {s.name}  {dur}{suffix}")
            _walk(s.span_id, depth + 1)

    _walk(None, 0)
    return "\n".join(lines)
