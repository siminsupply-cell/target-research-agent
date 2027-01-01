# Agent Design: OpenAI Agents SDK Ideas on LangGraph

This project uses **LangGraph** as the agent framework, but follows the design of the
[OpenAI Agents SDK](https://github.com/openai/openai-agents-python) (MIT) wherever it fits.
We borrow ideas, not code. If code is ever copied, keep the MIT license notice.

Why not use the OpenAI Agents SDK directly: LangGraph gives us an explicit, fixed report flow,
built-in checkpoints for resume-after-crash, and `interrupt()` for human review. The project
runs in China on OpenAI-compatible domestic models (Qwen, DeepSeek, GLM, ...), which LangGraph
supports without depending on OpenAI's Responses API or tracing backend.

Reference paths below are in `openai-agents-python/src/agents/`.

## Adopted ideas

### 1. Runner loop with a turn limit
- **OpenAI SDK**: `Runner.run()` (`run.py`) loops: model call -> tool calls -> feed results back
  -> repeat until a final output or `max_turns` (`DEFAULT_MAX_TURNS = 10`, `run_config.py`).
- **Here**: per report section, an `agent` node + `ToolNode` + a conditional edge back to
  `agent`. Cap with LangGraph `recursion_limit`; on hitting it, mark the section
  "needs human review" instead of failing the whole report.

### 2. Structured final output
- **OpenAI SDK**: `Agent(output_type=SomePydanticModel)` validates the final answer
  (`agent_output.py`).
- **Here**: a Pydantic `Report` model with fixed sections (biology, cancer types, approved
  drugs, pipeline, resistance, risks). Every `Claim` has `text`, `citations: list[Citation]`
  (PMID / ChEMBL ID / NCT ID), and `status: supported | needs_review`. Validation failure
  triggers one repair attempt, then `needs_review`.

### 3. Tool errors go back to the model
- **OpenAI SDK**: `failure_error_function` (`tool.py`) turns a tool exception into a message the
  model sees. The default hides details ("An error occurred while running the tool.").
- **Here**: MCP tools raise `ToolError` with an **actionable** message (already done in
  `mcp_servers/pubmed.py`, e.g. "PubMed unavailable after retries... continue without PubMed
  evidence"). We expose the reason on purpose so the agent can adapt; never include secrets.

### 4. Guardrails
- **OpenAI SDK**: `InputGuardrail` / `OutputGuardrail` (`guardrail.py`) run checks; a
  `tripwire_triggered` result stops the run.
- **Here**:
  - **Input guardrail** node: is the input a real target/gene (resolve via Open Targets)? If not,
    stop early with a clear message.
  - **Output guardrail** node (the citation checker): for each claim, check the cited source
    actually supports it. Unsupported -> `needs_review`, not a silent drop. This is the core of
    the evaluation story.

### 5. Lifecycle hooks
- **OpenAI SDK**: `RunHooks` / `AgentHooks` (`lifecycle.py`): `on_llm_start/end`,
  `on_tool_start/end`, `on_agent_start/end`.
- **Here**: one wrapper around model calls and tool calls that records input, output, latency,
  token usage, and errors. All logging goes through it; nodes never log on their own.

### 6. Tracing (trace -> spans)
- **OpenAI SDK**: `tracing/` - a trace per run, nested spans: `agent_span`, `generation_span`
  (model call), `function_span` (tool call), `guardrail_span`, `mcp_tools_span`.
- **Here**: a `trajectory` table (SQLite first): `run_id`, `span_id`, `parent_id`, `kind`
  (`node | llm | tool | guardrail`), `name`, `input`, `output`, `started_at`, `ended_at`,
  `tokens_in`, `tokens_out`, `cost`, `error`. Written by the hooks in #5. The frontend replays
  a run from this table; bad cases are reproduced from it.

### 7. Agents as tools (sub-agents)
- **OpenAI SDK**: `agent.as_tool()` (`agent.py`) lets one agent call another as a tool and get
  back only its final output.
- **Here**: one **subgraph per report section**. The planner calls each subgraph; each returns
  only its `Claim`s with citations, not its full message history. Keeps the main context small
  and makes per-section evaluation possible.

### 8. Sessions / persisted state
- **OpenAI SDK**: `memory/` - `Session`, `SQLiteSession` store conversation history.
- **Here**: LangGraph checkpointer (`SqliteSaver`, later Postgres). State is saved after every
  node, so an interrupted run resumes from the last finished step (JD: task recovery after
  timeout / failure / interruption).

## Not adopted (and why)

| OpenAI SDK feature | Decision | Reason |
|---|---|---|
| Handoffs (`handoffs/`) | Skip | Our flow is fixed by the report template; agents don't need to transfer control to each other. Sub-graphs (#7) cover delegation. |
| Hosted tools, Responses API, OpenAI tracing backend | Skip | Not available / not appropriate for deployment in China. |
| Realtime, voice, sandbox, computer use | Skip | Out of scope. |
| Session compaction | Defer | Sub-graphs already keep context small. Revisit only if a section exceeds the model's context. |

## Ideas from Claude Code (docs only; its agent loop is not open source)

| Idea | Here |
|---|---|
| Explicit todo list / planning | `plan` field in graph state; planner node fills it, each step is checked off. Enables the "with plan vs without plan" experiment. |
| Human approval before risky actions | LangGraph `interrupt()` when a claim is `needs_review` in human-in-the-loop mode. |

## Graph sketch

```
input -> input_guardrail
          -> prefetch (concurrent baseline fetch: Open Targets, ChEMBL, ClinicalTrials; 0 LLM calls)
          -> planner (grounded in prefetched overview)
          -> [parallel section subgraphs via Send: agent <-> tools]  (sliced baseline + deep search)
          -> assemble_report (Pydantic Report, canonical plan order)
          -> output_guardrail (citation check against prefetched + section evidence)
          -> [interrupt for human review, optional]
          -> final report
hooks (#5) record every node / llm / tool call into the trajectory table (#6)
checkpointer (#8) saves state after every node
```

## Interview one-liner
"I studied the OpenAI Agents SDK, re-implemented its runner loop, guardrails, hooks, and
tracing as explicit LangGraph nodes, and skipped handoffs because my flow is fixed by the
report template."
