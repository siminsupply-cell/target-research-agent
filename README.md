# Target Research Agent

Give the agent a cancer target (e.g. KRAS G12C). It queries PubMed, Open Targets, ChEMBL, and ClinicalTrials.gov, then writes a target research report where every claim is cited. Claims with weak or conflicting evidence are flagged for human review.

> Work in progress.

## Layout

```
src/target_research_agent/
  mcp_servers/   # one MCP server per data source
  agent/         # planning, tool calls, self-check, report
  api/           # FastAPI backend
eval/            # gold dataset and evaluation scripts
web/             # frontend
tests/
```

## Dev

```bash
uv sync
uv run pytest
uv run ruff check .
```
