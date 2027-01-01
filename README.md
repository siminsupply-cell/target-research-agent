# Target Research Agent

Give the agent a cancer target (e.g. KRAS G12C). It queries PubMed, Open Targets, ChEMBL, and ClinicalTrials.gov, then writes a target research report where every claim is cited. Claims with weak or conflicting evidence are flagged for human review.

> Work in progress.

## Docs

- [docs/agent-design.md](docs/agent-design.md) — LangGraph architecture, guardrails, tracing, and checkpointing
- [docs/data-sources.md](docs/data-sources.md) — Four external data sources, tool routing, recall safeguards, context compression, and citation verification
- [docs/evaluation.md](docs/evaluation.md) — Gold evaluation dataset, 3-tier metrics, LLM-as-a-Judge, and A/B experiments
- [docs/eval-results.md](docs/eval-results.md) — 12-case benchmark results, Planner A/B ablation, and error analysis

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

# run individual MCP servers (stdio)
uv run pubmed-mcp
uv run open-targets-mcp
uv run chembl-mcp
uv run clinicaltrials-mcp

# integration tests that hit real external APIs
uv run pytest -m network
```

Set `NCBI_API_KEY` / `NCBI_EMAIL` in `.env` for higher PubMed rate limits.
