# Agent Notes

## User preferences
- Never `git push` automatically. Commit locally; push only when the user explicitly asks
  (she batches pushes to keep the remote history small).
- Never use the `Erin-Simin` account or anything related to joyflow.ai. Commit identity:
  `siminsupply-cell <265712172+siminsupply-cell@users.noreply.github.com>`.

## Commands
- `uv sync` - install
- `uv run pytest -q` - unit tests (network tests deselected by default)
- `uv run pytest -m network -q` - real API tests (needs NCBI reachable)
- `uv run ruff check .` - lint
- `uv run pubmed-mcp` - run the PubMed MCP server (stdio)

## Project facts
- Runs in China: use OpenAI-compatible domestic models (LLM_BASE_URL / LLM_API_KEY / LLM_MODEL),
  not Claude. Agent framework: LangGraph. Design: `docs/agent-design.md`.
- MCP SDK is v2: `from mcp.server.mcpserver import MCPServer`; `mcp.server.fastmcp` is v1 and
  must not be used. Errors for the model: raise `mcp.server.mcpserver.exceptions.ToolError`.
- All overseas APIs go through `mcp_servers/_http.py` (`CachedHttpClient`: timeout, retry,
  rate limit, SQLite cache in `.cache/`).
