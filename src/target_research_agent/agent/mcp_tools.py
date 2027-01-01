"""Bridge between MCP servers and LangChain tools."""

import json
import os
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from langchain_core.tools import BaseTool, StructuredTool, ToolException
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.types import CallToolResult


def _subprocess_env(*keys: str) -> dict[str, str] | None:
    env = {key: os.environ[key] for key in keys if os.environ.get(key)}
    return env or None


def pubmed_server_params() -> StdioServerParameters:
    """Stdio parameters to launch the PubMed MCP server as a subprocess."""
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "target_research_agent.mcp_servers.pubmed"],
        env=_subprocess_env("NCBI_API_KEY", "NCBI_EMAIL", "CACHE_DIR"),
    )


def open_targets_server_params() -> StdioServerParameters:
    """Stdio parameters to launch the Open Targets MCP server as a subprocess."""
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "target_research_agent.mcp_servers.open_targets"],
        env=_subprocess_env("CACHE_DIR"),
    )


def chembl_server_params() -> StdioServerParameters:
    """Stdio parameters to launch the ChEMBL MCP server as a subprocess."""
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "target_research_agent.mcp_servers.chembl"],
        env=_subprocess_env("CACHE_DIR"),
    )


def clinicaltrials_server_params() -> StdioServerParameters:
    """Stdio parameters to launch the ClinicalTrials.gov MCP server as a subprocess."""
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "target_research_agent.mcp_servers.clinicaltrials"],
        env=_subprocess_env("CACHE_DIR"),
    )


def all_server_params() -> tuple[StdioServerParameters, ...]:
    """Stdio parameters for all four research data source MCP servers."""
    return (
        pubmed_server_params(),
        open_targets_server_params(),
        chembl_server_params(),
        clinicaltrials_server_params(),
    )


def _result_text(result: CallToolResult) -> str:
    if result.structured_content is not None:
        return json.dumps(result.structured_content, default=str)
    parts = [getattr(block, "text", str(block)) for block in result.content]
    return "\n".join(parts)


def _convert(client: Client, tool) -> StructuredTool:
    async def call(**kwargs) -> str:
        result = await client.call_tool(tool.name, kwargs)
        text = _result_text(result)
        if result.is_error:
            raise ToolException(text)
        return text

    return StructuredTool(
        name=tool.name,
        description=tool.description or "",
        args_schema=tool.input_schema,
        coroutine=call,
        handle_tool_error=True,
    )


@asynccontextmanager
async def mcp_tools(*servers) -> AsyncIterator[list[BaseTool]]:
    """Connect to one or more MCP servers and yield their combined LangChain tools."""
    duplicate: str | None = None
    async with AsyncExitStack() as stack:
        tools: list[BaseTool] = []
        seen: set[str] = set()
        for server in servers:
            client = await stack.enter_async_context(Client(server))
            result = await client.list_tools()
            for tool in result.tools:
                if tool.name in seen:
                    duplicate = tool.name
                    break
                seen.add(tool.name)
                tools.append(_convert(client, tool))
            if duplicate is not None:
                break
        if duplicate is None:
            yield tools
    if duplicate is not None:
        raise ValueError(f"Duplicate MCP tool name across servers: {duplicate}")
