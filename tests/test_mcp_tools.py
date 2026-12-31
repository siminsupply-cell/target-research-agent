import pytest
from langchain_core.messages import AIMessage, ToolMessage
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from target_research_agent.agent.mcp_tools import (
    mcp_tools,
    open_targets_server_params,
    pubmed_server_params,
)
from target_research_agent.agent.section_graph import build_section_graph

from .fake_llm import ScriptedChatModel, draft_call, tool_call

pytestmark = pytest.mark.anyio


def _test_server() -> MCPServer:
    server = MCPServer("test")

    @server.tool()
    async def echo(text: str) -> str:
        """Echo the input back."""
        return f"echo:{text}"

    @server.tool()
    async def fail() -> str:
        """Always fails."""
        raise ToolError("boom something went wrong")

    return server


async def test_echo_tool_roundtrip():
    async with mcp_tools(_test_server()) as tools:
        by_name = {t.name: t for t in tools}
        assert set(by_name) == {"echo", "fail"}
        result = await by_name["echo"].ainvoke({"text": "hi"})
        assert "echo:hi" in result


async def test_tool_error_reaches_model_via_toolnode():
    async with mcp_tools(_test_server()) as tools:
        llm = ScriptedChatModel(
            replies=[
                tool_call("fail", {}, "c1"),
                AIMessage(content="tool failed, wrapping up"),
                draft_call([]),
            ]
        )
        graph = build_section_graph(llm, tools)
        state = await graph.ainvoke(
            {"target": "KRAS", "section": "biology", "messages": [], "turns": 0}
        )
        tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
        assert tool_msgs and "boom" in tool_msgs[0].content


async def test_loads_tools_from_multiple_servers():
    server_b = MCPServer("second")

    @server_b.tool()
    async def greet(name: str) -> str:
        """Greet someone."""
        return f"hello:{name}"

    async with mcp_tools(_test_server(), server_b) as tools:
        by_name = {t.name: t for t in tools}
        assert set(by_name) == {"echo", "fail", "greet"}
        assert "echo:a" in await by_name["echo"].ainvoke({"text": "a"})
        assert "hello:b" in await by_name["greet"].ainvoke({"name": "b"})


async def test_duplicate_tool_name_across_servers_raises():
    with pytest.raises(ValueError, match="Duplicate MCP tool name"):
        async with mcp_tools(_test_server(), _test_server()):
            pass


def test_server_params_do_not_forward_proxy_env(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7897")
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:7897")
    assert "HTTPS_PROXY" not in (pubmed_server_params().env or {})
    assert "ALL_PROXY" not in (open_targets_server_params().env or {})
