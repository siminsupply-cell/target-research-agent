import json
import os

import pytest
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool

from target_research_agent.agent.models import Claim
from target_research_agent.agent.section_graph import build_section_graph

from .fake_llm import ScriptedChatModel, draft_call, tool_call

pytestmark = pytest.mark.anyio


def fetch_abstracts(pmids: list[str]) -> str:
    """Fake PubMed fetch returning fixed articles."""
    # MCP wraps non-object tool results under a "result" key in structured content
    return json.dumps(
        {"result": [{"pmid": p, "title": f"Article {p}", "abstract": "..."} for p in pmids]}
    )


FETCH_TOOL = StructuredTool.from_function(
    fetch_abstracts, name="fetch_abstracts", description="Fetch PubMed abstracts"
)

CLAIM_111 = {
    "text": "KRAS is a GTPase.",
    "citations": [{"source": "pubmed", "id": "111"}],
}
CLAIM_999 = {
    "text": "Unfetched claim.",
    "citations": [{"source": "pubmed", "id": "999"}],
}


def _state() -> dict:
    return {"target": "KRAS", "section": "biology", "messages": [], "turns": 0}


async def test_happy_path_citation_check():
    llm = ScriptedChatModel(
        replies=[
            tool_call("fetch_abstracts", {"pmids": ["111"]}, "c1"),
            AIMessage(content="I found enough evidence."),
            draft_call([CLAIM_111, CLAIM_999]),
        ]
    )
    graph = build_section_graph(llm, [FETCH_TOOL])
    state = await graph.ainvoke(_state())
    result = state["result"]

    first = state["messages"][0]
    assert isinstance(first, HumanMessage) and "KRAS" in first.content
    assert result.name == "biology"
    assert result.status == "complete"
    assert result.claims[0].status == "supported"
    assert result.claims[1].status == "needs_review"


async def test_turn_limit_marks_needs_review():
    llm = ScriptedChatModel(
        replies=[
            tool_call("fetch_abstracts", {"pmids": ["111"]}, "c1"),
            tool_call("fetch_abstracts", {"pmids": ["222"]}, "c2"),
            draft_call([CLAIM_111]),
        ]
    )
    graph = build_section_graph(llm, [FETCH_TOOL], max_turns=2)
    result = (await graph.ainvoke(_state()))["result"]

    assert result.status == "needs_review"
    assert result.note == "turn limit reached"


async def test_structured_output_fails_twice():
    bad = draft_call([{"text": 123, "citations": "notalist"}])
    llm = ScriptedChatModel(
        replies=[
            AIMessage(content="done researching"),
            bad.model_copy(),
            bad.model_copy(),
        ]
    )
    graph = build_section_graph(llm, [FETCH_TOOL])
    result = (await graph.ainvoke(_state()))["result"]

    assert result.status == "needs_review"
    assert result.claims == []


async def test_finalize_plain_text_reply_needs_review():
    llm = ScriptedChatModel(
        replies=[
            AIMessage(content="done researching"),
            AIMessage(content="I will just describe my findings in text."),
            AIMessage(content="Still describing findings in text."),
        ]
    )
    graph = build_section_graph(llm, [FETCH_TOOL])
    result = (await graph.ainvoke(_state()))["result"]

    assert result.status == "needs_review"
    assert result.claims == []
    assert "no SectionDraft tool call" in result.note


def test_claim_without_citations_needs_review():
    claim = Claim(text="No evidence")
    assert claim.status == "needs_review"


async def test_open_targets_citation_check():
    def get_target_diseases(ensembl_id: str) -> str:
        return json.dumps(
            {
                "ensembl_id": ensembl_id,
                "diseases": [{"disease_id": "EFO_0003060", "disease_name": "NSCLC"}],
            }
        )

    ot_tool = StructuredTool.from_function(
        get_target_diseases, name="get_target_diseases", description="Fetch associated diseases"
    )
    llm = ScriptedChatModel(
        replies=[
            tool_call("get_target_diseases", {"ensembl_id": "ENSG00000133703"}, "c1"),
            AIMessage(content="done"),
            draft_call(
                [
                    {
                        "text": "KRAS is associated with NSCLC.",
                        "citations": [{"source": "open_targets", "id": "EFO_0003060"}],
                    },
                    {
                        "text": "KRAS is associated with unknown disease.",
                        "citations": [{"source": "open_targets", "id": "EFO_9999999"}],
                    },
                ]
            ),
        ]
    )
    graph = build_section_graph(llm, [ot_tool])
    result = (
        await graph.ainvoke(
            {"target": "KRAS", "section": "cancer_types", "messages": [], "turns": 0}
        )
    )["result"]

    assert result.claims[0].status == "supported"
    assert result.claims[1].status == "needs_review"


@pytest.mark.network
async def test_research_section_real():
    load_dotenv()
    if not os.environ.get("LLM_API_KEY"):
        pytest.skip("LLM_API_KEY not configured")
    from target_research_agent.agent.run import research_section

    section = await research_section("KRAS")
    cited = [
        c for claim in section.claims for c in claim.citations if c.source == "pubmed"
    ]
    assert section.claims, "expected at least one claim"
    assert cited, "expected at least one pubmed citation"
    assert all(c.id.isdigit() for c in cited)
