from pathlib import Path

import pytest
from pydantic import ValidationError

from target_research_agent.mcp_servers import pubmed
from target_research_agent.mcp_servers.pubmed import parse_efetch_xml

pytestmark = pytest.mark.anyio

FIXTURE = Path(__file__).parent / "fixtures" / "pubmed_efetch.xml"


def parsed():
    return parse_efetch_xml(FIXTURE.read_text())


def test_parse_count_and_ids():
    articles = parsed()
    assert len(articles) == 2
    assert articles[0]["pmid"] == "12345678"
    assert articles[1]["pmid"] == "87654321"


def test_parse_structured_abstract_with_labels_and_inline_tags():
    article = parsed()[0]
    assert "BACKGROUND: Sotorasib showed activity" in article["abstract"]
    assert "METHODS: We conducted a phase 2 trial." in article["abstract"]
    assert "Unlabeled tail text." in article["abstract"]
    assert article["abstract"].count("\n") == 2


def test_parse_title_inline_tags():
    assert "KRAS p.G12C Mutation" in parsed()[0]["title"]


def test_parse_metadata():
    article = parsed()[0]
    assert article["journal"] == "New England Journal of Medicine"
    assert article["year"] == 2021
    assert article["doi"] == "10.1056/NEJMoa2103695"
    assert article["url"] == "https://pubmed.ncbi.nlm.nih.gov/12345678/"
    assert article["authors"] == ["Skoulidis F", "Li BT", "Dy GK", "et al."]


def test_parse_missing_abstract_and_medline_date():
    article = parsed()[1]
    assert article["abstract"] == ""
    assert article["year"] == 1999
    assert article["doi"] is None
    assert article["authors"] == ["Doe J"]


def _validate(tool_name, arguments):
    tool = pubmed.server._tool_manager.get_tool(tool_name)
    assert tool is not None
    return tool.fn_metadata.validate_arguments(arguments)


def test_invalid_pmid_rejected():
    with pytest.raises(ValidationError):
        _validate("fetch_abstracts", {"pmids": ["abc"]})


def test_empty_pmid_list_rejected():
    with pytest.raises(ValidationError):
        _validate("fetch_abstracts", {"pmids": []})


def test_empty_query_rejected():
    with pytest.raises(ValidationError):
        _validate("search_pubmed", {"query": ""})


def test_max_results_bounds():
    with pytest.raises(ValidationError):
        _validate("search_pubmed", {"query": "kras", "max_results": 0})
    with pytest.raises(ValidationError):
        _validate("search_pubmed", {"query": "kras", "max_results": 101})


@pytest.mark.network
async def test_real_search_and_fetch():
    result = await pubmed.search_pubmed("KRAS G12C sotorasib", max_results=3)
    assert result["total_count"] > 0
    assert len(result["pmids"]) == 3
    articles = await pubmed.fetch_abstracts(result["pmids"])
    assert len(articles) == 3
    assert all(a["title"] for a in articles)


async def test_upstream_error_becomes_tool_error(monkeypatch):
    from unittest.mock import AsyncMock

    from mcp.server.mcpserver.exceptions import ToolError

    from target_research_agent.mcp_servers._http import UpstreamError

    client = AsyncMock()
    client.get_json.side_effect = UpstreamError("http://x", "HTTP 500 after 4 attempts")
    monkeypatch.setattr(pubmed, "_client", client)

    with pytest.raises(ToolError, match="PubMed unavailable after retries: HTTP 500"):
        await pubmed.search_pubmed("kras")
