"""PubMed MCP server backed by NCBI E-utilities (esearch + efetch)."""

import os
import re
import xml.etree.ElementTree as ET
from typing import Annotated, Any

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ._http import CachedHttpClient, UpstreamError

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

server = MCPServer("pubmed")

_client: CachedHttpClient | None = None


def _get_client() -> CachedHttpClient:
    global _client
    if _client is None:
        # Stay safely below NCBI's 3 req/s (no key) / 10 req/s (with key) burst thresholds.
        _client = CachedHttpClient(
            min_interval=0.12 if os.environ.get("NCBI_API_KEY") else 0.42,
        )
    return _client


def _common_params() -> dict[str, str]:
    params = {"tool": "target-research-agent"}
    if email := os.environ.get("NCBI_EMAIL"):
        params["email"] = email
    if api_key := os.environ.get("NCBI_API_KEY"):
        params["api_key"] = api_key
    return params


def _text(el: ET.Element | None) -> str:
    return "".join(el.itertext()).strip() if el is not None else ""


def _parse_year(article: ET.Element) -> int | None:
    pubdate = article.find(".//JournalIssue/PubDate")
    if pubdate is None:
        return None
    if (year := _text(pubdate.find("Year"))).isdigit():
        return int(year)
    if match := re.search(r"\d{4}", _text(pubdate.find("MedlineDate"))):
        return int(match.group(0))
    return None


def parse_efetch_xml(xml: str) -> list[dict[str, Any]]:
    """Parse PubMed efetch (rettype=abstract) XML into a list of article dicts."""
    root = ET.fromstring(xml)
    articles = []
    for el in root.findall(".//PubmedArticle"):
        pmid = _text(el.find(".//MedlineCitation/PMID"))
        article = el.find(".//MedlineCitation/Article")
        if article is None:
            continue

        abstract_parts = []
        for part in article.findall(".//Abstract/AbstractText"):
            label = part.get("Label")
            body = _text(part)
            abstract_parts.append(f"{label}: {body}" if label else body)

        authors = [
            f"{_text(a.find('LastName'))} {_text(a.find('Initials'))}".strip()
            for a in article.findall(".//AuthorList/Author")
            if a.find("LastName") is not None
        ]
        if len(authors) > 3:
            authors = authors[:3] + ["et al."]

        doi = None
        for eid in article.findall(".//ELocationID") + el.findall(
            ".//PubmedData/ArticleIdList/ArticleId"
        ):
            if eid.get("EIdType") == "doi" or eid.get("IdType") == "doi":
                doi = _text(eid)
                break

        articles.append(
            {
                "pmid": pmid,
                "title": _text(article.find("ArticleTitle")),
                "abstract": "\n".join(abstract_parts),
                "journal": _text(article.find(".//Journal/Title")),
                "year": _parse_year(article),
                "authors": authors,
                "doi": doi,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            }
        )
    return articles


@server.tool()
async def search_pubmed(
    query: Annotated[
        str,
        Field(min_length=1, max_length=500, description="PubMed search query (e.g. 'KRAS G12C inhibitor')"),
    ],
    max_results: Annotated[int, Field(ge=1, le=100, description="Maximum PMIDs to return")] = 20,
    min_year: Annotated[
        int | None, Field(ge=1900, description="Only include articles published in this year or later")
    ] = None,
) -> dict[str, Any]:
    """Search PubMed and return matching article IDs (PMIDs), sorted by relevance.

    Use this first to find candidate papers, then pass the PMIDs to fetch_abstracts.
    """
    params: dict[str, Any] = {
        **_common_params(),
        "db": "pubmed",
        "term": query,
        "retmode": "json",
        "retmax": max_results,
        "sort": "relevance",
    }
    if min_year is not None:
        params.update({"mindate": min_year, "maxdate": 3000, "datetype": "pdat"})
    try:
        data = await _get_client().get_json(f"{EUTILS_BASE}esearch.fcgi", params)
    except UpstreamError as exc:
        raise ToolError(
            f"PubMed unavailable after retries: {exc.detail}. "
            "Try again later or continue without PubMed evidence."
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise ToolError(
            f"PubMed rejected the request (HTTP {exc.response.status_code}): {exc}"
        ) from exc
    result = data.get("esearchresult", {})
    return {
        "query": query,
        "total_count": int(result.get("count", 0)),
        "pmids": result.get("idlist", []),
    }


@server.tool()
async def fetch_abstracts(
    pmids: Annotated[
        list[Annotated[str, Field(pattern=r"^\d{1,9}$")]],
        Field(min_length=1, max_length=50, description="PMIDs to fetch (1-50, e.g. ['12345678'])"),
    ],
) -> list[dict[str, Any]]:
    """Fetch title, abstract, journal, year, authors, and DOI for given PMIDs.

    Use after search_pubmed to read the actual abstracts of the top hits.
    """
    try:
        xml = await _get_client().get_text(
            f"{EUTILS_BASE}efetch.fcgi",
            {
                **_common_params(),
                "db": "pubmed",
                "id": ",".join(pmids),
                "retmode": "xml",
                "rettype": "abstract",
            },
        )
    except UpstreamError as exc:
        raise ToolError(
            f"PubMed unavailable after retries: {exc.detail}. "
            "Try again later or continue without PubMed evidence."
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise ToolError(
            f"PubMed rejected the request (HTTP {exc.response.status_code}): {exc}"
        ) from exc
    return parse_efetch_xml(xml)


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
