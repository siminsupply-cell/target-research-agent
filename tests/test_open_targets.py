from unittest.mock import AsyncMock

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from target_research_agent.mcp_servers import open_targets
from target_research_agent.mcp_servers._http import UpstreamError
from target_research_agent.mcp_servers.open_targets import (
    parse_target_diseases,
    parse_target_profile,
    parse_target_search,
)

pytestmark = pytest.mark.anyio


SEARCH_DATA = {
    "search": {
        "total": 2,
        "hits": [
            {
                "id": "ENSG00000133703",
                "name": "KRAS",
                "score": 145.67891,
                "object": {
                    "id": "ENSG00000133703",
                    "approvedSymbol": "KRAS",
                    "approvedName": "KRAS proto-oncogene, GTPase",
                    "biotype": "protein_coding",
                },
            }
        ],
    }
}

PROFILE_DATA = {
    "target": {
        "id": "ENSG00000133703",
        "approvedSymbol": "KRAS",
        "approvedName": "KRAS proto-oncogene, GTPase",
        "biotype": "protein_coding",
        "functionDescriptions": ["Ras proteins bind GDP/GTP and possess intrinsic GTPase activity."],
        "tractability": [
            {"label": "Approved Drug", "modality": "SM", "value": True},
            {"label": "High-Quality Ligand", "modality": "SM", "value": True},
            {"label": "Clinical Precedence", "modality": "AB", "value": False},
        ],
        "safetyLiabilities": [
            {
                "event": "hepatotoxicity",
                "eventId": "EFO_0004228",
                "effects": [{"direction": "Inhibition", "dosing": "chronic"}],
                "datasource": "ToxCast",
                "literature": "31658955",
            }
        ],
    }
}

DISEASES_DATA = {
    "target": {
        "id": "ENSG00000133703",
        "approvedSymbol": "KRAS",
        "associatedDiseases": {
            "count": 120,
            "rows": [
                {
                    "score": 0.89123,
                    "disease": {"id": "EFO_0003060", "name": "non-small cell lung carcinoma"},
                    "datasourceScores": [
                        {"id": "chembl", "score": 0.9},
                        {"id": "cancer_gene_census", "score": 0.95},
                    ],
                }
            ],
        },
    }
}


def test_parse_target_search():
    res = parse_target_search("KRAS", SEARCH_DATA)
    assert res["query"] == "KRAS"
    assert res["total"] == 2
    assert res["hits"] == [
        {
            "ensembl_id": "ENSG00000133703",
            "symbol": "KRAS",
            "name": "KRAS proto-oncogene, GTPase",
            "biotype": "protein_coding",
            "score": 145.6789,
        }
    ]


def test_parse_target_profile():
    res = parse_target_profile(PROFILE_DATA)
    assert res["ensembl_id"] == "ENSG00000133703"
    assert res["symbol"] == "KRAS"
    assert res["tractability"] == {"SM": ["Approved Drug", "High-Quality Ligand"]}
    assert len(res["safety_liabilities"]) == 1
    assert res["safety_liabilities"][0]["event"] == "hepatotoxicity"
    assert res["url"] == "https://platform.opentargets.org/target/ENSG00000133703"


def test_parse_target_profile_missing_raises():
    with pytest.raises(ToolError, match="Target not found"):
        parse_target_profile({"target": None})


def test_parse_target_diseases_sorts_sources():
    res = parse_target_diseases(DISEASES_DATA)
    assert res["total_count"] == 120
    assert len(res["diseases"]) == 1
    disease = res["diseases"][0]
    assert disease["disease_id"] == "EFO_0003060"
    assert disease["score"] == 0.8912
    assert [s["id"] for s in disease["top_sources"]] == ["cancer_gene_census", "chembl"]


def _validate(tool_name, arguments):
    tool = open_targets.server._tool_manager.get_tool(tool_name)
    assert tool is not None
    return tool.fn_metadata.validate_arguments(arguments)


def test_invalid_ensembl_id_rejected():
    with pytest.raises(ValidationError):
        _validate("get_target_profile", {"ensembl_id": "KRAS"})
    with pytest.raises(ValidationError):
        _validate("get_target_diseases", {"ensembl_id": "ENSG123"})


def test_empty_query_rejected():
    with pytest.raises(ValidationError):
        _validate("resolve_target", {"query": ""})


async def test_upstream_error_becomes_tool_error(monkeypatch):
    client = AsyncMock()
    client.post_json.side_effect = UpstreamError("http://x", "HTTP 503 after 4 attempts")
    monkeypatch.setattr(open_targets, "_client", client)

    with pytest.raises(ToolError, match="Open Targets unavailable after retries: HTTP 503"):
        await open_targets.resolve_target("KRAS")


async def test_graphql_error_becomes_tool_error(monkeypatch):
    client = AsyncMock()
    client.post_json.return_value = {"errors": [{"message": "Unknown field foo"}]}
    monkeypatch.setattr(open_targets, "_client", client)

    with pytest.raises(ToolError, match="Open Targets GraphQL error: Unknown field foo"):
        await open_targets.resolve_target("KRAS")


@pytest.mark.network
async def test_real_resolve_and_profile():
    search = await open_targets.resolve_target("KRAS", max_results=3)
    assert search["hits"]
    top = search["hits"][0]
    assert top["symbol"] == "KRAS"
    profile = await open_targets.get_target_profile(top["ensembl_id"])
    assert profile["symbol"] == "KRAS"
    diseases = await open_targets.get_target_diseases(top["ensembl_id"], max_results=5)
    assert diseases["diseases"]
