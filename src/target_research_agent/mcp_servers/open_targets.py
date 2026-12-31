"""Open Targets Platform MCP server backed by its public GraphQL API."""

from typing import Annotated, Any

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ._http import CachedHttpClient, UpstreamError

GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"
ENSEMBL_ID_PATTERN = r"^ENSG\d{11}$"

server = MCPServer("open_targets")

_client: CachedHttpClient | None = None


def _get_client() -> CachedHttpClient:
    global _client
    if _client is None:
        _client = CachedHttpClient(min_interval=0.1)
    return _client


_SEARCH_QUERY = """
query SearchTarget($query: String!, $size: Int!) {
  search(queryString: $query, entityNames: ["target"], page: { index: 0, size: $size }) {
    total
    hits {
      id
      name
      score
      object {
        ... on Target {
          id
          approvedSymbol
          approvedName
          biotype
        }
      }
    }
  }
}
"""

_PROFILE_QUERY = """
query TargetProfile($ensemblId: String!) {
  target(ensemblId: $ensemblId) {
    id
    approvedSymbol
    approvedName
    biotype
    functionDescriptions
    tractability {
      label
      modality
      value
    }
    safetyLiabilities {
      event
      eventId
      effects {
        direction
        dosing
      }
      datasource
      literature
    }
  }
}
"""

_DISEASES_QUERY = """
query TargetDiseases($ensemblId: String!, $size: Int!) {
  target(ensemblId: $ensemblId) {
    id
    approvedSymbol
    associatedDiseases(page: { index: 0, size: $size }) {
      count
      rows {
        score
        disease {
          id
          name
        }
        datasourceScores {
          id
          score
        }
      }
    }
  }
}
"""


async def _graphql(query: str, variables: dict[str, Any]) -> dict[str, Any]:
    try:
        payload = await _get_client().post_json(
            GRAPHQL_URL, {"query": query, "variables": variables}
        )
    except UpstreamError as exc:
        raise ToolError(
            f"Open Targets unavailable after retries: {exc.detail}. "
            "Try again later or continue without Open Targets evidence."
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise ToolError(
            f"Open Targets rejected the request (HTTP {exc.response.status_code}): {exc}"
        ) from exc
    if errors := payload.get("errors"):
        messages = "; ".join(str(err.get("message", err)) for err in errors)
        raise ToolError(f"Open Targets GraphQL error: {messages}")
    return payload.get("data") or {}


def parse_target_search(query: str, data: dict[str, Any]) -> dict[str, Any]:
    search = data.get("search") or {}
    hits = []
    for hit in search.get("hits") or []:
        obj = hit.get("object") or {}
        ensembl_id = obj.get("id") or hit.get("id")
        if not ensembl_id:
            continue
        hits.append(
            {
                "ensembl_id": ensembl_id,
                "symbol": obj.get("approvedSymbol") or hit.get("name"),
                "name": obj.get("approvedName") or hit.get("name"),
                "biotype": obj.get("biotype"),
                "score": round(float(hit["score"]), 4) if hit.get("score") is not None else None,
            }
        )
    return {
        "query": query,
        "total": int(search.get("total") or 0),
        "hits": hits,
    }


def parse_target_profile(data: dict[str, Any]) -> dict[str, Any]:
    target = data.get("target")
    if not target:
        raise ToolError("Target not found in Open Targets.")

    tractability: dict[str, list[str]] = {}
    for item in target.get("tractability") or []:
        if item.get("value"):
            modality = str(item.get("modality") or "other")
            label = str(item.get("label") or "")
            if label:
                tractability.setdefault(modality, []).append(label)

    safety = []
    for item in target.get("safetyLiabilities") or []:
        effects = [
            {"direction": e.get("direction"), "dosing": e.get("dosing")}
            for e in (item.get("effects") or [])
        ]
        safety.append(
            {
                "event": item.get("event"),
                "event_id": item.get("eventId"),
                "effects": effects,
                "datasource": item.get("datasource"),
                "literature": item.get("literature"),
            }
        )

    ensembl_id = target["id"]
    return {
        "ensembl_id": ensembl_id,
        "symbol": target.get("approvedSymbol"),
        "name": target.get("approvedName"),
        "biotype": target.get("biotype"),
        "function_descriptions": target.get("functionDescriptions") or [],
        "tractability": tractability,
        "safety_liabilities": safety,
        "url": f"https://platform.opentargets.org/target/{ensembl_id}",
    }


def parse_target_diseases(data: dict[str, Any]) -> dict[str, Any]:
    target = data.get("target")
    if not target:
        raise ToolError("Target not found in Open Targets.")

    assoc = target.get("associatedDiseases") or {}
    diseases = []
    for row in assoc.get("rows") or []:
        disease = row.get("disease") or {}
        sources = sorted(
            (
                {"id": s["id"], "score": round(float(s["score"]), 4)}
                for s in (row.get("datasourceScores") or [])
                if s.get("score") is not None
            ),
            key=lambda s: s["score"],
            reverse=True,
        )
        diseases.append(
            {
                "disease_id": disease.get("id"),
                "disease_name": disease.get("name"),
                "score": round(float(row["score"]), 4) if row.get("score") is not None else None,
                "top_sources": sources[:5],
            }
        )

    return {
        "ensembl_id": target["id"],
        "symbol": target.get("approvedSymbol"),
        "total_count": int(assoc.get("count") or 0),
        "diseases": diseases,
    }


@server.tool()
async def resolve_target(
    query: Annotated[
        str,
        Field(min_length=1, max_length=200, description="Gene symbol, alias, or target name (e.g. 'KRAS', 'HER2')"),
    ],
    max_results: Annotated[int, Field(ge=1, le=20, description="Maximum target hits to return")] = 5,
) -> dict[str, Any]:
    """Resolve a target or gene name in Open Targets and return matching Ensembl IDs.

    Use this first to validate a target name and obtain its canonical Ensembl ID (ENSG...).
    """
    data = await _graphql(_SEARCH_QUERY, {"query": query, "size": max_results})
    return parse_target_search(query, data)


@server.tool()
async def get_target_profile(
    ensembl_id: Annotated[
        str,
        Field(pattern=ENSEMBL_ID_PATTERN, description="Ensembl gene ID (e.g. 'ENSG00000133703')"),
    ],
) -> dict[str, Any]:
    """Fetch biology summary, druggability (tractability), and safety liabilities for a target."""
    data = await _graphql(_PROFILE_QUERY, {"ensemblId": ensembl_id})
    return parse_target_profile(data)


@server.tool()
async def get_target_diseases(
    ensembl_id: Annotated[
        str,
        Field(pattern=ENSEMBL_ID_PATTERN, description="Ensembl gene ID (e.g. 'ENSG00000133703')"),
    ],
    max_results: Annotated[int, Field(ge=1, le=50, description="Maximum associated diseases to return")] = 15,
) -> dict[str, Any]:
    """Fetch top diseases (including cancer types) associated with a target and their evidence scores."""
    data = await _graphql(_DISEASES_QUERY, {"ensemblId": ensembl_id, "size": max_results})
    return parse_target_diseases(data)


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
