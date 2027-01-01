"""ClinicalTrials.gov MCP server backed by its public REST API v2."""

from typing import Annotated, Any, Literal

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ._http import CachedHttpClient, UpstreamError

CT_BASE = "https://clinicaltrials.gov/api/v2"
NCT_ID_PATTERN = r"^NCT\d{8}$"

TrialStatus = Literal[
    "RECRUITING",
    "NOT_YET_RECRUITING",
    "ACTIVE_NOT_RECRUITING",
    "ENROLLING_BY_INVITATION",
    "COMPLETED",
    "SUSPENDED",
    "TERMINATED",
    "WITHDRAWN",
    "UNKNOWN",
]

TrialPhase = Literal[
    "EARLY_PHASE1",
    "PHASE1",
    "PHASE2",
    "PHASE3",
    "PHASE4",
    "NA",
]

server = MCPServer("clinicaltrials")

_client: CachedHttpClient | None = None


def _get_client() -> CachedHttpClient:
    global _client
    if _client is None:
        _client = CachedHttpClient(min_interval=0.2)
    return _client


async def _get_json(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    url = f"{CT_BASE}/{path.lstrip('/')}"
    try:
        return await _get_client().get_json(url, params=params)
    except UpstreamError as exc:
        raise ToolError(
            f"ClinicalTrials.gov unavailable after retries: {exc.detail}. "
            "Try again later or continue without ClinicalTrials.gov evidence."
        ) from exc
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            raise ToolError(f"Clinical trial not found ({path}).") from exc
        raise ToolError(
            f"ClinicalTrials.gov rejected the request (HTTP {exc.response.status_code}): {exc}"
        ) from exc


def build_search_params(
    query: str,
    *,
    condition: str | None = None,
    intervention: str | None = None,
    statuses: list[TrialStatus] | None = None,
    phases: list[TrialPhase] | None = None,
    max_results: int = 15,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "query.term": query,
        "pageSize": max_results,
        "countTotal": "true",
    }
    if condition:
        params["query.cond"] = condition
    if intervention:
        params["query.intr"] = intervention
    if statuses:
        params["filter.overallStatus"] = ",".join(statuses)
    if phases:
        if len(phases) == 1:
            params["filter.advanced"] = f"AREA[Phase]{phases[0]}"
        else:
            params["filter.advanced"] = f"AREA[Phase]({' OR '.join(phases)})"
    return params


def parse_study_summary(study: dict[str, Any]) -> dict[str, Any]:
    proto = study.get("protocolSection") or {}
    ident = proto.get("identificationModule") or {}
    status_mod = proto.get("statusModule") or {}
    design = proto.get("designModule") or {}
    conds = proto.get("conditionsModule") or {}
    arms = proto.get("armsInterventionsModule") or {}
    sponsor_mod = proto.get("sponsorCollaboratorsModule") or {}

    nct_id = str(ident.get("nctId") or "")
    interventions = []
    for intr in (arms.get("interventions") or [])[:10]:
        name = intr.get("name")
        if not name:
            continue
        itype = intr.get("type")
        interventions.append(f"{name} ({itype})" if itype else str(name))

    entry: dict[str, Any] = {
        "nct_id": nct_id,
        "title": ident.get("briefTitle") or ident.get("officialTitle"),
        "status": status_mod.get("overallStatus"),
        "phases": design.get("phases") or [],
        "conditions": (conds.get("conditions") or [])[:8],
        "interventions": interventions,
        "sponsor": (sponsor_mod.get("leadSponsor") or {}).get("name"),
        "enrollment": (design.get("enrollmentInfo") or {}).get("count"),
        "start_date": (status_mod.get("startDateStruct") or {}).get("date"),
        "primary_completion_date": (
            status_mod.get("primaryCompletionDateStruct") or {}
        ).get("date"),
        "has_results": bool(study.get("hasResults")),
        "url": f"https://clinicaltrials.gov/study/{nct_id}",
    }
    if why_stopped := status_mod.get("whyStopped"):
        entry["why_stopped"] = why_stopped
    return entry


def parse_trial_search(query: str, data: dict[str, Any]) -> dict[str, Any]:
    raw_studies = data.get("studies") or []
    studies = [
        summary
        for s in raw_studies
        if (summary := parse_study_summary(s)) and summary["nct_id"]
    ]
    total = data.get("totalCount")
    return {
        "query": query,
        "total_count": int(total) if total is not None else len(studies),
        "studies": studies,
    }


def parse_trial_details(study: dict[str, Any]) -> dict[str, Any]:
    proto = study.get("protocolSection")
    if not isinstance(proto, dict):
        raise ToolError("Clinical trial record is missing protocolSection.")

    ident = proto.get("identificationModule") or {}
    nct_id = str(ident.get("nctId") or "")
    if not nct_id:
        raise ToolError("Clinical trial record is missing nctId.")

    status_mod = proto.get("statusModule") or {}
    design = proto.get("designModule") or {}
    design_info = design.get("designInfo") or {}
    desc = proto.get("descriptionModule") or {}
    conds = proto.get("conditionsModule") or {}
    arms = proto.get("armsInterventionsModule") or {}
    outcomes = proto.get("outcomesModule") or {}
    elig = proto.get("eligibilityModule") or {}
    sponsor_mod = proto.get("sponsorCollaboratorsModule") or {}
    lead_sponsor = sponsor_mod.get("leadSponsor") or {}

    interventions = [
        {
            "name": intr.get("name"),
            "type": intr.get("type"),
            "description": (intr.get("description") or "")[:300] or None,
        }
        for intr in (arms.get("interventions") or [])[:15]
        if intr.get("name")
    ]

    primary_outcomes = [
        {
            "measure": o.get("measure"),
            "time_frame": o.get("timeFrame"),
        }
        for o in (outcomes.get("primaryOutcomes") or [])[:5]
        if o.get("measure")
    ]

    secondary_outcomes = [
        {
            "measure": o.get("measure"),
            "time_frame": o.get("timeFrame"),
        }
        for o in (outcomes.get("secondaryOutcomes") or [])[:5]
        if o.get("measure")
    ]

    criteria = elig.get("eligibilityCriteria")
    if isinstance(criteria, str) and len(criteria) > 1000:
        criteria = criteria[:1000] + "..."

    brief_summary = desc.get("briefSummary")
    if isinstance(brief_summary, str) and len(brief_summary) > 1500:
        brief_summary = brief_summary[:1500] + "..."

    result: dict[str, Any] = {
        "nct_id": nct_id,
        "brief_title": ident.get("briefTitle"),
        "official_title": ident.get("officialTitle"),
        "status": status_mod.get("overallStatus"),
        "why_stopped": status_mod.get("whyStopped"),
        "phases": design.get("phases") or [],
        "study_type": design.get("studyType"),
        "allocation": design_info.get("allocation"),
        "sponsor": lead_sponsor.get("name"),
        "sponsor_class": lead_sponsor.get("class"),
        "enrollment": (design.get("enrollmentInfo") or {}).get("count"),
        "start_date": (status_mod.get("startDateStruct") or {}).get("date"),
        "primary_completion_date": (
            status_mod.get("primaryCompletionDateStruct") or {}
        ).get("date"),
        "completion_date": (status_mod.get("completionDateStruct") or {}).get("date"),
        "conditions": conds.get("conditions") or [],
        "interventions": interventions,
        "brief_summary": brief_summary,
        "primary_outcomes": primary_outcomes,
        "secondary_outcomes": secondary_outcomes,
        "eligibility": {
            "sex": elig.get("sex"),
            "minimum_age": elig.get("minimumAge"),
            "maximum_age": elig.get("maximumAge"),
            "criteria": criteria,
        },
        "has_results": bool(study.get("hasResults")),
        "url": f"https://clinicaltrials.gov/study/{nct_id}",
    }
    return result


@server.tool()
async def search_clinical_trials(
    query: Annotated[
        str,
        Field(
            min_length=1,
            max_length=300,
            description="Search terms (e.g. 'KRAS G12C', 'sotorasib', 'EGFR exon 20')",
        ),
    ],
    condition: Annotated[
        str | None,
        Field(max_length=200, description="Optional disease/cancer filter (e.g. 'NSCLC')"),
    ] = None,
    intervention: Annotated[
        str | None,
        Field(max_length=200, description="Optional drug/intervention filter (e.g. 'adagrasib')"),
    ] = None,
    statuses: Annotated[
        list[TrialStatus] | None,
        Field(description="Optional recruitment status filter (e.g. ['RECRUITING', 'ACTIVE_NOT_RECRUITING'])"),
    ] = None,
    phases: Annotated[
        list[TrialPhase] | None,
        Field(description="Optional trial phase filter (e.g. ['PHASE2', 'PHASE3'])"),
    ] = None,
    max_results: Annotated[int, Field(ge=1, le=50, description="Maximum studies to return")] = 15,
) -> dict[str, Any]:
    """Search ClinicalTrials.gov for clinical trials matching a target, drug, or condition.

    Returns NCT IDs, phases, status, interventions, conditions, sponsor, and enrollment.
    Use get_trial_details on pivotal NCT IDs when you need endpoints, design, or termination reasons.
    """
    params = build_search_params(
        query,
        condition=condition,
        intervention=intervention,
        statuses=statuses,
        phases=phases,
        max_results=max_results,
    )
    data = await _get_json("studies", params=params)
    return parse_trial_search(query, data)


@server.tool()
async def get_trial_details(
    nct_id: Annotated[
        str,
        Field(pattern=NCT_ID_PATTERN, description="ClinicalTrials.gov NCT ID (e.g. 'NCT04303780')"),
    ],
) -> dict[str, Any]:
    """Fetch full protocol summary, endpoints, interventions, eligibility, and stop reason for one trial."""
    data = await _get_json(f"studies/{nct_id}")
    return parse_trial_details(data)


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
