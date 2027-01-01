from unittest.mock import AsyncMock

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from target_research_agent.mcp_servers import clinicaltrials
from target_research_agent.mcp_servers._http import UpstreamError
from target_research_agent.mcp_servers.clinicaltrials import (
    build_search_params,
    parse_trial_details,
    parse_trial_search,
)

pytestmark = pytest.mark.anyio


STUDY_RECORD = {
    "protocolSection": {
        "identificationModule": {
            "nctId": "NCT04303780",
            "briefTitle": "Study to Compare AMG 510 With Docetaxel in NSCLC (CodeBreaK 200)",
            "officialTitle": "A Phase 3 Randomized Study Comparing Sotorasib With Docetaxel",
        },
        "statusModule": {
            "overallStatus": "ACTIVE_NOT_RECRUITING",
            "startDateStruct": {"date": "2020-06-04"},
            "primaryCompletionDateStruct": {"date": "2022-08-02"},
            "completionDateStruct": {"date": "2026-02-28"},
        },
        "designModule": {
            "studyType": "INTERVENTIONAL",
            "phases": ["PHASE3"],
            "designInfo": {"allocation": "RANDOMIZED"},
            "enrollmentInfo": {"count": 345},
        },
        "sponsorCollaboratorsModule": {
            "leadSponsor": {"name": "Amgen", "class": "INDUSTRY"},
        },
        "descriptionModule": {
            "briefSummary": "Compares progression-free survival of sotorasib vs docetaxel in KRAS G12C NSCLC.",
        },
        "conditionsModule": {
            "conditions": ["Non-Small Cell Lung Cancer"],
        },
        "armsInterventionsModule": {
            "interventions": [
                {"type": "DRUG", "name": "Sotorasib", "description": "960 mg orally daily"},
                {"type": "DRUG", "name": "Docetaxel", "description": "75 mg/m2 IV"},
            ]
        },
        "outcomesModule": {
            "primaryOutcomes": [
                {"measure": "Progression-Free Survival (PFS)", "timeFrame": "Up to 2 years"}
            ],
            "secondaryOutcomes": [
                {"measure": "Overall Survival (OS)", "timeFrame": "Up to 5 years"}
            ],
        },
        "eligibilityModule": {
            "sex": "ALL",
            "minimumAge": "18 Years",
            "maximumAge": "100 Years",
            "eligibilityCriteria": "Inclusion Criteria: KRAS p.G12C mutation confirmed.",
        },
    },
    "hasResults": True,
}

TERMINATED_STUDY = {
    "protocolSection": {
        "identificationModule": {
            "nctId": "NCT05000001",
            "briefTitle": "Terminated Combination Study",
        },
        "statusModule": {
            "overallStatus": "TERMINATED",
            "whyStopped": "Higher than expected hepatotoxicity in combination arm.",
        },
        "designModule": {"phases": ["PHASE1", "PHASE2"]},
        "conditionsModule": {"conditions": ["Solid Tumors"]},
        "armsInterventionsModule": {"interventions": [{"type": "DRUG", "name": "Drug X"}]},
        "sponsorCollaboratorsModule": {"leadSponsor": {"name": "BioCorp"}},
    },
    "hasResults": False,
}


def test_build_search_params_uses_advanced_phase_filter():
    params = build_search_params(
        "KRAS G12C",
        condition="NSCLC",
        intervention="sotorasib",
        statuses=["RECRUITING", "ACTIVE_NOT_RECRUITING"],
        phases=["PHASE2", "PHASE3"],
        max_results=10,
    )
    assert params["query.term"] == "KRAS G12C"
    assert params["query.cond"] == "NSCLC"
    assert params["query.intr"] == "sotorasib"
    assert params["filter.overallStatus"] == "RECRUITING,ACTIVE_NOT_RECRUITING"
    assert params["filter.advanced"] == "AREA[Phase](PHASE2 OR PHASE3)"
    assert params["pageSize"] == 10
    assert params["countTotal"] == "true"

    single_phase = build_search_params("EGFR", phases=["PHASE3"])
    assert single_phase["filter.advanced"] == "AREA[Phase]PHASE3"


def test_parse_trial_search():
    res = parse_trial_search(
        "KRAS G12C", {"totalCount": 42, "studies": [STUDY_RECORD, TERMINATED_STUDY]}
    )
    assert res["total_count"] == 42
    assert len(res["studies"]) == 2
    first = res["studies"][0]
    assert first["nct_id"] == "NCT04303780"
    assert first["phases"] == ["PHASE3"]
    assert first["interventions"] == ["Sotorasib (DRUG)", "Docetaxel (DRUG)"]
    assert first["enrollment"] == 345
    assert first["has_results"] is True
    assert first["url"] == "https://clinicaltrials.gov/study/NCT04303780"

    second = res["studies"][1]
    assert second["why_stopped"] == "Higher than expected hepatotoxicity in combination arm."


def test_parse_trial_details():
    res = parse_trial_details(STUDY_RECORD)
    assert res["nct_id"] == "NCT04303780"
    assert res["sponsor"] == "Amgen"
    assert res["sponsor_class"] == "INDUSTRY"
    assert res["allocation"] == "RANDOMIZED"
    assert res["primary_outcomes"] == [
        {"measure": "Progression-Free Survival (PFS)", "time_frame": "Up to 2 years"}
    ]
    assert res["eligibility"]["minimum_age"] == "18 Years"
    assert res["url"] == "https://clinicaltrials.gov/study/NCT04303780"


def test_parse_trial_details_missing_protocol_raises():
    with pytest.raises(ToolError, match="missing protocolSection"):
        parse_trial_details({})


def _validate(tool_name, arguments):
    tool = clinicaltrials.server._tool_manager.get_tool(tool_name)
    assert tool is not None
    return tool.fn_metadata.validate_arguments(arguments)


def test_invalid_nct_id_and_filters_rejected():
    with pytest.raises(ValidationError):
        _validate("get_trial_details", {"nct_id": "NCT123"})
    with pytest.raises(ValidationError):
        _validate("search_clinical_trials", {"query": ""})
    with pytest.raises(ValidationError):
        _validate("search_clinical_trials", {"query": "KRAS", "phases": ["PHASE9"]})
    with pytest.raises(ValidationError):
        _validate("search_clinical_trials", {"query": "KRAS", "statuses": ["BOGUS"]})


async def test_upstream_error_becomes_tool_error(monkeypatch):
    client = AsyncMock()
    client.get_json.side_effect = UpstreamError("http://x", "HTTP 503 after 4 attempts")
    monkeypatch.setattr(clinicaltrials, "_client", client)

    with pytest.raises(ToolError, match="ClinicalTrials.gov unavailable after retries: HTTP 503"):
        await clinicaltrials.search_clinical_trials("KRAS G12C")


async def test_http_404_becomes_not_found_tool_error(monkeypatch):
    req = httpx.Request("GET", "https://clinicaltrials.gov/api/v2/studies/NCT00000000")
    resp = httpx.Response(404, request=req)
    client = AsyncMock()
    client.get_json.side_effect = httpx.HTTPStatusError("not found", request=req, response=resp)
    monkeypatch.setattr(clinicaltrials, "_client", client)

    with pytest.raises(ToolError, match="Clinical trial not found"):
        await clinicaltrials.get_trial_details("NCT00000000")


@pytest.mark.network
async def test_real_clinicaltrials_search_and_details():
    res = await clinicaltrials.search_clinical_trials(
        "KRAS G12C", phases=["PHASE3"], max_results=3
    )
    assert res["total_count"] > 0
    assert res["studies"]
    nct_id = res["studies"][0]["nct_id"]
    details = await clinicaltrials.get_trial_details(nct_id)
    assert details["nct_id"] == nct_id
    assert details["brief_title"]
