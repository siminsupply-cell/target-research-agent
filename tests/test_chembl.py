from unittest.mock import AsyncMock

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from target_research_agent.mcp_servers import chembl
from target_research_agent.mcp_servers._http import UpstreamError
from target_research_agent.mcp_servers.chembl import (
    parse_molecule_details,
    parse_target_drugs,
    parse_target_search,
)

pytestmark = pytest.mark.anyio


TARGET_SEARCH_DATA = {
    "page_meta": {"total_count": 3},
    "targets": [
        {
            "target_chembl_id": "CHEMBL999001",
            "pref_name": "GTPase KRas",
            "target_type": "SINGLE PROTEIN",
            "organism": "Mus musculus",
            "target_components": [
                {
                    "target_component_synonyms": [
                        {"component_synonym": "Kras", "syn_type": "GENE_SYMBOL"}
                    ]
                }
            ],
        },
        {
            "target_chembl_id": "CHEMBL2189122",
            "pref_name": "RAS family",
            "target_type": "PROTEIN FAMILY",
            "organism": "Homo sapiens",
            "target_components": [],
        },
        {
            "target_chembl_id": "CHEMBL2189121",
            "pref_name": "GTPase KRas",
            "target_type": "SINGLE PROTEIN",
            "organism": "Homo sapiens",
            "target_components": [
                {
                    "target_component_synonyms": [
                        {"component_synonym": "KRAS", "syn_type": "GENE_SYMBOL"},
                        {"component_synonym": "KRAS2", "syn_type": "GENE_SYMBOL"},
                    ]
                }
            ],
        },
    ],
}

MECHANISMS_DATA = {
    "mechanisms": [
        {
            "molecule_chembl_id": "CHEMBL4297436",
            "target_chembl_id": "CHEMBL2189121",
            "action_type": "INHIBITOR",
            "mechanism_of_action": "GTPase KRas G12C inhibitor",
            "direct_interaction": 1,
            "max_phase": 4,
        },
        {
            "molecule_chembl_id": "CHEMBL5000001",
            "target_chembl_id": "CHEMBL2189121",
            "action_type": "INHIBITOR",
            "mechanism_of_action": "GTPase KRas inhibitor",
            "direct_interaction": 1,
            "max_phase": 2,
        },
    ]
}

MOLECULES_BY_ID = {
    "CHEMBL4297436": {
        "molecule_chembl_id": "CHEMBL4297436",
        "pref_name": "SOTORASIB",
        "molecule_type": "Small molecule",
        "max_phase": "4.0",
        "first_approval": 2021,
        "oral": True,
        "parenteral": False,
        "black_box_warning": 0,
        "withdrawn_flag": False,
        "indication_class": "Antineoplastic",
        "molecule_synonyms": [
            {"molecule_synonym": "Lumakras"},
            {"molecule_synonym": "AMG 510"},
            {"molecule_synonym": "lumakras"},
        ],
        "molecule_properties": {
            "full_mwt": "560.60",
            "full_molformula": "C30H30F2N6O3",
            "alogp": "4.41",
            "num_ro5_violations": 1,
        },
    },
    "CHEMBL5000001": {
        "molecule_chembl_id": "CHEMBL5000001",
        "pref_name": "TEST-KRAS-INHIBITOR",
        "molecule_type": "Small molecule",
        "max_phase": "2.0",
        "first_approval": None,
        "oral": True,
        "black_box_warning": 0,
        "withdrawn_flag": False,
    },
}

INDICATIONS_BY_ID = {
    "CHEMBL4297436": [
        {
            "molecule_chembl_id": "CHEMBL4297436",
            "efo_term": "non-small cell lung carcinoma",
            "efo_id": "EFO:0003060",
            "max_phase_for_ind": 4,
        },
        {
            "molecule_chembl_id": "CHEMBL4297436",
            "efo_term": "non-small cell lung carcinoma",
            "efo_id": "EFO:0003060",
            "max_phase_for_ind": 3,
        },
        {
            "molecule_chembl_id": "CHEMBL4297436",
            "efo_term": "colorectal carcinoma",
            "efo_id": "EFO:0005842",
            "max_phase_for_ind": 3,
        },
    ]
}


def test_parse_target_search_filters_organism_and_ranks_single_protein():
    res = parse_target_search("KRAS", TARGET_SEARCH_DATA, organism="Homo sapiens", max_results=5)
    assert res["total"] == 3
    # Human exact-symbol SINGLE PROTEIN ranks first; mouse target filtered out.
    assert [t["target_chembl_id"] for t in res["targets"]] == ["CHEMBL2189121", "CHEMBL2189122"]
    top = res["targets"][0]
    assert top["gene_symbols"] == ["KRAS", "KRAS2"]
    assert top["url"] == "https://www.ebi.ac.uk/chembl/target_report_card/CHEMBL2189121/"


def test_parse_target_drugs_joins_and_filters_min_phase():
    all_drugs = parse_target_drugs(
        "CHEMBL2189121", MECHANISMS_DATA, MOLECULES_BY_ID, INDICATIONS_BY_ID
    )
    assert all_drugs["total_count"] == 2
    assert [d["molecule_chembl_id"] for d in all_drugs["drugs"]] == [
        "CHEMBL4297436",
        "CHEMBL5000001",
    ]
    sotorasib = all_drugs["drugs"][0]
    assert sotorasib["pref_name"] == "SOTORASIB"
    assert sotorasib["max_phase"] == 4
    assert sotorasib["first_approval"] == 2021
    assert sotorasib["black_box_warning"] is False
    # Deduplicated indications keeping highest phase
    assert sotorasib["indications"] == [
        {
            "indication": "non-small cell lung carcinoma",
            "efo_id": "EFO:0003060",
            "max_phase": 4,
        },
        {
            "indication": "colorectal carcinoma",
            "efo_id": "EFO:0005842",
            "max_phase": 3,
        },
    ]

    approved_only = parse_target_drugs(
        "CHEMBL2189121", MECHANISMS_DATA, MOLECULES_BY_ID, INDICATIONS_BY_ID, min_phase=4
    )
    assert approved_only["total_count"] == 1
    assert approved_only["drugs"][0]["molecule_chembl_id"] == "CHEMBL4297436"


def test_parse_molecule_details():
    res = parse_molecule_details(
        MOLECULES_BY_ID["CHEMBL4297436"],
        {"mechanisms": [MECHANISMS_DATA["mechanisms"][0]]},
        {"drug_indications": INDICATIONS_BY_ID["CHEMBL4297436"]},
    )
    assert res["molecule_chembl_id"] == "CHEMBL4297436"
    assert res["synonyms"] == ["Lumakras", "AMG 510"]
    assert res["properties"]["full_molformula"] == "C30H30F2N6O3"
    assert len(res["mechanisms"]) == 1
    assert len(res["indications"]) == 2
    assert res["url"] == "https://www.ebi.ac.uk/chembl/compound_report_card/CHEMBL4297436/"


def _validate(tool_name, arguments):
    tool = chembl.server._tool_manager.get_tool(tool_name)
    assert tool is not None
    return tool.fn_metadata.validate_arguments(arguments)


def test_invalid_chembl_ids_rejected():
    with pytest.raises(ValidationError):
        _validate("get_target_drugs", {"target_chembl_id": "KRAS"})
    with pytest.raises(ValidationError):
        _validate("get_molecule_details", {"molecule_chembl_id": "CHEMBL_BAD"})


def test_empty_query_and_phase_bounds_rejected():
    with pytest.raises(ValidationError):
        _validate("search_chembl_targets", {"query": ""})
    with pytest.raises(ValidationError):
        _validate("get_target_drugs", {"target_chembl_id": "CHEMBL2189121", "min_phase": 5})


async def test_upstream_error_becomes_tool_error(monkeypatch):
    client = AsyncMock()
    client.get_json.side_effect = UpstreamError("http://x", "HTTP 503 after 4 attempts")
    monkeypatch.setattr(chembl, "_client", client)

    with pytest.raises(ToolError, match="ChEMBL unavailable after retries: HTTP 503"):
        await chembl.search_chembl_targets("KRAS")


async def test_http_404_becomes_not_found_tool_error(monkeypatch):
    req = httpx.Request("GET", "https://www.ebi.ac.uk/chembl/api/data/molecule/CHEMBL0.json")
    resp = httpx.Response(404, request=req)
    client = AsyncMock()
    client.get_json.side_effect = httpx.HTTPStatusError("not found", request=req, response=resp)
    monkeypatch.setattr(chembl, "_client", client)

    with pytest.raises(ToolError, match="ChEMBL record not found"):
        await chembl.get_molecule_details("CHEMBL0")


async def test_get_target_drugs_batches_requests(monkeypatch):
    calls: list[tuple[str, dict | None]] = []

    async def fake_get_json(url, params=None):
        calls.append((url, params))
        if url.endswith("mechanism.json"):
            return MECHANISMS_DATA
        if url.endswith("molecule.json"):
            return {"molecules": list(MOLECULES_BY_ID.values())}
        if url.endswith("drug_indication.json"):
            return {"drug_indications": INDICATIONS_BY_ID["CHEMBL4297436"]}
        raise AssertionError(f"Unexpected URL: {url}")

    client = AsyncMock()
    client.get_json.side_effect = fake_get_json
    monkeypatch.setattr(chembl, "_client", client)

    res = await chembl.get_target_drugs("CHEMBL2189121", min_phase=4)
    assert res["total_count"] == 1
    assert res["drugs"][0]["pref_name"] == "SOTORASIB"
    assert len(calls) == 3
    # Indications fetched only for the surviving min_phase=4 drug.
    assert calls[2][1]["molecule_chembl_id__in"] == "CHEMBL4297436"


@pytest.mark.network
async def test_real_chembl_kras_lookup():
    targets = await chembl.search_chembl_targets("KRAS", max_results=3)
    assert targets["targets"]
    top_id = targets["targets"][0]["target_chembl_id"]
    drugs = await chembl.get_target_drugs(top_id, min_phase=4, max_results=10)
    assert drugs["drugs"]
    first_mol = drugs["drugs"][0]["molecule_chembl_id"]
    details = await chembl.get_molecule_details(first_mol)
    assert details["molecule_chembl_id"] == first_mol
