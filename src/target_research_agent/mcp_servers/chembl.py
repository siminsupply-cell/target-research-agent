"""ChEMBL MCP server backed by the EMBL-EBI ChEMBL REST API."""

from typing import Annotated, Any

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ._http import CachedHttpClient, UpstreamError

CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"
CHEMBL_ID_PATTERN = r"^CHEMBL\d+$"
_BATCH_SIZE = 40

server = MCPServer("chembl")

_client: CachedHttpClient | None = None


def _get_client() -> CachedHttpClient:
    global _client
    if _client is None:
        _client = CachedHttpClient(min_interval=0.15)
    return _client


async def _get_json(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    url = f"{CHEMBL_BASE}/{path.lstrip('/')}"
    try:
        return await _get_client().get_json(url, params=params)
    except UpstreamError as exc:
        raise ToolError(
            f"ChEMBL unavailable after retries: {exc.detail}. "
            "Try again later or continue without ChEMBL evidence."
        ) from exc
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            raise ToolError(f"ChEMBL record not found ({path}).") from exc
        raise ToolError(
            f"ChEMBL rejected the request (HTTP {exc.response.status_code}): {exc}"
        ) from exc


def _parse_phase(value: Any) -> int | float | None:
    if value is None or value == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return int(num) if num.is_integer() else num


def _extract_gene_symbols(target: dict[str, Any]) -> list[str]:
    symbols: list[str] = []
    seen: set[str] = set()
    for comp in target.get("target_components") or []:
        for syn in comp.get("target_component_synonyms") or []:
            if syn.get("syn_type") == "GENE_SYMBOL" and (name := syn.get("component_synonym")):
                key = str(name).upper()
                if key not in seen:
                    seen.add(key)
                    symbols.append(str(name))
    return symbols


def parse_target_search(
    query: str,
    data: dict[str, Any],
    *,
    organism: str | None = "Homo sapiens",
    max_results: int = 5,
) -> dict[str, Any]:
    raw_targets = data.get("targets") or []
    total = int((data.get("page_meta") or {}).get("total_count") or len(raw_targets))

    candidates = raw_targets
    if organism:
        org_lower = organism.strip().lower()
        filtered = [t for t in raw_targets if str(t.get("organism") or "").lower() == org_lower]
        if filtered:
            candidates = filtered

    q_upper = query.strip().upper()
    base_upper = q_upper.split()[0] if q_upper else ""

    ranked: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
    for idx, t in enumerate(candidates):
        tid = t.get("target_chembl_id")
        if not tid:
            continue
        symbols = _extract_gene_symbols(t)
        upper_symbols = {s.upper() for s in symbols}
        exact_symbol = 0 if (q_upper in upper_symbols or base_upper in upper_symbols) else 1
        single_protein = 0 if t.get("target_type") == "SINGLE PROTEIN" else 1
        ranked.append(
            (
                (exact_symbol, single_protein, idx),
                {
                    "target_chembl_id": str(tid),
                    "pref_name": t.get("pref_name"),
                    "target_type": t.get("target_type"),
                    "organism": t.get("organism"),
                    "gene_symbols": symbols[:5],
                    "url": f"https://www.ebi.ac.uk/chembl/target_report_card/{tid}/",
                },
            )
        )

    ranked.sort(key=lambda item: item[0])
    return {
        "query": query,
        "total": total,
        "targets": [entry for _, entry in ranked[:max_results]],
    }


def _dedup_indications(raw: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    best_by_name: dict[str, dict[str, Any]] = {}
    for item in raw:
        name = item.get("efo_term") or item.get("mesh_heading") or item.get("indication")
        if not name:
            continue
        phase = _parse_phase(item.get("max_phase_for_ind"))
        key = str(name).lower()
        existing = best_by_name.get(key)
        existing_phase = existing["max_phase"] if existing else None
        if existing is None or ((phase or -1) > (existing_phase or -1)):
            best_by_name[key] = {
                "indication": str(name),
                "efo_id": item.get("efo_id"),
                "max_phase": phase,
            }
    ordered = sorted(
        best_by_name.values(),
        key=lambda x: (-(x["max_phase"] if x["max_phase"] is not None else -1), x["indication"]),
    )
    return ordered[:limit]


def parse_target_drugs(
    target_chembl_id: str,
    mechanisms_data: dict[str, Any],
    molecules_by_id: dict[str, dict[str, Any]],
    indications_by_id: dict[str, list[dict[str, Any]]],
    *,
    min_phase: int | None = None,
    max_results: int = 20,
) -> dict[str, Any]:
    grouped: dict[str, dict[str, Any]] = {}
    for mech in mechanisms_data.get("mechanisms") or []:
        mol_id = mech.get("molecule_chembl_id")
        if not mol_id:
            continue
        mol_id = str(mol_id)
        entry = grouped.setdefault(
            mol_id,
            {
                "actions": [],
                "mechanisms": [],
                "mech_phase": None,
                "direct_interaction": None,
            },
        )
        if (act := mech.get("action_type")) and act not in entry["actions"]:
            entry["actions"].append(str(act))
        if (moa := mech.get("mechanism_of_action")) and moa not in entry["mechanisms"]:
            entry["mechanisms"].append(str(moa))
        mech_phase = _parse_phase(mech.get("max_phase"))
        if mech_phase is not None and (
            entry["mech_phase"] is None or mech_phase > entry["mech_phase"]
        ):
            entry["mech_phase"] = mech_phase
        if mech.get("direct_interaction") is not None:
            entry["direct_interaction"] = bool(mech["direct_interaction"])

    drugs: list[dict[str, Any]] = []
    for mol_id, mech_info in grouped.items():
        mol = molecules_by_id.get(mol_id) or {}
        max_phase = _parse_phase(mol.get("max_phase"))
        if max_phase is None:
            max_phase = mech_info["mech_phase"]
        if min_phase is not None and (max_phase is None or max_phase < min_phase):
            continue

        first_approval = mol.get("first_approval")
        try:
            first_approval = int(first_approval) if first_approval is not None else None
        except (TypeError, ValueError):
            first_approval = None

        drugs.append(
            {
                "molecule_chembl_id": mol_id,
                "pref_name": mol.get("pref_name"),
                "molecule_type": mol.get("molecule_type"),
                "max_phase": max_phase,
                "first_approval": first_approval,
                "action_type": ", ".join(mech_info["actions"]) or None,
                "mechanism_of_action": "; ".join(mech_info["mechanisms"]) or None,
                "oral": bool(mol.get("oral")) if mol.get("oral") is not None else None,
                "black_box_warning": (
                    bool(mol.get("black_box_warning"))
                    if mol.get("black_box_warning") is not None
                    else None
                ),
                "withdrawn_flag": (
                    bool(mol.get("withdrawn_flag"))
                    if mol.get("withdrawn_flag") is not None
                    else None
                ),
                "indications": _dedup_indications(indications_by_id.get(mol_id) or [], limit=5),
                "url": f"https://www.ebi.ac.uk/chembl/compound_report_card/{mol_id}/",
            }
        )

    drugs.sort(
        key=lambda d: (
            -(d["max_phase"] if d["max_phase"] is not None else -1),
            -(d["first_approval"] if d["first_approval"] is not None else 0),
            str(d.get("pref_name") or d["molecule_chembl_id"]),
        )
    )
    return {
        "target_chembl_id": target_chembl_id,
        "total_count": len(drugs),
        "drugs": drugs[:max_results],
    }


def parse_molecule_details(
    molecule: dict[str, Any],
    mechanisms_data: dict[str, Any],
    indications_data: dict[str, Any],
) -> dict[str, Any]:
    mol_id = molecule.get("molecule_chembl_id")
    if not mol_id:
        raise ToolError("Molecule not found in ChEMBL.")
    mol_id = str(mol_id)

    synonyms: list[str] = []
    seen_syn: set[str] = set()
    for syn in molecule.get("molecule_synonyms") or []:
        name = syn.get("molecule_synonym") or syn.get("synonyms")
        if name and str(name).lower() not in seen_syn:
            seen_syn.add(str(name).lower())
            synonyms.append(str(name))

    props_raw = molecule.get("molecule_properties") or {}
    properties = {
        k: props_raw.get(k)
        for k in ("full_mwt", "full_molformula", "alogp", "num_ro5_violations")
        if props_raw.get(k) is not None
    }

    mechanisms = [
        {
            "target_chembl_id": m.get("target_chembl_id"),
            "mechanism_of_action": m.get("mechanism_of_action"),
            "action_type": m.get("action_type"),
            "direct_interaction": (
                bool(m["direct_interaction"]) if m.get("direct_interaction") is not None else None
            ),
        }
        for m in (mechanisms_data.get("mechanisms") or [])
    ]

    first_approval = molecule.get("first_approval")
    try:
        first_approval = int(first_approval) if first_approval is not None else None
    except (TypeError, ValueError):
        first_approval = None

    return {
        "molecule_chembl_id": mol_id,
        "pref_name": molecule.get("pref_name"),
        "molecule_type": molecule.get("molecule_type"),
        "max_phase": _parse_phase(molecule.get("max_phase")),
        "first_approval": first_approval,
        "indication_class": molecule.get("indication_class"),
        "oral": bool(molecule.get("oral")) if molecule.get("oral") is not None else None,
        "parenteral": (
            bool(molecule.get("parenteral")) if molecule.get("parenteral") is not None else None
        ),
        "black_box_warning": (
            bool(molecule.get("black_box_warning"))
            if molecule.get("black_box_warning") is not None
            else None
        ),
        "withdrawn_flag": (
            bool(molecule.get("withdrawn_flag"))
            if molecule.get("withdrawn_flag") is not None
            else None
        ),
        "synonyms": synonyms[:8],
        "properties": properties,
        "mechanisms": mechanisms,
        "indications": _dedup_indications(
            indications_data.get("drug_indications") or [], limit=15
        ),
        "url": f"https://www.ebi.ac.uk/chembl/compound_report_card/{mol_id}/",
    }


async def _fetch_molecules(mol_ids: list[str]) -> dict[str, dict[str, Any]]:
    molecules: dict[str, dict[str, Any]] = {}
    for start in range(0, len(mol_ids), _BATCH_SIZE):
        batch = mol_ids[start : start + _BATCH_SIZE]
        data = await _get_json(
            "molecule.json",
            params={"molecule_chembl_id__in": ",".join(batch), "limit": len(batch)},
        )
        for mol in data.get("molecules") or []:
            if mid := mol.get("molecule_chembl_id"):
                molecules[str(mid)] = mol
    return molecules


async def _fetch_indications(mol_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
    by_mol: dict[str, list[dict[str, Any]]] = {}
    for start in range(0, len(mol_ids), _BATCH_SIZE):
        batch = mol_ids[start : start + _BATCH_SIZE]
        data = await _get_json(
            "drug_indication.json",
            params={"molecule_chembl_id__in": ",".join(batch), "limit": 200},
        )
        for ind in data.get("drug_indications") or []:
            if mid := ind.get("molecule_chembl_id"):
                by_mol.setdefault(str(mid), []).append(ind)
    return by_mol


@server.tool()
async def search_chembl_targets(
    query: Annotated[
        str,
        Field(
            min_length=1,
            max_length=200,
            description="Target or gene name to search in ChEMBL (e.g. 'KRAS', 'EGFR')",
        ),
    ],
    organism: Annotated[
        str | None,
        Field(description="Preferred organism filter (default 'Homo sapiens'); set None for any"),
    ] = "Homo sapiens",
    max_results: Annotated[int, Field(ge=1, le=20, description="Maximum target hits to return")] = 5,
) -> dict[str, Any]:
    """Search ChEMBL for a biological target and return its target ChEMBL IDs (CHEMBL...).

    Use this first to get the human SINGLE PROTEIN target_chembl_id before calling get_target_drugs.
    """
    fetch_limit = min(max(max_results * 4, 20), 50)
    data = await _get_json("target/search.json", params={"q": query, "limit": fetch_limit})
    return parse_target_search(query, data, organism=organism, max_results=max_results)


@server.tool()
async def get_target_drugs(
    target_chembl_id: Annotated[
        str,
        Field(pattern=CHEMBL_ID_PATTERN, description="ChEMBL target ID (e.g. 'CHEMBL2189121')"),
    ],
    min_phase: Annotated[
        int | None,
        Field(
            ge=0,
            le=4,
            description="Minimum clinical max_phase (e.g. 4 for approved drugs, 1 for clinical+)",
        ),
    ] = None,
    max_results: Annotated[int, Field(ge=1, le=50, description="Maximum drugs to return")] = 20,
) -> dict[str, Any]:
    """Fetch approved and clinical-stage drugs acting on a ChEMBL target, with mechanisms and indications.

    Returns each drug's molecule_chembl_id, max_phase (4=approved), first_approval year,
    mechanism_of_action, modality, safety warnings, and top indications.
    """
    mechanisms_data = await _get_json(
        "mechanism.json",
        params={"target_chembl_id": target_chembl_id, "limit": 100},
    )
    mol_ids = list(
        dict.fromkeys(
            str(m["molecule_chembl_id"])
            for m in (mechanisms_data.get("mechanisms") or [])
            if m.get("molecule_chembl_id")
        )
    )
    if not mol_ids:
        return {"target_chembl_id": target_chembl_id, "total_count": 0, "drugs": []}

    molecules_by_id = await _fetch_molecules(mol_ids)
    # Pre-rank to fetch indications only for molecules that survive min_phase and top slice.
    preliminary = parse_target_drugs(
        target_chembl_id,
        mechanisms_data,
        molecules_by_id,
        {},
        min_phase=min_phase,
        max_results=max_results,
    )
    selected_ids = [d["molecule_chembl_id"] for d in preliminary["drugs"]]
    indications_by_id = await _fetch_indications(selected_ids) if selected_ids else {}
    return parse_target_drugs(
        target_chembl_id,
        mechanisms_data,
        molecules_by_id,
        indications_by_id,
        min_phase=min_phase,
        max_results=max_results,
    )


@server.tool()
async def get_molecule_details(
    molecule_chembl_id: Annotated[
        str,
        Field(pattern=CHEMBL_ID_PATTERN, description="ChEMBL molecule ID (e.g. 'CHEMBL4297436')"),
    ],
) -> dict[str, Any]:
    """Fetch detailed pharmacology, mechanisms, indications, synonyms, and warnings for one ChEMBL drug."""
    molecule = await _get_json(f"molecule/{molecule_chembl_id}.json")
    mechanisms_data = await _get_json(
        "mechanism.json",
        params={"molecule_chembl_id": molecule_chembl_id, "limit": 20},
    )
    indications_data = await _get_json(
        "drug_indication.json",
        params={"molecule_chembl_id": molecule_chembl_id, "limit": 50},
    )
    return parse_molecule_details(molecule, mechanisms_data, indications_data)


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
