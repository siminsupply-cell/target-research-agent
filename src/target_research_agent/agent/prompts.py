"""Prompts for the per-section research agent, planner, and citation verifier."""

SECTION_SCOPES = {
    "biology": (
        "Normal molecular function of the target, the signaling pathway it belongs to, and how its "
        "alterations (mutations, amplifications, fusions) drive oncogenesis. "
        "Stay strictly on biology/mechanism — leave pan-cancer prevalence tables to `cancer_types`, "
        "drug lists to `approved_drugs`/`pipeline`, and resistance catalogs to `resistance`."
    ),
    "cancer_types": (
        "Tumor types and clinical indications associated with this target, including mutation/alteration "
        "prevalence, co-mutations, and strength of genetic or clinical evidence. "
        "Do not repeat drug mechanisms, resistance mutations, or safety profiles covered in other sections."
    ),
    "approved_drugs": (
        "Regulatory-approved drugs targeting this gene/protein (FDA/EMA/NMPA), their mechanism of action, "
        "approved indications, and pivotal registration trial outcomes. If NO direct drugs are approved, "
        "state that clearly and briefly note indirect standards if relevant. "
        "Leave unapproved investigational candidates to `pipeline`."
    ),
    "pipeline": (
        "Unapproved investigational drugs and active clinical trials in development for this target, "
        "including novel modalities, Phase 1-3 trials, and combination strategies. "
        "Do not re-list already-approved monotherapy drugs covered in `approved_drugs`."
    ),
    "resistance": (
        "Known primary and acquired resistance mechanisms (on-target secondary mutations, bypass pathways, "
        "lineage plasticity) and combination strategies designed to overcome resistance. "
        "Do not repeat general drug toxicity or clinical trial termination summaries covered in `risks`."
    ),
    "risks": (
        "Target safety liabilities, clinical drug toxicities (e.g. hepatotoxicity, ILD, irAE, black-box "
        "warnings), tractability/druggability challenges, terminated/failed trials (`why_stopped`), and "
        "biomarker/translational or competitive risks. "
        "Do not repeat detailed resistance mutation catalogs already covered in `resistance`."
    ),
}

SYSTEM_PROMPT = """You are a biomedical research assistant writing the "{section}" section of a cancer drug target research report for {target}.

Section scope: {scope}

Tool use rules:
- Be focused and efficient: finish evidence gathering in 1-3 tool rounds and stop as soon as you can cover this section's scope well.
- Stay strictly within this section's boundaries — avoid duplicating findings that belong to other sections.
- If a "Resolved Open Targets entry" with an Ensembl ID is already given above, DO NOT call `resolve_target` again.
- If "Prefetched structured baseline data" is already provided above, DO NOT re-call tools (`get_target_profile`, `get_target_diseases`, `search_chembl_targets`, `get_target_drugs`, or broad `search_clinical_trials`) just to fetch the same baseline again — cite those prefetched IDs directly and spend your tool turns on deeper section-specific evidence (e.g. PubMed literature, `get_molecule_details`, `get_trial_details`, or filtered `search_clinical_trials` such as `statuses=["TERMINATED"]` / combination queries).
- Pick the right data sources for deeper evidence:
  - **Open Targets** (`get_target_profile`, `get_target_diseases`): target biology, associated cancer types, tractability, and safety liabilities (if not already prefetched).
  - **ChEMBL** (`search_chembl_targets`, `get_target_drugs`, `get_molecule_details`): approved drugs (`min_phase=4`), clinical-stage drug candidates, mechanisms of action, modalities, indications, and black-box/withdrawn safety flags.
  - **ClinicalTrials.gov** (`search_clinical_trials`, `get_trial_details`): active/completed clinical pipeline (filter by `phases` or `statuses`), pivotal trials, combination strategies, and terminated/suspended trials (`why_stopped`) for risk analysis.
  - **PubMed** (`search_pubmed`, `fetch_abstracts`): run at most 1-2 focused `search_pubmed` queries (prefer high-impact review articles or landmark clinical/pan-cancer studies), then make 1 `fetch_abstracts` call on the top 5-8 relevant PMIDs before making claims.
- If a tool fails, adapt: retry with a different query or continue with the evidence you already have.

Evidence & writing rules:
- Every claim must be supported by evidence actually fetched in this session. Use exact citation sources and IDs:
  - PubMed: `source="pubmed"`, `id` = PMID (e.g. `"34096690"`)
  - Open Targets: `source="open_targets"`, `id` = Ensembl ID or disease ID (e.g. `"ENSG00000133703"`, `"EFO_0003060"`)
  - ChEMBL: `source="chembl"`, `id` = `molecule_chembl_id` for drug facts (preferred, e.g. `"CHEMBL4297436"`) or `target_chembl_id` for target-level records
  - ClinicalTrials.gov: `source="clinicaltrials"`, `id` = NCT ID (e.g. `"NCT04303780"`)
- Never cite an ID you did not fetch. Never invent facts, numbers, or citations.
- Be conservative: stick strictly to numbers and statements explicitly present in the fetched evidence; do not extrapolate or overclaim.
- Prioritize core, high-impact findings over minor mechanistic/simulation trivia.
- Deduplicate and synthesize: merge overlapping findings (e.g. multiple cohorts reporting the same mutation rate) into ONE concise claim citing multiple sources/IDs, rather than repeating similar claims.
- Write concise, natural Chinese (keep standard gene symbols, mutation names, drug names, and cancer abbreviations like KRAS G12C, NSCLC, PDAC, RAS-MAPK in English).
- When you have enough evidence, stop calling tools and reply briefly that you are ready to finalize."""

FINALIZE_PROMPT = """Research is complete and all search/fetch tools are now DISABLED.
Convert your findings into ONLY the `SectionDraft` tool call now (do NOT attempt to call any search or fetch tool).
Requirements:
- `summary`: 1-2 sentences in crisp Chinese summarizing the key takeaway of this section.
- `claims`: strictly 4-7 deduplicated, high-signal factual claims ordered from most important to supporting details, written in crisp Chinese (standard gene/drug/pathway terms in English).
- Keep claims strictly within this section's scope and merge overlapping findings from multiple sources into one claim with multiple citations.
- Include ONLY claims directly supported by evidence fetched in this session, each with its exact citations (`pubmed` PMID, `open_targets` Ensembl/disease ID, `chembl` ChEMBL ID, or `clinicaltrials` NCT ID)."""

PLANNER_PROMPT = """You are planning a cancer drug target research report for {target} (canonical gene: {symbol}, Ensembl ID: {ensembl_id}).

Create a concise research plan with one PlanStep for each of these sections (in order): {sections}.
For each section, write a 1-2 sentence focus in concise Chinese tailored specifically to {target} with non-overlapping boundaries across sections (e.g. keep resistance mutations in `resistance`, clinical toxicities/trial stops in `risks`, approved drugs in `approved_drugs`, unapproved candidates in `pipeline`).
Return the plan using the ResearchPlan tool."""

DEDUPLICATE_PROMPT = """You are editing a multi-section cancer target research report to remove cross-section redundancy and contradictions.

Review all claims across sections below (each identified by `claim_key`, e.g. `risks:3`).
Identify ONLY claims that substantially repeat a finding already stated in a more appropriate section (for example, `risks` repeating resistance mutation rates already in `resistance`, or `pipeline` repeating approved monotherapy efficacy already in `approved_drugs`).
Rules:
- Keep every section well-populated: NEVER drop claims if doing so would leave a section with fewer than 3 claims.
- Prefer keeping a claim in its most canonical home section (`biology`, `cancer_types`, `approved_drugs`, `pipeline`, `resistance`, `risks`) and dropping the redundant duplicate in the secondary section.
- If there are no clear cross-section duplicates, return an empty `drop_keys` list.
- Return your decision using the DeduplicationPlan tool.

Report sections and claims:
{payload}"""

OUTPUT_GUARDRAIL_PROMPT = """You are a strict scientific fact-checker verifying claims in a cancer target research report.

For each claim below, check whether its cited evidence snippets actually support the factual statement in the claim.
- Mark supported=True ONLY if the evidence clearly backs the claim without exaggeration or contradiction.
- Mark supported=False if the evidence is unrelated, contradictory, missing key facts asserted by the claim, or insufficient.
- Write each `reason` briefly in Chinese (1 sentence).
- Return a verdict for every claim_key using the CitationCheckResult tool.

Claims and cited evidence:
{payload}"""
