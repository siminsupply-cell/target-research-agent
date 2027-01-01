import json
import os

import pytest
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool

from target_research_agent.agent.models import Claim
from target_research_agent.agent.section_graph import (
    build_section_graph,
    sanitize_tool_messages,
)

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


async def test_chembl_and_clinicaltrials_citation_and_evidence_extraction():
    def get_target_drugs(target_chembl_id: str) -> str:
        return json.dumps(
            {
                "target_chembl_id": target_chembl_id,
                "total_count": 1,
                "drugs": [
                    {
                        "molecule_chembl_id": "CHEMBL4297436",
                        "pref_name": "SOTORASIB",
                        "max_phase": 4,
                        "first_approval": 2021,
                    }
                ],
            }
        )

    def search_clinical_trials(query: str) -> str:
        return json.dumps(
            {
                "query": query,
                "total_count": 1,
                "studies": [
                    {
                        "nct_id": "NCT04303780",
                        "title": "CodeBreaK 200",
                        "phases": ["PHASE3"],
                        "status": "ACTIVE_NOT_RECRUITING",
                    }
                ],
            }
        )

    tools = [
        StructuredTool.from_function(
            get_target_drugs, name="get_target_drugs", description="Fetch ChEMBL drugs"
        ),
        StructuredTool.from_function(
            search_clinical_trials,
            name="search_clinical_trials",
            description="Search ClinicalTrials.gov",
        ),
    ]
    llm = ScriptedChatModel(
        replies=[
            tool_call("get_target_drugs", {"target_chembl_id": "CHEMBL2189121"}, "c1"),
            tool_call("search_clinical_trials", {"query": "KRAS G12C"}, "c2"),
            AIMessage(content="done"),
            draft_call(
                [
                    {
                        "text": "Sotorasib is an approved KRAS G12C inhibitor.",
                        "citations": [{"source": "chembl", "id": "CHEMBL4297436"}],
                    },
                    {
                        "text": "CodeBreaK 200 is a Phase 3 trial for KRAS G12C NSCLC.",
                        "citations": [{"source": "clinicaltrials", "id": "NCT04303780"}],
                    },
                    {
                        "text": "Hallucinated trial claim.",
                        "citations": [{"source": "clinicaltrials", "id": "NCT99999999"}],
                    },
                ]
            ),
        ]
    )
    graph = build_section_graph(llm, tools)
    state = await graph.ainvoke(
        {"target": "KRAS G12C", "section": "approved_drugs", "messages": [], "turns": 0}
    )
    result = state["result"]
    evidence = state["evidence"]

    assert result.claims[0].status == "supported"
    assert result.claims[1].status == "supported"
    assert result.claims[2].status == "needs_review"
    assert "chembl:CHEMBL4297436" in evidence
    assert "chembl:CHEMBL2189121" in evidence
    assert "clinicaltrials:NCT04303780" in evidence


async def test_finalize_recovers_after_misdirected_search_tool_call():
    llm = ScriptedChatModel(
        replies=[
            tool_call("fetch_abstracts", {"pmids": ["111"]}, "c1"),
            AIMessage(content="done"),
            # Attempt 1 in finalize mistakenly tries to call fetch_abstracts again.
            tool_call("fetch_abstracts", {"pmids": ["222"]}, "c2"),
            # Attempt 2 succeeds after explicit repair prompt.
            draft_call([CLAIM_111]),
        ]
    )
    graph = build_section_graph(llm, [FETCH_TOOL])
    result = (await graph.ainvoke(_state()))["result"]

    assert result.status == "complete"
    assert len(result.claims) == 1
    assert result.claims[0].status == "supported"


def test_sanitize_tool_messages_repairs_missing_responses_and_drops_orphans():
    msgs = [
        HumanMessage("start"),
        ToolMessage(content="orphan", tool_call_id="ghost", name="fetch_abstracts"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "fetch_abstracts", "args": {"pmids": ["1"]}, "id": "id-1", "type": "tool_call"},
                {"name": "fetch_abstracts", "args": {"pmids": ["2"]}, "id": "id-2", "type": "tool_call"},
            ],
        ),
        ToolMessage(content="ok-1", tool_call_id="id-1", name="fetch_abstracts"),
        HumanMessage("continue"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "fetch_abstracts", "args": {"pmids": ["3"]}, "id": "id-3", "type": "tool_call"}
            ],
        ),
    ]
    cleaned = sanitize_tool_messages(msgs)
    tool_ids = [m.tool_call_id for m in cleaned if isinstance(m, ToolMessage)]
    assert tool_ids == ["id-1", "id-2"]
    # Trailing unanswered AIMessage dropped cleanly.
    assert isinstance(cleaned[-1], HumanMessage)


async def test_graceful_wrap_up_cues_injected_near_turn_limit():
    seen_prompts: list[list] = []

    class RecordingModel(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            seen_prompts.append(list(messages))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    llm = RecordingModel(
        replies=[
            tool_call("fetch_abstracts", {"pmids": ["111"]}, "c1"),
            tool_call("fetch_abstracts", {"pmids": ["222"]}, "c2"),
            AIMessage(content="Ready to finalize."),
            draft_call([CLAIM_111]),
        ]
    )
    graph = build_section_graph(llm, [FETCH_TOOL], max_turns=3)
    result = (await graph.ainvoke(_state()))["result"]

    assert result.status == "complete"
    assert result.note is None
    # Turn 1 (turns=0): no budget cue; Turn 2 (turns=1 == max_turns-2): 1 tool round left;
    # Turn 3 (turns=2 == max_turns-1): final turn stop-tools cue.
    assert "1 tool round remaining" not in str(seen_prompts[0][-1].content)
    assert "1 tool round remaining" in str(seen_prompts[1][-1].content)
    assert "final turn" in str(seen_prompts[2][-1].content)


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
