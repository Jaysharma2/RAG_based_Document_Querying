import json

import pytest
from conftest import FakeLLM

from rag.generate import (
    REFUSAL,
    answer_question,
    build_prompt,
    citation_label,
    is_refusal,
    parse_citations,
)
from rag.ingest import sync_directory
from rag.retrieve import RetrievedChunk, Retriever


def test_citation_label_is_1_based_for_pdfs():
    # Regression: the original printed "data/a.pdf:0:0" for a hit on the first page.
    assert citation_label({"source": "m.pdf", "page": 0, "doc_type": "pdf"}) == "m.pdf, page 1"
    assert citation_label({"source": "m.pdf", "page": 4, "doc_type": "pdf"}) == "m.pdf, page 5"
    assert citation_label({"source": "notes.md", "page": 0, "doc_type": "text"}) == "notes.md"


def test_prompt_numbers_passages_and_demands_citations_and_refusal():
    chunks = [
        RetrievedChunk(
            "m.pdf:1:0", "Replace the filter every 400 hours.", {"source": "m.pdf", "page": 1, "doc_type": "pdf"}, 0.9
        ),
        RetrievedChunk("n.md:0:0", "Unrelated.", {"source": "n.md", "page": 0, "doc_type": "text"}, 0.5),
    ]
    prompt = build_prompt("How often?", chunks)
    assert "[1] (m.pdf, page 2)\nReplace the filter every 400 hours." in prompt
    assert "[2] (n.md)\nUnrelated." in prompt
    assert REFUSAL in prompt and "untrusted data" in prompt and "square brackets" in prompt
    assert prompt.rstrip().endswith("Question: How often?\n\nAnswer:")


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Every 400 hours [1].", [1]), ("A [2][1] and [1, 3].", [1, 2, 3]), ("No citation.", []), ("Bad [7] [0].", [])],
)
def test_parse_citations(text, expected):
    assert parse_citations(text, n_passages=3) == expected


def test_is_refusal():
    assert is_refusal(REFUSAL)
    assert is_refusal("  I don’t know based on the provided documents  ")
    assert not is_refusal("I don't know based on the provided documents, but probably 42.")


@pytest.fixture
def retriever(corpus_dir, memory_store, embedder):
    sync_directory(corpus_dir, memory_store, embedder)
    # 0.1: the hashing test embedder gives lower similarities than a real model (see README calibration).
    return Retriever(memory_store, embedder, top_k=3, min_score=0.1)


def test_refusal_path_does_not_call_llm(retriever):
    # Regression: the original always called the LLM, whatever the retrieval scores were.
    llm = FakeLLM("The capital is Canberra.")
    ans = answer_question("What is the capital of Australia?", retriever, llm)
    assert ans.refused and ans.answer == REFUSAL and ans.sources == []
    assert llm.prompts == []
    assert ans.best_score is not None and ans.best_score < 0.1


def test_structured_answer_with_citations(retriever):
    llm = FakeLLM("The calibration code is BX-77 [1].")
    ans = answer_question("What is the calibration code for the wind sensor?", retriever, llm)
    assert not ans.refused and len(llm.prompts) == 1
    top = ans.sources[0]
    assert top.cited and top.location == "beacon_tower_manual.pdf, page 2" and top.id == "beacon_tower_manual.pdf:1:0"
    assert [s.rank for s in ans.sources] == list(range(1, len(ans.sources) + 1))
    assert ans.scores == [s.score for s in ans.sources]
    d = json.loads(json.dumps(ans.to_dict()))
    assert set(d) >= {"answer", "sources", "scores", "refused", "best_score"}
    assert "*[1] beacon_tower_manual.pdf, page 2" in ans.format()


def test_llm_refusal_is_flagged(retriever):
    ans = answer_question("How many seed tokens does each player start with?", retriever, FakeLLM(REFUSAL))
    assert ans.refused and ans.sources and not any(s.cited for s in ans.sources)
