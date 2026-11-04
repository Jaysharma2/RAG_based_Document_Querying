"""Integration tests against a real Ollama server (skipped when it is not reachable).

They replace the original tests, which asked about Monopoly / Ticket to Ride rulebooks that were
never part of this repository, and parsed the judge's reply with ``"true" in reply`` (so a reply
like "not true" passed). Here the questions target the committed synthetic corpus, decoding is
deterministic (temperature 0), and the judge's verdict is parsed strictly.

Run with:  ollama pull nomic-embed-text && ollama pull llama3.1 && ollama pull mistral
           pytest -m integration
"""

from __future__ import annotations

import json
import os
import urllib.request

import pytest
from conftest import EXAMPLE_CORPUS

from rag import pipeline
from rag.config import Settings
from rag.evaluate import judge_answer
from rag.generate import make_llm

pytestmark = pytest.mark.integration

BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL, LLM_MODEL, JUDGE_MODEL = "nomic-embed-text", "llama3.1", "mistral"


def _available_models() -> set[str] | None:
    try:
        with urllib.request.urlopen(f"{BASE_URL}/api/tags", timeout=2) as resp:
            tags = json.load(resp)
    except OSError:
        return None
    names = {m.get("name", "") for m in tags.get("models", [])}
    return names | {n.split(":", 1)[0] for n in names}


_models = _available_models()
if _models is None:
    pytest.skip(f"Ollama not reachable at {BASE_URL}", allow_module_level=True)
_missing = {EMBED_MODEL, LLM_MODEL, JUDGE_MODEL} - _models
if _missing:
    pytest.skip(f"Ollama models not pulled: {sorted(_missing)}", allow_module_level=True)


@pytest.fixture(scope="module")
def settings(tmp_path_factory) -> Settings:
    s = Settings(
        data_path=EXAMPLE_CORPUS,
        chroma_path=tmp_path_factory.mktemp("chroma"),
        embedder=f"ollama:{EMBED_MODEL}",
        llm_model=LLM_MODEL,
        judge_model=JUDGE_MODEL,
        ollama_base_url=BASE_URL,
    )
    report, _ = pipeline.ingest(s)
    assert not report.failed
    return s


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How many seed tokens does each player start with in Lanternfall? (Answer with the number only)", "12"),
        ("What is the calibration code for the wind sensor of the Beacon Tower?", "BX-77"),
    ],
)
def test_answer_matches_reference(settings, question, expected):
    answer = pipeline.query(settings, question)
    assert not answer.refused, answer.answer
    assert any(s.cited for s in answer.sources), "answer should cite at least one passage"
    judge = make_llm(settings.judge_model, settings.ollama_base_url)
    assert judge_answer(question, expected, answer.answer, judge)


def test_unanswerable_question_is_refused(settings):
    answer = pipeline.query(settings, "Who painted the ceiling of the Sistine Chapel?")
    assert answer.refused, answer.answer
