"""End-to-end through the CLIs with a real Chroma index, the offline hashing embedder and a fake LLM."""

import json
import os
import subprocess
import sys

import pytest
from conftest import EXAMPLE_QUESTIONS, ROOT, FakeLLM

pytest.importorskip("chromadb")

import populate_database  # noqa: E402
import query_data  # noqa: E402
from rag import cli, pipeline  # noqa: E402
from rag.generate import REFUSAL  # noqa: E402

ENV_VARS = [
    "RAG_DATA_PATH", "RAG_CHROMA_PATH", "RAG_COLLECTION", "RAG_EMBEDDER", "RAG_LLM_MODEL", "RAG_JUDGE_MODEL",
    "RAG_CHUNK_SIZE", "RAG_CHUNK_OVERLAP", "RAG_TOP_K", "RAG_FETCH_K", "RAG_MIN_SCORE", "RAG_HYBRID",
]  # fmt: skip


@pytest.fixture
def env(tmp_path, monkeypatch, corpus_dir):
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("RAG_DATA_PATH", str(corpus_dir))
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setenv("RAG_EMBEDDER", "hashing:512")
    monkeypatch.setenv("RAG_MIN_SCORE", "0.1")
    return tmp_path


@pytest.fixture
def indexed(env, capsys):
    assert populate_database.main([]) == 0
    capsys.readouterr()
    return env


def test_populate_database_sync_cycle(env, corpus_dir, capsys):
    assert populate_database.main([]) == 0
    out = capsys.readouterr().out
    assert "added files: 6" in out and "Chunks in index: " in out
    assert populate_database.main([]) == 0
    assert "unchanged: 6" in capsys.readouterr().out
    (corpus_dir / "glassworks_safety.txt").unlink()
    (corpus_dir / "moss_library_policy.md").write_text("The loan period is now 28 days.")
    assert populate_database.main([]) == 0
    out = capsys.readouterr().out
    assert "updated: 1, deleted: 1" in out
    assert populate_database.main(["--reset"]) == 0
    assert "added files: 5" in capsys.readouterr().out


def test_query_prints_answer_and_1_based_sources(indexed, monkeypatch, capsys):
    llm = FakeLLM("The calibration code is BX-77 [1].")
    monkeypatch.setattr(pipeline, "make_llm", lambda *a, **k: llm)
    assert query_data.main(["What is the calibration code for the wind sensor?"]) == 0
    out = capsys.readouterr().out
    assert "Response: The calibration code is BX-77 [1]." in out
    assert "*[1] beacon_tower_manual.pdf, page 2" in out
    assert len(llm.prompts) == 1

    assert query_data.main(["--json", "What is the calibration code for the wind sensor?"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["sources"][0]["location"] == "beacon_tower_manual.pdf, page 2" and data["sources"][0]["cited"]
    assert data["scores"] == [s["score"] for s in data["sources"]] and data["refused"] is False


def test_query_rag_backward_compatible(indexed, monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "make_llm", lambda *a, **k: FakeLLM("12 seed tokens [1]."))
    assert (
        query_data.query_rag("How many seed tokens does each player start with in Lanternfall?")
        == "12 seed tokens [1]."
    )
    assert "lanternfall_rules.md" in capsys.readouterr().out


def test_query_refuses_unrelated_question_without_calling_llm(indexed, monkeypatch, capsys):
    llm = FakeLLM("Canberra")
    monkeypatch.setattr(pipeline, "make_llm", lambda *a, **k: llm)
    assert query_data.main(["What is the capital of Australia?"]) == 0
    out = capsys.readouterr().out
    assert REFUSAL in out and "relevance threshold" in out and llm.prompts == []


def test_hybrid_flag(indexed, monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "make_llm", lambda *a, **k: FakeLLM("BX-77 [1]"))
    assert query_data.main(["--hybrid", "--json", "BX-77 calibration code"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["sources"][0]["id"] == "beacon_tower_manual.pdf:1:0"


def test_embedder_change_fails_loudly_until_reset(indexed, monkeypatch, capsys):
    monkeypatch.setenv("RAG_EMBEDDER", "hashing:256")
    assert query_data.main(["anything"]) == 2
    err = capsys.readouterr().err
    assert "'hashing:512'" in err and "'hashing:256'" in err and "--reset" in err
    assert populate_database.main([]) == 2  # ingest refuses too
    capsys.readouterr()
    assert populate_database.main(["--reset"]) == 0
    assert "Chunks in index" in capsys.readouterr().out


def test_query_before_ingest_gives_clear_error(env, capsys):
    assert query_data.main(["anything"]) == 2
    assert "Build it first" in capsys.readouterr().err


def test_evaluate_cli(indexed, tmp_path, capsys):
    out_json = tmp_path / "report.json"
    assert cli.main(["evaluate", "--questions", str(EXAMPLE_QUESTIONS), "--output", str(out_json)]) == 0
    out = capsys.readouterr().out
    for key in ("recall@5", "mrr", "ndcg@5", "hit@5", "correct_refusals", "best_score_unanswerable"):
        assert key in out
    report = json.loads(out_json.read_text())
    assert report["summary"]["n_questions"] == 18 and len(report["per_question"]) == 18
    assert cli.main(["evaluate", "--questions", str(EXAMPLE_QUESTIONS), "--hybrid", "--k", "3"]) == 0
    out = capsys.readouterr().out
    assert "hybrid (dense+BM25, RRF)" in out and "recall@3" in out


def test_evaluate_cli_with_judge(indexed, monkeypatch, capsys):
    def fake_make_llm(model, *args, **kwargs):
        return FakeLLM('{"verdict": "true"}') if model == "mistral" else FakeLLM("answer [1]")

    monkeypatch.setattr(cli, "make_llm", fake_make_llm)
    assert cli.main(["evaluate", "--questions", str(EXAMPLE_QUESTIONS), "--judge"]) == 0
    out = capsys.readouterr().out
    assert "answer_accuracy" in out and "refusal_accuracy" in out


@pytest.mark.parametrize("script", ["populate_database.py", "query_data.py"])
def test_entry_points_run_from_any_directory(tmp_path, script):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run(
        [sys.executable, str(ROOT / script), "--help"], cwd=tmp_path, capture_output=True, text=True, env=env
    )
    assert r.returncode == 0, r.stderr
    assert "usage:" in r.stdout


def test_module_entry_point(tmp_path):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "-m", "rag", "--help"], cwd=ROOT, capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "ingest" in r.stdout and "evaluate" in r.stdout


def test_unreachable_ollama_gives_friendly_error(indexed, monkeypatch, capsys):
    # Regression: the streaming generate call raises httpx.ConnectError (not ConnectionError),
    # which used to escape as a traceback.
    import httpx

    class DownLLM:
        def invoke(self, prompt):
            raise httpx.ConnectError("[Errno 111] Connection refused")

    monkeypatch.setattr(pipeline, "make_llm", lambda *a, **k: DownLLM())
    assert query_data.main(["--min-score", "0.1", "What is the calibration code for the wind sensor?"]) == 3
    err = capsys.readouterr().err
    assert "cannot reach Ollama" in err and "ollama serve" in err
    assert "`ollama pull llama3.1`" in err and "ollama pull 512" not in err  # hashing embedder needs no pull
