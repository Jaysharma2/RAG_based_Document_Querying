import json
import math

import pytest
from conftest import EXAMPLE_QUESTIONS, FakeLLM

from rag.evaluate import (
    JUDGE_PROMPT,
    VerdictParseError,
    dedupe,
    evaluate_answers,
    evaluate_retrieval,
    hit_rate_at_k,
    judge_answer,
    load_questions,
    ndcg_at_k,
    parse_verdict,
    recall_at_k,
    reciprocal_rank,
    relevance_key,
)
from rag.generate import REFUSAL, RagAnswer, Source
from rag.ingest import sync_directory
from rag.retrieve import Retriever

# ----------------------------------------------------------------------------- metrics (hand-computed)


def test_recall_at_k():
    ranked, rel = ["a", "b", "c", "d"], {"b", "d"}
    assert [recall_at_k(ranked, rel, k) for k in (1, 2, 3, 4, 10)] == [0.0, 0.5, 0.5, 1.0, 1.0]


def test_hit_rate_at_k():
    assert hit_rate_at_k(["a", "b"], {"b"}, 1) == 0.0
    assert hit_rate_at_k(["a", "b"], {"b"}, 2) == 1.0


def test_reciprocal_rank_and_mrr():
    assert reciprocal_rank(["x", "y", "rel"], {"rel"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y", "rel"], {"rel"}, k=2) == 0.0
    assert reciprocal_rank(["x"], {"rel"}) == 0.0
    rrs = [reciprocal_rank(r, {"rel"}) for r in (["rel"], ["a", "b", "rel"], ["a"])]
    assert sum(rrs) / len(rrs) == pytest.approx((1 + 1 / 3 + 0) / 3)  # MRR = 0.4444


def test_ndcg_single_relevant_at_rank_3():
    # DCG = 1/log2(3+1) = 0.5, IDCG = 1  ->  0.5
    assert ndcg_at_k(["a", "b", "rel", "c", "d"], {"rel"}, 5) == pytest.approx(0.5)


def test_ndcg_two_relevant_binary():
    # DCG = 1 + 1/log2(4) = 1.5 ; IDCG = 1 + 1/log2(3) = 1.6309 ; nDCG = 0.91972
    assert ndcg_at_k(["x", "n", "y"], {"x", "y"}, 3) == pytest.approx(0.919721, abs=1e-6)


def test_ndcg_graded():
    # gains 2^rel - 1: DCG = 1/1 + 7/log2(3) = 5.416508 ; IDCG = 7/1 + 1/log2(3) = 7.630930 ; nDCG = 0.709809
    assert ndcg_at_k(["a", "b", "c"], {"a": 1, "b": 3, "c": 0}, 3) == pytest.approx(0.709809, abs=1e-6)
    assert ndcg_at_k(["b", "a"], {"a": 1, "b": 3}, 2) == pytest.approx(1.0)


def test_ndcg_perfect_and_truncated_ideal():
    assert ndcg_at_k(["r1", "r2"], {"r1", "r2", "r3"}, 2) == pytest.approx(1.0)  # IDCG truncated at k
    assert math.isclose(ndcg_at_k(["n", "r1"], {"r1"}, 1), 0.0)


def test_metric_errors():
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), 1)
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], set(), 1)
    with pytest.raises(ValueError):
        recall_at_k(["a"], {"a"}, 0)


def test_dedupe_and_relevance_key():
    assert dedupe(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]
    meta = {"source": "m.pdf", "page": 1}
    assert relevance_key(meta, page_level=False) == "m.pdf"
    assert relevance_key(meta, page_level=True) == "m.pdf#page=2"


# ----------------------------------------------------------------------------- question set


def test_example_question_set_loads():
    qs = load_questions(EXAMPLE_QUESTIONS)
    assert len(qs) == 18 and sum(q.answerable for q in qs) == 15
    assert {q.id for q in qs if q.page_level} == {"q13", "q14", "q15"}


@pytest.mark.parametrize(
    "line",
    [
        {"id": "a", "question": "q"},  # answerable without labels
        {"id": "b", "question": "q", "relevant": ["x"], "answerable": False},
        {"id": "c", "question": "q", "relevant": ["x.pdf", "x.pdf#page=1"]},  # mixed granularity
    ],
)
def test_question_set_validation(tmp_path, line):
    f = tmp_path / "q.jsonl"
    f.write_text(json.dumps(line) + "\n")
    with pytest.raises(ValueError):
        load_questions(f)


def test_evaluate_retrieval_on_synthetic_corpus(corpus_dir, memory_store, embedder):
    sync_directory(corpus_dir, memory_store, embedder)
    retriever = Retriever(memory_store, embedder, top_k=5, min_score=0.1)
    report = evaluate_retrieval(load_questions(EXAMPLE_QUESTIONS), retriever, k=5)
    s = report["summary"]
    assert (s["n_questions"], s["n_answerable"], s["n_unanswerable"]) == (18, 15, 3)
    for key in ("recall@5", "mrr", "ndcg@5", "hit@5"):
        assert 0.0 <= s[key] <= 1.0
    rows = {r["id"]: r for r in report["per_question"]}
    assert rows["q13"]["hit"] == 1.0 and rows["q13"]["ranked"][0] == "beacon_tower_manual.pdf#page=2"
    assert "recall" not in rows["u01"] and rows["u01"]["gate_refused"]
    assert s["correct_refusals"] + s["false_refusals"] == sum(r["gate_refused"] for r in report["per_question"])


# ----------------------------------------------------------------------------- LLM judge


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("true", True),
        ("False.", False),
        ("  TRUE\n", True),
        ('{"verdict": "true"}', True),
        ('{"verdict": false}', False),
        ('```json\n{"verdict": "false"}\n```', False),
        ('Sure! {"verdict": "true"}', True),
        ("**true**", True),
    ],
)
def test_parse_verdict_accepts_unambiguous_replies(reply, expected):
    assert parse_verdict(reply) is expected


@pytest.mark.parametrize(
    "reply",
    [
        "This is not true.",  # the original parser returned True here (substring "true")
        "not true",
        "untrue",
        "true or false",
        "False - it is not true",
        "",
        '{"verdict": "maybe"}',
        '{"verdict": "true"} {"verdict": "false"}',
    ],
)
def test_parse_verdict_rejects_ambiguous_replies(reply):
    with pytest.raises(VerdictParseError):
        parse_verdict(reply)


def test_judge_answer_prompt_and_strict_parse():
    judge = FakeLLM('{"verdict": "true"}')
    assert judge_answer("How much?", "$1500", "1500 dollars [1]", judge) is True
    assert "Expected answer: $1500" in judge.prompts[0] and "Actual answer: 1500 dollars [1]" in judge.prompts[0]
    assert '{"verdict": "true"}' in JUDGE_PROMPT.format(question="q", expected="e", actual="a")
    with pytest.raises(VerdictParseError):
        judge_answer("q", "e", "a", FakeLLM("This is not true."))


def test_evaluate_answers_with_fakes():
    qs = load_questions(EXAMPLE_QUESTIONS)
    by_id = {q.id: q for q in qs}
    picked = [by_id["q01"], by_id["q13"], by_id["u01"]]

    def answer_fn(question):
        if "capital" in question:
            return RagAnswer(question, REFUSAL, True, 0.0)
        return RagAnswer(question, "answer [1]", False, 0.5, [Source(1, "id", "loc", 0.5, 0.5, True)])

    judge = FakeLLM(lambda prompt: '{"verdict": "true"}' if "BX-77" in prompt else "not true")
    report = evaluate_answers(picked, answer_fn, judge)
    s = report["summary"]
    assert s["judge_parse_errors"] == 1  # "not true" is not silently counted as a pass
    assert s["n_graded"] == 1 and s["answer_accuracy"] == 1.0 and s["citation_rate"] == 1.0
    assert s["refusal_accuracy"] == 1.0
