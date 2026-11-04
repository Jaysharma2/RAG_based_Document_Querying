"""Retrieval metrics, a labelled question set format, and a strict LLM-judge verdict parser.

Question set (JSONL, one object per line)::

    {"id": "q1", "question": "...", "relevant": ["handbook.md"], "reference_answer": "42"}
    {"id": "q2", "question": "...", "relevant": ["manual.pdf#page=2"]}
    {"id": "q3", "question": "...", "relevant": [], "answerable": false}

``relevant`` labels are either a source path (relative to the data folder) or
``<source>#page=<1-based page>``. Retrieved chunks are mapped to the same granularity and
de-duplicated (first occurrence wins) before computing the metrics, so ``k`` counts retrieved
chunks while ranks are positions among distinct sources/pages.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .retrieve import Retriever

# ----------------------------------------------------------------------------- metrics


def _check_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be > 0")


def recall_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """|relevant ∩ top-k| / |relevant|."""
    _check_k(k)
    if not relevant:
        raise ValueError("recall is undefined without relevant items")
    return len(set(ranked[:k]) & set(relevant)) / len(set(relevant))


def hit_rate_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """1 if any relevant item is in the top-k, else 0."""
    _check_k(k)
    return 1.0 if set(ranked[:k]) & set(relevant) else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: Collection[str], k: int | None = None) -> float:
    """1 / rank of the first relevant item (rank is 1-based), 0 if none (within the top-k)."""
    limit = len(ranked) if k is None else k
    for rank, item in enumerate(ranked[:limit], start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevance: Mapping[str, float] | Collection[str], k: int) -> float:
    """nDCG@k with gain 2^rel - 1 and discount log2(rank + 1). A plain collection = binary relevance."""
    _check_k(k)
    grades = dict(relevance) if isinstance(relevance, Mapping) else dict.fromkeys(relevance, 1.0)
    dcg = sum((2 ** grades.get(item, 0.0) - 1) / math.log2(rank + 1) for rank, item in enumerate(ranked[:k], 1))
    ideal = sorted((g for g in grades.values() if g > 0), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(rank + 1) for rank, g in enumerate(ideal, 1))
    if idcg == 0:
        raise ValueError("nDCG is undefined without relevant items")
    return dcg / idcg


def dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


# ----------------------------------------------------------------------------- question set


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    relevant: tuple[str, ...]
    answerable: bool = True
    reference_answer: str | None = None

    @property
    def page_level(self) -> bool:
        return any("#page=" in r for r in self.relevant)


def load_questions(path: str | Path) -> list[Question]:
    questions: list[Question] = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        relevant = tuple(obj.get("relevant", []))
        answerable = bool(obj.get("answerable", True))
        if answerable and not relevant:
            raise ValueError(f"{path}:{lineno}: answerable question {obj.get('id')!r} needs 'relevant' labels")
        if not answerable and relevant:
            raise ValueError(f"{path}:{lineno}: unanswerable question {obj.get('id')!r} must not have labels")
        levels = {"#page=" in r for r in relevant}
        if len(levels) > 1:
            raise ValueError(f"{path}:{lineno}: mix of source-level and page-level labels")
        questions.append(Question(str(obj["id"]), obj["question"], relevant, answerable, obj.get("reference_answer")))
    return questions


def relevance_key(metadata: Mapping[str, Any], page_level: bool) -> str:
    source = str(metadata.get("source", ""))
    if page_level:
        return f"{source}#page={int(metadata.get('page', 0)) + 1}"
    return source


def _stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def evaluate_retrieval(questions: Sequence[Question], retriever: Retriever, k: int = 5) -> dict[str, Any]:
    """Ranking metrics on answerable questions + refusal-gate behaviour on all questions."""
    rows: list[dict[str, Any]] = []
    for q in questions:
        res = retriever.retrieve(q.question, k=k, apply_threshold=False)
        ranked = dedupe(relevance_key(c.metadata, q.page_level) for c in res.chunks)
        row: dict[str, Any] = {
            "id": q.id,
            "answerable": q.answerable,
            "best_score": res.best_dense_score,
            "gate_refused": not res.sufficient,
            "ranked": ranked,
        }
        if q.answerable:
            row.update(
                recall=recall_at_k(ranked, q.relevant, k),
                reciprocal_rank=reciprocal_rank(ranked, q.relevant),
                ndcg=ndcg_at_k(ranked, q.relevant, k),
                hit=hit_rate_at_k(ranked, q.relevant, k),
            )
        rows.append(row)

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]

    def mean(key: str) -> float | None:
        return statistics.fmean(r[key] for r in ans) if ans else None

    summary = {
        "k": k,
        "n_questions": len(rows),
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
        f"recall@{k}": mean("recall"),
        "mrr": mean("reciprocal_rank"),
        f"ndcg@{k}": mean("ndcg"),
        f"hit@{k}": mean("hit"),
        "min_score": retriever.min_score,
        # refusal gate (threshold on the best dense similarity)
        "correct_refusals": sum(r["gate_refused"] for r in unans),
        "false_refusals": sum(r["gate_refused"] for r in ans),
        "best_score_answerable": _stats([r["best_score"] for r in ans if r["best_score"] is not None]),
        "best_score_unanswerable": _stats([r["best_score"] for r in unans if r["best_score"] is not None]),
    }
    return {"summary": summary, "per_question": rows}


# ----------------------------------------------------------------------------- LLM judge

JUDGE_PROMPT = """You are grading a question-answering system.

Question: {question}
Expected answer: {expected}
Actual answer: {actual}

Does the actual answer state the same fact as the expected answer? Extra correct detail or citations
like [1] are fine; a contradiction, a different value or "I don't know" is not.
Respond with JSON only, exactly one of: {{"verdict": "true"}} or {{"verdict": "false"}}"""


class VerdictParseError(ValueError):
    """The judge's reply is not an unambiguous true/false verdict."""


_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}")


def _verdict_value(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    return None


def parse_verdict(text: str) -> bool:
    """Strictly parse a judge reply.

    Accepted: a JSON object with a boolean-like ``verdict`` (optionally inside a ``` fence or
    surrounded by prose, as long as exactly one such object exists), or a reply that is exactly
    ``true`` / ``false`` (case-insensitive, surrounding quotes, markdown emphasis and punctuation ignored).
    Anything else (e.g. "not true", "untrue", "true or false") raises ``VerdictParseError``; the
    original code accepted any reply containing the substring "true".
    """
    stripped = text.strip()
    verdicts = []
    for candidate in _JSON_OBJ_RE.findall(stripped):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "verdict" in obj:
            value = _verdict_value(obj["verdict"])
            if value is None:
                raise VerdictParseError(f"Invalid verdict value in judge reply: {text!r}")
            verdicts.append(value)
    if len(set(verdicts)) == 1:
        return verdicts[0]
    if len(set(verdicts)) > 1:
        raise VerdictParseError(f"Conflicting verdicts in judge reply: {text!r}")
    word = stripped.strip("`*'\". \n\t!").lower()
    if word in {"true", "false"}:
        return word == "true"
    raise VerdictParseError(f"Cannot parse an unambiguous true/false verdict from judge reply: {text!r}")


def judge_answer(question: str, expected: str, actual: str, judge_llm: Any) -> bool:
    reply = judge_llm.invoke(JUDGE_PROMPT.format(question=question, expected=expected, actual=actual))
    return parse_verdict(str(getattr(reply, "content", reply)))


def evaluate_answers(questions: Sequence[Question], answer_fn: Callable[[str], Any], judge_llm: Any) -> dict[str, Any]:
    """End-to-end check: judge answers to answerable questions, expect refusals for the others."""
    rows = []
    for q in questions:
        ans = answer_fn(q.question)
        row: dict[str, Any] = {"id": q.id, "answerable": q.answerable, "answer": ans.answer, "refused": ans.refused}
        if not q.answerable:
            row["correct"] = ans.refused
        elif q.reference_answer is None:
            continue
        else:
            row["cited"] = any(s.cited for s in ans.sources)
            try:
                row["correct"] = (not ans.refused) and judge_answer(
                    q.question, q.reference_answer, ans.answer, judge_llm
                )
            except VerdictParseError as exc:
                row["correct"] = None
                row["judge_error"] = str(exc)
        rows.append(row)
    graded = [r for r in rows if r["answerable"] and r["correct"] is not None]
    unans = [r for r in rows if not r["answerable"]]
    summary = {
        "n_graded": len(graded),
        "answer_accuracy": statistics.fmean(bool(r["correct"]) for r in graded) if graded else None,
        "citation_rate": statistics.fmean(r["cited"] for r in graded) if graded else None,
        "judge_parse_errors": sum(1 for r in rows if "judge_error" in r),
        "refusal_accuracy": statistics.fmean(bool(r["correct"]) for r in unans) if unans else None,
    }
    return {"summary": summary, "per_question": rows}
