"""Retrieval: dense search with a similarity threshold, optional BM25 hybrid (RRF) and a reranker hook.

Refusal gate: if the best dense cosine similarity is below ``min_score`` the retriever reports
``sufficient=False`` and returns no chunks, so the caller can answer "I don't know" without
calling the LLM. The gate always uses the dense score; in hybrid mode BM25 can add or re-order
candidates but cannot override a refusal.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

from .embeddings import Embedder, tokenize
from .store import Chunk, VectorStore


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    text: str
    metadata: dict[str, Any]
    score: float  # ranking score: cosine similarity (dense), RRF score (hybrid) or reranker score
    dense_score: float | None = None  # cosine similarity, if the chunk was a dense candidate
    bm25_score: float | None = None


@dataclass(frozen=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]
    best_dense_score: float | None
    sufficient: bool  # best_dense_score >= min_score


class Reranker(Protocol):
    """Re-order candidates, e.g. with a cross-encoder. Must return a (sub)list of the input."""

    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]: ...


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]:
    """RRF (Cormack et al., 2009): score(d) = sum over rankings of 1 / (k + rank_d), rank 1-based."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


class BM25Index:
    """Okapi BM25 over the chunks currently in the store (built once per Retriever).

    Candidates are the chunks sharing at least one query term, ranked by BM25 score. (Filtering on
    ``score > 0`` would be wrong in small corpora: Okapi IDF is 0 for a term in exactly half of the
    chunks and is floored to a small epsilon above that.)
    """

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        tokenized = [tokenize(c.text) for c in self.chunks]
        self._vocab = [set(t) for t in tokenized]
        self._bm25 = None
        if self.chunks:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([t or ["<empty>"] for t in tokenized])

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        tokens = tokenize(query)
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        query_terms = set(tokens)
        matches = [
            (chunk, float(score))
            for chunk, score, vocab in zip(self.chunks, scores, self._vocab, strict=True)
            if vocab & query_terms
        ]
        matches.sort(key=lambda cs: (-cs[1], cs[0].id))
        return matches[:k]


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        top_k: int = 5,
        fetch_k: int = 20,
        min_score: float = 0.3,
        hybrid: bool = False,
        rrf_k: int = 60,
        reranker: Reranker | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.top_k = top_k
        self.fetch_k = max(fetch_k, top_k)
        self.min_score = min_score
        self.hybrid = hybrid
        self.rrf_k = rrf_k
        self.reranker = reranker
        self._bm25: BM25Index | None = None

    def _bm25_index(self) -> BM25Index:
        if self._bm25 is None:
            self._bm25 = BM25Index(self.store.all_chunks())
        return self._bm25

    def retrieve(self, query: str, k: int | None = None, apply_threshold: bool = True) -> RetrievalResult:
        """Top-``k`` chunks for ``query``. With ``apply_threshold=False`` the ranking is returned even
        when the refusal gate would fire (used by the evaluation to score the ranking itself)."""
        k = self.top_k if k is None else k
        n_candidates = max(self.fetch_k, k) if (self.hybrid or self.reranker) else k
        dense = self.store.similarity_search(self.embedder.embed_query(query), n_candidates)
        best = dense[0].score if dense else None
        sufficient = best is not None and best >= self.min_score
        if apply_threshold:
            if not sufficient:
                return RetrievalResult([], best, False)
            dense = [d for d in dense if d.score >= self.min_score]

        candidates = [RetrievedChunk(d.id, d.text, d.metadata, d.score, dense_score=d.score) for d in dense]
        if self.hybrid:
            candidates = self._fuse(query, candidates, n_candidates)
        if self.reranker is not None:
            candidates = self.reranker.rerank(query, candidates)
        return RetrievalResult(candidates[:k], best, sufficient)

    def _fuse(self, query: str, dense: list[RetrievedChunk], n: int) -> list[RetrievedChunk]:
        sparse = self._bm25_index().search(query, n)
        by_id: dict[str, RetrievedChunk] = {c.id: c for c in dense}
        bm25_scores = {chunk.id: score for chunk, score in sparse}
        for chunk, _ in sparse:
            if chunk.id not in by_id:
                by_id[chunk.id] = RetrievedChunk(chunk.id, chunk.text, dict(chunk.metadata), 0.0)
        fused = reciprocal_rank_fusion([[c.id for c in dense], [c.id for c, _ in sparse]], k=self.rrf_k)
        ordered = sorted(fused, key=lambda cid: (-fused[cid], cid))
        return [replace(by_id[cid], score=fused[cid], bm25_score=bm25_scores.get(cid)) for cid in ordered]
