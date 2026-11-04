import math

import pytest

from rag.ingest import sync_directory
from rag.retrieve import BM25Index, RetrievedChunk, Retriever, reciprocal_rank_fusion
from rag.store import Chunk, InMemoryVectorStore


def test_rrf_hand_computed():
    scores = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]], k=60)
    assert math.isclose(scores["a"], 1 / 61 + 1 / 62)
    assert math.isclose(scores["b"], 1 / 62)
    assert math.isclose(scores["c"], 1 / 63 + 1 / 61)
    assert sorted(scores, key=scores.get, reverse=True) == ["a", "c", "b"]


@pytest.fixture
def indexed(corpus_dir, memory_store, embedder):
    sync_directory(corpus_dir, memory_store, embedder)
    return memory_store


def test_relevant_query_passes_gate(indexed, embedder):
    res = Retriever(indexed, embedder, top_k=3, min_score=0.1).retrieve("annealing oven glass cooling hours")
    assert res.sufficient and res.chunks[0].metadata["source"] == "glassworks_safety.txt"
    assert all(c.dense_score is not None and c.dense_score >= 0.1 for c in res.chunks)
    scores = [c.score for c in res.chunks]
    assert scores == sorted(scores, reverse=True)


def test_unrelated_query_is_refused_but_ranking_still_available(indexed, embedder):
    r = Retriever(indexed, embedder, top_k=3, min_score=0.3)
    gated = r.retrieve("capital of Australia")
    assert not gated.sufficient and gated.chunks == []
    assert gated.best_dense_score is not None and gated.best_dense_score < 0.3
    ungated = r.retrieve("capital of Australia", apply_threshold=False)
    assert len(ungated.chunks) == 3 and not ungated.sufficient


def test_chunks_below_threshold_are_dropped(indexed, embedder):
    res = Retriever(indexed, embedder, top_k=5, min_score=0.2).retrieve("ferry crossing Marrow Island minutes")
    assert res.sufficient and all(c.score >= 0.2 for c in res.chunks)


class ConstantEmbedder:
    """Semantically blind: all vectors identical, so dense ranking cannot find anything specific."""

    name = "constant"

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def _blind_store():
    store = InMemoryVectorStore("constant")
    chunks = [Chunk(f"doc{i}", f"filler text number {i} about lamps", {"source": f"d{i}.md"}) for i in range(8)]
    chunks.append(Chunk("zz-target", "the wind sensor calibration code is BX-77", {"source": "manual.md"}))
    store.add(chunks, ConstantEmbedder().embed_documents([c.text for c in chunks]))
    return store


def test_hybrid_bm25_rescues_exact_term_query():
    store = _blind_store()
    dense = Retriever(store, ConstantEmbedder(), top_k=3, min_score=0.0).retrieve("BX-77 calibration code")
    assert "zz-target" not in [c.id for c in dense.chunks]  # ties broken by id -> doc0, doc1, doc2
    hybrid = Retriever(store, ConstantEmbedder(), top_k=3, fetch_k=20, min_score=0.0, hybrid=True)
    res = hybrid.retrieve("BX-77 calibration code")
    assert res.chunks[0].id == "zz-target"
    assert res.chunks[0].bm25_score is not None and res.chunks[0].bm25_score > 0


def test_bm25_index_edge_cases():
    assert BM25Index([]).search("anything", 5) == []
    idx = BM25Index([Chunk("a", "alpha beta", {}), Chunk("b", "gamma", {})])
    assert idx.search("the of", 5) == []  # only stopwords
    assert idx.search("delta", 5) == []  # no shared term
    # "gamma" is in exactly half of the chunks -> Okapi IDF = 0, but it is still a lexical match.
    assert [(c.id, s) for c, s in idx.search("gamma", 5)] == [("b", 0.0)]


def test_reranker_hook_sees_fetch_k_candidates_and_controls_order(indexed, embedder):
    seen = {}

    class ReverseReranker:
        def rerank(self, query, chunks: list[RetrievedChunk]):
            seen["n"] = len(chunks)
            return list(reversed(chunks))

    base = Retriever(indexed, embedder, top_k=2, fetch_k=4, min_score=-1.0)
    rr = Retriever(indexed, embedder, top_k=2, fetch_k=4, min_score=-1.0, reranker=ReverseReranker())
    q = "seed tokens lantern cards"
    plain = base.retrieve(q, k=4).chunks
    reranked = rr.retrieve(q).chunks
    assert seen["n"] == 4
    assert [c.id for c in reranked] == [c.id for c in reversed(plain)][:2]
