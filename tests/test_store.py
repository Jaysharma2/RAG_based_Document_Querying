import math
from pathlib import Path

import pytest

from rag.store import (
    Chunk,
    EmbedderMismatchError,
    IndexNotFoundError,
    InMemoryVectorStore,
    delete_source,
)


def _chunk(cid: str, source: str = "a.md", text: str | None = None, **meta) -> Chunk:
    return Chunk(cid, text or cid, {"source": source, "source_hash": "h", "chunking": "c", **meta})


VECS = {"x": [1.0, 0.0, 0.0], "y": [0.6, 0.8, 0.0], "z": [0.0, 0.0, 1.0]}


def _fill(store):
    store.add([_chunk("x"), _chunk("y", source="b.md"), _chunk("z", source="b.md")], list(VECS.values()))


def test_in_memory_cosine_ranking():
    store = InMemoryVectorStore("e")
    _fill(store)
    hits = store.similarity_search([2.0, 0.0, 0.0], k=3)  # norm-invariant
    assert [h.id for h in hits] == ["x", "y", "z"]
    assert [round(h.score, 6) for h in hits] == [1.0, 0.6, 0.0]


def test_in_memory_delete_and_signatures():
    store = InMemoryVectorStore("e")
    _fill(store)
    assert store.source_signatures() == {"a.md": {"h|c"}, "b.md": {"h|c"}}
    assert delete_source(store, "b.md") == 2
    assert [c.id for c in store.all_chunks()] == ["x"] and store.count() == 1


def test_dimension_mismatch_is_loud():
    store = InMemoryVectorStore("e")
    _fill(store)
    with pytest.raises(EmbedderMismatchError):
        store.similarity_search([1.0, 0.0], k=1)


# ------------------------------------------------------------------------- Chroma

chromadb = pytest.importorskip("chromadb")
from rag.store import ChromaVectorStore, chroma_client  # noqa: E402


def test_chroma_collection_uses_cosine_and_records_embedder(tmp_path: Path):
    store = ChromaVectorStore(tmp_path / "db", "docs", "hashing:3")
    meta = store._col.metadata
    assert meta["hnsw:space"] == "cosine" and meta["embedder"] == "hashing:3"
    config = getattr(store._col, "configuration", None)
    if isinstance(config, dict) and config.get("hnsw"):
        assert config["hnsw"]["space"] == "cosine"


def test_chroma_scores_match_exact_cosine_and_persist(tmp_path: Path):
    store = ChromaVectorStore(tmp_path / "db", "docs", "hashing:3")
    _fill(store)
    reopened = ChromaVectorStore(tmp_path / "db", "docs", "hashing:3", create=False)
    hits = reopened.similarity_search([2.0, 0.0, 0.0], k=5)
    assert [h.id for h in hits] == ["x", "y", "z"]
    for h, expected in zip(hits, [1.0, 0.6, 0.0], strict=True):
        assert math.isclose(h.score, expected, abs_tol=1e-5)
    assert hits[1].metadata["source"] == "b.md" and hits[1].text == "y"


def test_chroma_delete_source_and_signatures(tmp_path: Path):
    store = ChromaVectorStore(tmp_path / "db", "docs", "e")
    _fill(store)
    assert store.source_signatures() == {"a.md": {"h|c"}, "b.md": {"h|c"}}
    assert sorted(store.ids_for_source("b.md")) == ["y", "z"]
    assert delete_source(store, "b.md") == 2
    assert [c.id for c in store.all_chunks()] == ["x"] and store.count() == 1


def test_chroma_empty_query_returns_nothing(tmp_path: Path):
    assert ChromaVectorStore(tmp_path / "db", "docs", "e").similarity_search([1.0, 0.0], k=5) == []


def test_chroma_refuses_other_embedder(tmp_path: Path):
    ChromaVectorStore(tmp_path / "db", "docs", "ollama:nomic-embed-text")
    with pytest.raises(EmbedderMismatchError, match="--reset"):
        ChromaVectorStore(tmp_path / "db", "docs", "ollama:llama3.1")


def test_chroma_refuses_legacy_collection_without_metadata(tmp_path: Path):
    # Like the original index: no collection metadata => L2 distance, unknown embedder.
    client = chroma_client(tmp_path / "db")
    client.create_collection("docs", embedding_function=None)
    with pytest.raises(EmbedderMismatchError, match="no recorded embedder"):
        ChromaVectorStore(tmp_path / "db", "docs", "ollama:nomic-embed-text")


def test_chroma_refuses_l2_collection(tmp_path: Path):
    client = chroma_client(tmp_path / "db")
    client.create_collection("docs", embedding_function=None, metadata={"embedder": "e", "hnsw:space": "l2"})
    with pytest.raises(EmbedderMismatchError, match="cosine"):
        ChromaVectorStore(tmp_path / "db", "docs", "e")


def test_chroma_missing_index(tmp_path: Path):
    with pytest.raises(IndexNotFoundError):
        ChromaVectorStore(tmp_path / "nothing", "docs", "e", create=False)
    ChromaVectorStore(tmp_path / "db", "other", "e")
    with pytest.raises(IndexNotFoundError):
        ChromaVectorStore(tmp_path / "db", "docs", "e", create=False)


def test_chroma_reset_drops_only_that_collection(tmp_path: Path):
    a = ChromaVectorStore(tmp_path / "db", "docs", "e")
    _fill(a)
    ChromaVectorStore(tmp_path / "db", "keep", "e")
    assert ChromaVectorStore.reset(tmp_path / "db", "docs") is True
    assert ChromaVectorStore.reset(tmp_path / "db", "docs") is False
    assert ChromaVectorStore(tmp_path / "db", "docs", "other-embedder").count() == 0  # fresh collection
    ChromaVectorStore(tmp_path / "db", "keep", "e", create=False)  # untouched
