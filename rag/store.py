"""Vector stores behind a small interface: an in-memory store (tests) and Chroma (persistent).

Similarity scores returned by ``similarity_search`` are **cosine similarities** (higher is
better, 1.0 = same direction) for both implementations. The Chroma collection is created with
``hnsw:space = cosine`` explicitly (the original code used Chroma's default, L2) and records the
embedder name in its metadata; opening it with a different embedder raises
``EmbedderMismatchError`` instead of silently returning meaningless neighbours.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

SCHEMA_VERSION = 2  # bump when chunk IDs / metadata layout change in an incompatible way


@dataclass(frozen=True)
class Chunk:
    """A chunk of text plus metadata (``source``, ``page``, ``content_hash``, ...)."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScoredChunk:
    id: str
    text: str
    metadata: dict[str, Any]
    score: float  # cosine similarity


class EmbedderMismatchError(RuntimeError):
    """The index was built with a different embedder (or distance) than the one configured."""


class IndexNotFoundError(RuntimeError):
    """Querying an index that was never built."""


class VectorStore(Protocol):
    embedder_name: str

    def add(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None: ...

    def delete(self, ids: Sequence[str]) -> None: ...

    def ids_for_source(self, source: str) -> list[str]: ...

    def source_signatures(self) -> dict[str, set[str]]: ...

    def similarity_search(self, embedding: Sequence[float], k: int) -> list[ScoredChunk]: ...

    def all_chunks(self) -> list[Chunk]: ...

    def count(self) -> int: ...


def delete_source(store: VectorStore, source: str) -> int:
    """Delete every chunk of ``source``; returns how many were removed."""
    ids = store.ids_for_source(source)
    if ids:
        store.delete(ids)
    return len(ids)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise EmbedderMismatchError(f"Embedding dimension mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def source_signature(meta: dict[str, Any]) -> str:
    """What a source was indexed from: file content hash + chunking parameters."""
    return f"{meta.get('source_hash', '')}|{meta.get('chunking', '')}"


def _signatures_from(metadatas: Sequence[dict[str, Any] | None]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for meta in metadatas:
        if not meta or "source" not in meta:
            continue
        out.setdefault(str(meta["source"]), set()).add(source_signature(meta))
    return out


class InMemoryVectorStore:
    """Exact (brute-force) cosine search over Python lists. Fine for tests and tiny corpora."""

    def __init__(self, embedder_name: str) -> None:
        self.embedder_name = embedder_name
        self._rows: dict[str, tuple[Chunk, list[float]]] = {}

    def add(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        for chunk, emb in zip(chunks, embeddings, strict=True):
            self._rows[chunk.id] = (chunk, list(emb))

    def delete(self, ids: Sequence[str]) -> None:
        for i in ids:
            self._rows.pop(i, None)

    def ids_for_source(self, source: str) -> list[str]:
        return [cid for cid, (chunk, _) in self._rows.items() if chunk.metadata.get("source") == source]

    def source_signatures(self) -> dict[str, set[str]]:
        return _signatures_from([chunk.metadata for chunk, _ in self._rows.values()])

    def similarity_search(self, embedding: Sequence[float], k: int) -> list[ScoredChunk]:
        scored = [
            ScoredChunk(chunk.id, chunk.text, dict(chunk.metadata), _cosine(embedding, emb))
            for chunk, emb in self._rows.values()
        ]
        scored.sort(key=lambda s: (-s.score, s.id))
        return scored[:k]

    def all_chunks(self) -> list[Chunk]:
        return [chunk for chunk, _ in self._rows.values()]

    def count(self) -> int:
        return len(self._rows)


def chroma_client(path: str | Path) -> Any:
    """Persistent Chroma client. Chroma keeps one client per path and refuses a second one with
    different settings, so every caller in this package goes through this function."""
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    return chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))


class ChromaVectorStore:
    """Persistent Chroma collection with cosine distance and an embedder-identity check."""

    def __init__(self, path: str | Path, collection: str, embedder_name: str, create: bool = True) -> None:
        self.path = Path(path)
        self.collection_name = collection
        self.embedder_name = embedder_name
        if not create and not self.path.exists():
            raise IndexNotFoundError(f"No index at {self.path}. Build it first: python populate_database.py")
        self._client = chroma_client(self.path)
        existing = {c if isinstance(c, str) else c.name for c in self._client.list_collections()}
        if collection in existing:
            self._col = self._client.get_collection(collection, embedding_function=None)
            self._check_metadata(self._col.metadata or {})
        elif create:
            self._col = self._client.create_collection(
                collection,
                embedding_function=None,  # we always pass vectors explicitly
                metadata={"hnsw:space": "cosine", "embedder": embedder_name, "schema_version": SCHEMA_VERSION},
            )
        else:
            raise IndexNotFoundError(
                f"Collection {collection!r} not found in {self.path}. Build it first: python populate_database.py"
            )

    def _check_metadata(self, meta: dict[str, Any]) -> None:
        stored = meta.get("embedder")
        if stored != self.embedder_name:
            what = f"embedder {stored!r}" if stored else "no recorded embedder (an index from the original code?)"
            raise EmbedderMismatchError(
                f"Collection {self.collection_name!r} in {self.path} was built with {what}, but the configured "
                f"embedder is {self.embedder_name!r}. Vectors from different models are not comparable. "
                "Re-index with `python populate_database.py --reset`, or set RAG_EMBEDDER to the original value."
            )
        if meta.get("hnsw:space") != "cosine":
            raise EmbedderMismatchError(
                f"Collection {self.collection_name!r} uses distance {meta.get('hnsw:space', 'l2 (default)')!r}, "
                "expected 'cosine'. Re-index with `python populate_database.py --reset`."
            )

    @staticmethod
    def reset(path: str | Path, collection: str) -> bool:
        """Delete one collection (not the whole directory). Returns True if it existed."""
        if not Path(path).exists():
            return False
        client = chroma_client(path)
        existing = {c if isinstance(c, str) else c.name for c in client.list_collections()}
        if collection not in existing:
            return False
        client.delete_collection(collection)
        return True

    def add(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        if not chunks:
            return
        self._col.add(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[dict(c.metadata) for c in chunks],
            embeddings=[list(map(float, e)) for e in embeddings],
        )

    def delete(self, ids: Sequence[str]) -> None:
        if ids:
            self._col.delete(ids=list(ids))

    def ids_for_source(self, source: str) -> list[str]:
        return list(self._col.get(where={"source": source}, include=[])["ids"])

    def source_signatures(self) -> dict[str, set[str]]:
        return _signatures_from(self._col.get(include=["metadatas"])["metadatas"] or [])

    def similarity_search(self, embedding: Sequence[float], k: int) -> list[ScoredChunk]:
        n = self.count()
        if n == 0:
            return []
        res = self._col.query(
            query_embeddings=[list(map(float, embedding))],
            n_results=min(k, n),
            include=["documents", "metadatas", "distances"],
        )
        out = [
            # Chroma's cosine *distance* is 1 - cosine similarity.
            ScoredChunk(cid, doc or "", dict(meta or {}), 1.0 - float(dist))
            for cid, doc, meta, dist in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
            )
        ]
        out.sort(key=lambda s: (-s.score, s.id))
        return out

    def all_chunks(self) -> list[Chunk]:
        res = self._col.get(include=["documents", "metadatas"])
        return [
            Chunk(cid, doc or "", dict(meta or {}))
            for cid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"], strict=True)
        ]

    def count(self) -> int:
        return int(self._col.count())
