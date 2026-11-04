"""Embedding models behind one tiny interface.

* ``ollama:<model>`` - a retrieval-trained embedding model served by Ollama (default
  ``ollama:nomic-embed-text``). The original project used the *generative* ``llama3.1`` here.
* ``hashing:<dim>`` - a deterministic, offline bag-of-words feature-hashing embedder. It exists
  only so the pipeline can be tested without a model server; it measures lexical overlap,
  not meaning, and must not be used to judge retrieval quality.

The embedder's ``name`` is stored in the vector-store metadata. Vectors from different
embedders are not comparable, so changing the embedder requires a full re-index.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any, Protocol, runtime_checkable

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
STOPWORDS = frozenset(
    """a an and are as at be by can do does for from has have how i if in into is it its
    many much of on or that the their them there these this to was what when where which who
    why will with you your""".split()
)


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    """Lower-case word tokens (used by the hashing embedder and BM25)."""
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


@runtime_checkable
class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Signed feature hashing of word counts, L2-normalised. Deterministic across processes."""

    def __init__(self, dim: int = 512) -> None:
        if dim < 2:
            raise ValueError("dim must be >= 2")
        self.dim = dim
        self.name = f"hashing:{dim}"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        counts = Counter(tokenize(text))
        if not counts:
            # Bucket 0 is reserved for "no content words": similarity 0 with every real text.
            vec[0] = 1.0
            return vec
        for token, count in counts.items():
            h = int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")
            index = 1 + h % (self.dim - 1)
            sign = 1.0 if (h >> 63) == 0 else -1.0
            vec[index] += sign * count
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:  # all hashed counts cancelled out (extremely unlikely)
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


# Task prefixes required by some embedding models (see their model cards).
_KNOWN_PREFIXES: dict[str, tuple[str, str]] = {
    # nomic-embed-text: "search_query: " for queries, "search_document: " for passages.
    "nomic-embed-text": ("search_query: ", "search_document: "),
    # mxbai-embed-large: instruction on the query side only.
    "mxbai-embed-large": ("Represent this sentence for searching relevant passages: ", ""),
}


def default_prefixes(model: str) -> tuple[str, str]:
    base = model.split(":", 1)[0]
    return _KNOWN_PREFIXES.get(base, ("", ""))


class OllamaEmbedder:
    """Retrieval embedding model served by Ollama (``/api/embed``, batched)."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        batch_size: int = 64,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.batch_size = batch_size
        self.name = f"ollama:{model}"
        self.query_prefix, self.document_prefix = default_prefixes(model)
        self._client = client  # injectable for tests

    def _get_client(self) -> Any:
        if self._client is None:
            from langchain_ollama import OllamaEmbeddings

            self._client = OllamaEmbeddings(model=self.model, base_url=self.base_url)
        return self._client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [self.document_prefix + t for t in texts[start : start + self.batch_size]]
            out.extend(client.embed_documents(batch))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._get_client().embed_query(self.query_prefix + text)


def make_embedder(spec: str, ollama_base_url: str = "http://localhost:11434") -> Embedder:
    """Build an embedder from ``<provider>:<model>`` (a bare model name means Ollama)."""
    provider, sep, model = spec.partition(":")
    if not sep:
        provider, model = "ollama", spec
    provider = provider.strip().lower()
    if provider == "ollama":
        if not model:
            raise ValueError("ollama embedder needs a model name, e.g. 'ollama:nomic-embed-text'")
        return OllamaEmbedder(model=model, base_url=ollama_base_url)
    if provider == "hashing":
        return HashingEmbedder(dim=int(model) if model else 512)
    raise ValueError(f"Unknown embedder provider {provider!r} in {spec!r} (use 'ollama:<model>' or 'hashing:<dim>')")
