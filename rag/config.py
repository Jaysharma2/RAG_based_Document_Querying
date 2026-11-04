"""Runtime settings, read from environment variables (all optional).

| Variable            | Default                      | Meaning                                              |
|---------------------|------------------------------|------------------------------------------------------|
| RAG_DATA_PATH       | <project>/data               | Folder with your .pdf / .txt / .md files             |
| RAG_CHROMA_PATH     | <project>/chroma             | Persistent Chroma directory                          |
| RAG_COLLECTION      | rag_documents                | Chroma collection name                               |
| RAG_EMBEDDER        | ollama:nomic-embed-text      | `<provider>:<model>`; providers: ollama, hashing     |
| RAG_LLM_MODEL       | llama3.1                     | Ollama model used to write answers                   |
| RAG_JUDGE_MODEL     | mistral                      | Ollama model used as LLM judge in evaluation         |
| OLLAMA_BASE_URL     | http://localhost:11434       | Ollama server                                        |
| RAG_CHUNK_SIZE      | 800                          | Characters per chunk                                 |
| RAG_CHUNK_OVERLAP   | 80                           | Characters of overlap between chunks                 |
| RAG_TOP_K           | 5                            | Chunks passed to the LLM                             |
| RAG_FETCH_K         | 20                           | Candidates per retriever before fusion / reranking   |
| RAG_MIN_SCORE       | 0.3                          | Min cosine similarity of the best chunk, else refuse |
| RAG_HYBRID          | 0                            | 1 = dense + BM25 fused with Reciprocal Rank Fusion   |

Relative default paths are resolved against the project root (not the current working
directory), so the CLIs behave the same wherever they are started from.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    data_path: Path = PROJECT_ROOT / "data"
    chroma_path: Path = PROJECT_ROOT / "chroma"
    collection: str = "rag_documents"
    embedder: str = "ollama:nomic-embed-text"
    llm_model: str = "llama3.1"
    judge_model: str = "mistral"
    ollama_base_url: str = "http://localhost:11434"
    chunk_size: int = 800
    chunk_overlap: int = 80
    top_k: int = 5
    fetch_k: int = 20
    # Uncalibrated placeholder: tune it on your own corpus with `python -m rag evaluate`.
    min_score: float = 0.3
    hybrid: bool = False
    rrf_k: int = 60

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        if self.top_k <= 0 or self.fetch_k <= 0:
            raise ValueError("top_k and fetch_k must be > 0")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        base = cls()
        overrides: dict[str, object] = {}
        mapping: dict[str, tuple[str, type]] = {
            "RAG_DATA_PATH": ("data_path", Path),
            "RAG_CHROMA_PATH": ("chroma_path", Path),
            "RAG_COLLECTION": ("collection", str),
            "RAG_EMBEDDER": ("embedder", str),
            "RAG_LLM_MODEL": ("llm_model", str),
            "RAG_JUDGE_MODEL": ("judge_model", str),
            "OLLAMA_BASE_URL": ("ollama_base_url", str),
            "RAG_CHUNK_SIZE": ("chunk_size", int),
            "RAG_CHUNK_OVERLAP": ("chunk_overlap", int),
            "RAG_TOP_K": ("top_k", int),
            "RAG_FETCH_K": ("fetch_k", int),
            "RAG_MIN_SCORE": ("min_score", float),
            "RAG_HYBRID": ("hybrid", _bool),
        }
        for var, (field, cast) in mapping.items():
            raw = env.get(var)
            if raw is not None and raw.strip() != "":
                overrides[field] = cast(raw.strip())
        return replace(base, **overrides)

    def with_overrides(self, **kwargs: object) -> Settings:
        """Return a copy with the non-None keyword arguments applied (used by the CLI flags)."""
        return replace(self, **{k: v for k, v in kwargs.items() if v is not None})
