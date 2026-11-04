from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from rag.embeddings import HashingEmbedder
from rag.store import InMemoryVectorStore

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_CORPUS = ROOT / "examples" / "synthetic_corpus"
EXAMPLE_QUESTIONS = ROOT / "examples" / "synthetic_questions.jsonl"


class FakeLLM:
    """Records prompts; replies with a fixed string or ``reply(prompt)``."""

    def __init__(self, reply: str | Callable[[str], str] = "ok [1]") -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply(prompt) if callable(self.reply) else self.reply


class CountingEmbedder(HashingEmbedder):
    """Hashing embedder that counts how many texts it embedded (to prove unchanged files are skipped)."""

    def __init__(self, dim: int = 512) -> None:
        super().__init__(dim)
        self.embedded: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return super().embed_documents(texts)


@pytest.fixture
def embedder() -> CountingEmbedder:
    return CountingEmbedder()


@pytest.fixture
def memory_store(embedder: CountingEmbedder) -> InMemoryVectorStore:
    return InMemoryVectorStore(embedder.name)


@pytest.fixture
def corpus_dir(tmp_path: Path) -> Path:
    """A writable copy of the synthetic example corpus."""
    target = tmp_path / "data"
    shutil.copytree(EXAMPLE_CORPUS, target)
    return target
