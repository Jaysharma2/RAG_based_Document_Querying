"""Wiring: build the embedder, store, retriever and LLM from ``Settings``.

Every function accepts injected components so tests can run without Ollama.
"""

from __future__ import annotations

from .config import Settings
from .embeddings import Embedder, make_embedder
from .generate import LLM, RagAnswer, answer_question, make_llm
from .ingest import SyncReport, sync_directory
from .retrieve import Reranker, Retriever
from .store import ChromaVectorStore, VectorStore


def build_embedder(settings: Settings) -> Embedder:
    return make_embedder(settings.embedder, settings.ollama_base_url)


def open_store(settings: Settings, embedder: Embedder, create: bool = False) -> ChromaVectorStore:
    return ChromaVectorStore(settings.chroma_path, settings.collection, embedder.name, create=create)


def build_retriever(
    settings: Settings, store: VectorStore, embedder: Embedder, reranker: Reranker | None = None
) -> Retriever:
    return Retriever(
        store,
        embedder,
        top_k=settings.top_k,
        fetch_k=settings.fetch_k,
        min_score=settings.min_score,
        hybrid=settings.hybrid,
        rrf_k=settings.rrf_k,
        reranker=reranker,
    )


def ingest(
    settings: Settings, reset: bool = False, embedder: Embedder | None = None, store: VectorStore | None = None
) -> tuple[SyncReport, VectorStore]:
    embedder = embedder or build_embedder(settings)
    if store is None:
        if reset:
            ChromaVectorStore.reset(settings.chroma_path, settings.collection)
        store = open_store(settings, embedder, create=True)
    report = sync_directory(settings.data_path, store, embedder, settings.chunk_size, settings.chunk_overlap)
    return report, store


def query(
    settings: Settings,
    question: str,
    llm: LLM | None = None,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    reranker: Reranker | None = None,
) -> RagAnswer:
    embedder = embedder or build_embedder(settings)
    store = store or open_store(settings, embedder, create=False)
    retriever = build_retriever(settings, store, embedder, reranker)
    llm = llm or make_llm(settings.llm_model, settings.ollama_base_url)
    return answer_question(question, retriever, llm)
