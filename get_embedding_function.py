"""Backward-compatible helper: the embedder configured by RAG_EMBEDDER (default ollama:nomic-embed-text).

The original returned ``OllamaEmbeddings(model="llama3.1")`` - a generative LLM, not a
retrieval-trained embedding model. Changing the embedder requires re-indexing
(``python populate_database.py --reset``); the index refuses to open with a different embedder.
"""

from rag.config import Settings
from rag.embeddings import Embedder, make_embedder


def get_embedding_function() -> Embedder:
    settings = Settings.from_env()
    return make_embedder(settings.embedder, settings.ollama_base_url)
