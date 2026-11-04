import math
from pathlib import Path

import pytest

from rag.config import PROJECT_ROOT, Settings
from rag.embeddings import HashingEmbedder, OllamaEmbedder, default_prefixes, make_embedder, tokenize


def test_tokenize_drops_stopwords():
    assert tokenize("What is the BX-77 code?") == ["bx", "77", "code"]
    assert tokenize("What is the BX-77 code?", drop_stopwords=False)[:3] == ["what", "is", "the"]


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(64)
    v1, v2 = e.embed_query("lamp filter hours"), HashingEmbedder(64).embed_documents(["lamp filter hours"])[0]
    assert v1 == v2 and len(v1) == 64 and e.name == "hashing:64"
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0)
    # only stopwords -> reserved bucket, orthogonal to any real text
    empty = e.embed_query("what is the")
    assert empty[0] == 1.0 and sum(a * b for a, b in zip(empty, v1, strict=True)) == 0.0


def test_make_embedder_specs():
    assert make_embedder("hashing:128").name == "hashing:128"
    assert make_embedder("ollama:nomic-embed-text").name == "ollama:nomic-embed-text"
    assert make_embedder("ollama:nomic-embed-text:v1.5").name == "ollama:nomic-embed-text:v1.5"
    assert make_embedder("mxbai-embed-large").name == "ollama:mxbai-embed-large"
    with pytest.raises(ValueError):
        make_embedder("openai:text-embedding-3-small")


def test_nomic_task_prefixes_and_batching():
    class FakeClient:
        def __init__(self):
            self.batches = []

        def embed_documents(self, texts):
            self.batches.append(texts)
            return [[float(len(t))] for t in texts]

        def embed_query(self, text):
            self.batches.append([text])
            return [0.0]

    client = FakeClient()
    e = OllamaEmbedder("nomic-embed-text", batch_size=2, client=client)
    assert len(e.embed_documents(["a", "b", "c"])) == 3
    e.embed_query("q")
    assert client.batches == [["search_document: a", "search_document: b"], ["search_document: c"], ["search_query: q"]]
    assert default_prefixes("nomic-embed-text:latest") == ("search_query: ", "search_document: ")
    assert default_prefixes("some-other-model") == ("", "")


def test_settings_defaults_are_project_relative_and_retrieval_model():
    s = Settings()
    assert s.data_path == PROJECT_ROOT / "data" and s.chroma_path == PROJECT_ROOT / "chroma"
    assert s.embedder == "ollama:nomic-embed-text" and s.llm_model == "llama3.1"
    assert (s.chunk_size, s.chunk_overlap, s.top_k) == (800, 80, 5)


def test_settings_from_env():
    s = Settings.from_env(
        {
            "RAG_EMBEDDER": "hashing:64",
            "RAG_DATA_PATH": "/x/data",
            "RAG_TOP_K": "3",
            "RAG_MIN_SCORE": "0.5",
            "RAG_HYBRID": "yes",
            "RAG_CHUNK_SIZE": "",
        }
    )
    assert s.embedder == "hashing:64" and s.data_path == Path("/x/data")
    assert s.top_k == 3 and s.min_score == 0.5 and s.hybrid is True and s.chunk_size == 800
    assert s.with_overrides(top_k=None, hybrid=False).hybrid is False


@pytest.mark.parametrize("kwargs", [{"chunk_size": 0}, {"chunk_overlap": 800}, {"top_k": 0}])
def test_settings_validation(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)
