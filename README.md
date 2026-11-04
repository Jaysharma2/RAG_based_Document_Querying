# RAG-based Document Querying

A small, fully local **Retrieval-Augmented Generation (RAG)** command-line tool: put PDFs (or `.txt` / `.md`
notes) in `data/`, build a vector index, and ask questions. Answers cite the passages they use
(`[1]`, `[2]` with 1-based page numbers) or say *"I don't know based on the provided documents."* when
nothing relevant enough was retrieved.

* Embeddings: a retrieval-trained model served by [Ollama](https://ollama.com) (default `nomic-embed-text`).
* Vector store: [Chroma](https://www.trychroma.com/) (persistent, cosine distance).
* Generation: `llama3.1` via Ollama, temperature 0.
* Optional hybrid retrieval (dense + BM25 with Reciprocal Rank Fusion) and a reranker hook.
* Retrieval evaluation (recall@k, MRR, nDCG@k, refusal behaviour) over a labelled question set.

**What it is not:** a production service (single-user CLI, no auth/ACLs, no OCR, no streaming), and not an
evaluated system: no answer-quality or real-model retrieval numbers exist for it (see [Evaluation](#evaluation)).

Started from a public LangChain RAG tutorial; see [Credits](#credits).

## How it works

```
data/*.pdf|*.txt|*.md
   │  rag/ingest.py: pypdf text per page -> RecursiveCharacterTextSplitter (800 chars, 80 overlap)
   │                 ids "<source>:<page>:<index>", content_hash, source_hash; sync adds/updates/deletes
   ▼
Embedder (rag/embeddings.py) ── ollama:nomic-embed-text  (search_document:/search_query: prefixes)
   ▼
Chroma collection "rag_documents"  {hnsw:space: cosine, embedder: <name>}   (rag/store.py)
   ▼
Retriever (rag/retrieve.py): top fetch_k by cosine ─┬─ best score < RAG_MIN_SCORE ? -> "I don't know"
                                                    ├─ optional BM25 + RRF fusion (RAG_HYBRID=1)
                                                    └─ optional reranker hook -> top_k (5)
   ▼
Prompt (rag/generate.py): numbered passages "[n] (file, page p)", cite-or-refuse rules
   ▼
llama3.1 (Ollama, temperature 0) -> RagAnswer {answer, refused, best_score, sources[], scores[]}
```

## Quick start

Requirements: Python ≥ 3.10, [Ollama](https://ollama.com) running locally.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull nomic-embed-text      # embedding model
ollama pull llama3.1              # answer model
mkdir -p data && cp /path/to/your/*.pdf data/

python populate_database.py                     # build / sync the index (same as: python -m rag ingest)
python query_data.py "Your question here"       # answer + cited sources (same as: python -m rag query ...)
python query_data.py --json "Your question"     # structured output: answer, refused, sources, scores
python query_data.py --hybrid "error code BX-77"
python populate_database.py --reset             # drop the collection and rebuild
```

`NOT VERIFIED` here: the Ollama-backed steps (embedding with `nomic-embed-text`, generation with `llama3.1`)
could not be run in the environment used for this rewrite (no Ollama). Everything else below was run.

### Try it without Ollama (offline pipeline check)

The `hashing:<dim>` embedder is a deterministic bag-of-words stand-in used by the tests. It needs no model
server, measures word overlap rather than meaning, and must not be used to judge retrieval quality.

```bash
pip install -r requirements.txt
# separate collection, so it cannot mix with a real index in chroma/
export RAG_EMBEDDER=hashing:512 RAG_DATA_PATH=examples/synthetic_corpus RAG_COLLECTION=synthetic_demo
python populate_database.py --reset
python -m rag evaluate --questions examples/synthetic_questions.jsonl
python query_data.py "What is the capital of Australia?"   # refused before any LLM call
unset RAG_EMBEDDER RAG_DATA_PATH RAG_COLLECTION
```

Output of the last command (run on 2026-11-04):

```
Response: I don't know based on the provided documents.
(no passage passed the relevance threshold; best similarity 0.000)
```

## Configuration

All settings are optional environment variables (CLI flags such as `--data`, `--chroma`, `--embedder`,
`--k`, `--min-score`, `--hybrid` override them). Full table in [`rag/config.py`](rag/config.py).

| Variable | Default | Meaning |
|---|---|---|
| `RAG_EMBEDDER` | `ollama:nomic-embed-text` | `ollama:<model>` or `hashing:<dim>` (offline test stand-in) |
| `RAG_LLM_MODEL` / `RAG_JUDGE_MODEL` | `llama3.1` / `mistral` | Ollama models for answers / LLM judge |
| `RAG_DATA_PATH` / `RAG_CHROMA_PATH` | `<project>/data` / `<project>/chroma` | resolved against the project root, not the CWD |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `800` / `80` | characters (not tokens) |
| `RAG_TOP_K` / `RAG_FETCH_K` | `5` / `20` | chunks sent to the LLM / candidates before fusion or reranking |
| `RAG_MIN_SCORE` | `0.3` | refuse if the best cosine similarity is lower. **Uncalibrated placeholder** |
| `RAG_HYBRID` | `0` | `1` = dense + BM25 fused with RRF |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |

### Changing the embedding model requires re-indexing

Vectors from different models live in different spaces, so mixing them silently returns meaningless
neighbours. The collection therefore stores the embedder name in its metadata and is created with
`hnsw:space: cosine`. Opening it with another embedder (or a legacy collection without that metadata, or a
non-cosine one) fails loudly:

```
$ RAG_EMBEDDER=hashing:256 python query_data.py "anything"     # index was built with hashing:512
error: Collection 'synthetic_demo' in .../chroma was built with embedder 'hashing:512', but the configured
embedder is 'hashing:256'. Vectors from different models are not comparable. Re-index with
`python populate_database.py --reset`, or set RAG_EMBEDDER to the original value.
```
(exit code 2; output wrapped here)

Limitation: only the model *name* is recorded. If you `ollama pull` a newer build under the same tag, run
`--reset` yourself. `TODO(you):` record `ollama --version` and the model digests (`ollama list`) you use.

### Upgrading from the first version

The first version embedded with the generative `llama3.1` into a collection named `langchain` with Chroma's
default L2 distance. That index is not reused: the new collection is `rag_documents`. Delete the old
`chroma/` folder and run `python populate_database.py`. Chunk IDs now use paths relative to the data folder
(`manual.pdf:0:3` instead of `data/manual.pdf:0:3`).

## Keeping the index in sync

`populate_database.py` makes the index mirror `data/` (the first version only ever added new IDs):

| Change in `data/` | Result |
|---|---|
| new file | chunks embedded and added |
| unchanged file (same SHA-256, same chunking) | skipped without parsing or embedding |
| edited file (any page) | all old chunks of that file deleted, new ones added |
| deleted file | its chunks deleted |
| renamed file | old chunks deleted, new ones added |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` changed | affected files re-chunked |
| unreadable file | reported as an error; its previous chunks are kept |
| PDF without a text layer (scan) | reported; OCR is not supported |

New chunks are embedded *before* the old ones are deleted, so an Ollama outage cannot leave a file
half-indexed. Each chunk stores `source`, `page` (0-based, as in the ID), `page_label` (1-based, shown in
citations), `chunk_index`, `content_hash`, `source_hash` and `chunking`.

## Retrieval and answers

* **Scores are used.** Chroma returns cosine distances; they are converted to similarities. If the best one is
  below `RAG_MIN_SCORE`, the tool answers *"I don't know based on the provided documents."* without calling
  the LLM; otherwise chunks below the threshold are dropped. The default `0.3` is a placeholder: calibrate it
  on your own documents with `python -m rag evaluate`, which prints the best-score distribution for answerable
  and unanswerable questions.
* **Hybrid (optional):** BM25 (`rank_bm25`) over all chunks + dense results, fused with Reciprocal Rank Fusion
  (`1/(60 + rank)`). The refusal gate still uses the dense score only.
* **Reranker hook:** pass any object with `rerank(query, chunks) -> chunks` (e.g. a cross-encoder you provide);
  it receives `RAG_FETCH_K` candidates and its order decides the final top-k:

  ```python
  from rag import pipeline
  from rag.config import Settings

  answer = pipeline.query(Settings.from_env(), "question", reranker=my_cross_encoder_reranker)
  ```
* **Prompt** ([`rag/generate.py`](rag/generate.py)): passages are numbered and labelled with file and 1-based
  page; the model must cite `[n]`, reply with the exact refusal sentence when the passages are insufficient,
  and treat passages as untrusted data (a mitigation, not a guarantee, against prompt injection).
* **Structured output:** `RagAnswer` with `answer`, `refused`, `best_score` and `sources` (rank, chunk id,
  location, score, whether it was cited) plus `scores`; `--json` prints it.

## Evaluation

`python -m rag evaluate --questions <file.jsonl> [--k K] [--hybrid] [--min-score S] [--judge] [--output report.json]`

Question set format (one JSON object per line):

```json
{"id": "q13", "question": "What is the calibration code for the wind sensor?", "relevant": ["beacon_tower_manual.pdf#page=2"], "reference_answer": "BX-77"}
{"id": "u01", "question": "What is the capital of Australia?", "relevant": [], "answerable": false}
```

`relevant` lists source files or `file#page=N` (1-based). Metrics (implemented from scratch in
[`rag/evaluate.py`](rag/evaluate.py), unit-tested on hand-computed examples): recall@k, hit@k, MRR, nDCG@k
(gain `2^rel − 1`, discount `log2(rank + 1)`), plus how often the refusal gate fires on answerable
(false refusals) and unanswerable (correct refusals) questions. `--judge` additionally generates answers and
grades them with an LLM judge (`mistral`) whose reply must be exactly `{"verdict": "true"|"false"}` or a bare
`true`/`false`; anything else (e.g. *"not true"*) is reported as a parse error, never as a pass.
`NOT VERIFIED`: `--judge` needs Ollama and was only tested with fake models.

### Pipeline sanity check (not a quality result)

Run on 2026-11-04 with the **offline hashing embedder** over the committed **fictional** corpus
(`examples/synthetic_corpus/`: 6 files, 8 chunks) and `examples/synthetic_questions.jsonl` (18 questions:
15 answerable, 3 unanswerable). Commands: the offline block above, plus `--k 1`, `--hybrid` and
`--min-score 0.1` variants.

| Setting | recall@k | MRR | nDCG@k | false refusals (of 15) | correct refusals (of 3) |
|---|---|---|---|---|---|
| dense, k = 5, min-score 0.3 | 1.000 | 0.967 | 0.975 | 9 | 3 |
| dense, k = 1, min-score 0.3 | 0.933 | 0.933 | 0.933 | 9 | 3 |
| dense, k = 5, min-score 0.1 | 1.000 | 0.967 | 0.975 | 0 | 2 |
| hybrid, k = 5 and k = 1 | identical to dense | | | | |

Best cosine similarity: answerable min/median/max = 0.170 / 0.291 / 0.443; unanswerable = 0.000 / 0.068 /
0.194. What this shows: the plumbing works end to end, and a threshold must be calibrated per embedder (0.3
refuses 9 of 15 answerable questions with this stand-in). What it does not show: anything about
`nomic-embed-text`, `llama3.1` or real documents. With 8 chunks, k = 5 nearly covers the corpus, and hybrid
cannot differ from a lexical stand-in; the hybrid benefit is demonstrated only by the unit test
`test_hybrid_bm25_rescues_exact_term_query`. **Real-model retrieval and answer quality: not measured.**
`TODO(you):` run the same commands with `RAG_EMBEDDER=ollama:nomic-embed-text` (and `--judge`) on documents
you are allowed to share, and report those numbers with the model digests.

## Tests and CI

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest -q -m "not integration"      # 97 passed, 1 skipped (Python 3.14.4, 2026-11-04)
pytest -m integration                # needs Ollama + nomic-embed-text, llama3.1, mistral; skipped otherwise
```

Unit and end-to-end tests use the hashing embedder, fake LLMs, an in-memory store and a real temporary Chroma
index; PDFs are generated at test time by [`tests/pdf_helpers.py`](tests/pdf_helpers.py) (which also
generated the example PDF). The integration tests replace the original Monopoly / Ticket to Ride tests, which
targeted rulebooks that were never in this repository. CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml))
runs lint and the non-integration tests on Python 3.10 and 3.12; it has not run on GitHub from here (the same
commands were run locally on 3.14, and the pins were checked to resolve for 3.10 and 3.12).

## Requirements

Pinned in [`requirements.txt`](requirements.txt) (runtime) and `requirements-dev.txt` (pytest, ruff); the full
suite passed with exactly these versions on Python 3.14.4.

* `chromadb==1.0.8`: the original `0.5.0` has no Python 3.14 wheels; 1.0.8 is the oldest release that installs
  there (the suite also passed with 1.5.9). `posthog==5.4.0` is pinned because chromadb 1.0.8's telemetry call
  breaks with posthog ≥ 6 (telemetry is disabled here anyway).
* `langchain-text-splitters==1.1.3` (was imported but missing), `langchain-ollama==1.1.0` (replaces the deprecated
  `langchain_community` Ollama classes), `langchain-core==1.7.4` (older lines are affected by CVE-2025-68664).
* `pypdf==6.21.4`, `rank-bm25==0.2.2`. Removed: duplicate `chromadb`, unused `langchain`, `langchain-community`,
  `tiktoken`, `boto3`. Transitive dependencies are not locked (`TODO(you):` add a lock file if you need
  bit-for-bit reproducibility).

## Data

No documents are included: `data/` and `chroma/` are git-ignored, so bring your own files and do not commit
personal documents. `examples/synthetic_corpus/` is fictional text written for the tests.

## Limitations

* No real-model evaluation (see above); the default `RAG_MIN_SCORE` is uncalibrated.
* Character-based chunking per page: sentences crossing a page boundary are split; no table/layout handling,
  no OCR for scanned PDFs, no header/footer cleanup.
* BM25 is rebuilt in memory from all chunks once per process, and sync reads all chunk metadata: fine for
  small personal corpora, not for millions of chunks.
* The refusal gate relies on one similarity threshold; LLM refusals are detected only when the model returns
  the exact refusal sentence. Citations are checked for range, not for whether they support the claim.
* Prompt-injection mitigation is only an instruction to the model.
* Ollama's context window (`num_ctx`) is not set; if you raise `RAG_TOP_K` or the chunk size a lot, prompts
  may be truncated silently.
* Stateless single-turn CLI; no conversation memory, no streaming.

## Credits

Started from the public LangChain RAG tutorial by **pixegami**:
<https://github.com/pixegami/rag-tutorial-v2>. The first version of this repository followed its structure
(`populate_database.py`, `query_data.py`, `get_embedding_function.py`, `test_rag.py` including the Monopoly /
Ticket to Ride tests, the Mistral judge and the `source:page:index` chunk IDs). Compared with the tutorial,
the first version switched the embedder (tutorial: AWS Bedrock, with `nomic-embed-text` via Ollama as a
commented-out alternative) and the answer model (tutorial: `mistral`) to `llama3.1`. The current `rag/` package
is a rewrite that keeps the tutorial's idea of deterministic chunk IDs for incremental ingestion.
`TODO(you):` confirm what else you changed or added in the first version. The tutorial repository has no
license file; the MIT license below covers this repository's own code.

## License

[MIT](LICENSE) © 2024 Jay Sharma
