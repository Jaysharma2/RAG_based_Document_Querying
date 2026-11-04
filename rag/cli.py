"""Command line: ``python -m rag {ingest,query,evaluate}``.

``populate_database.py`` and ``query_data.py`` are kept as thin wrappers for backward compatibility.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import pipeline
from .config import Settings
from .evaluate import evaluate_answers, evaluate_retrieval, load_questions
from .generate import answer_question, make_llm
from .store import EmbedderMismatchError, IndexNotFoundError


def _common() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--data", type=Path, help="data folder (env RAG_DATA_PATH)")
    p.add_argument("--chroma", type=Path, help="Chroma directory (env RAG_CHROMA_PATH)")
    p.add_argument("--collection", help="Chroma collection (env RAG_COLLECTION)")
    p.add_argument("--embedder", help="e.g. ollama:nomic-embed-text or hashing:512 (env RAG_EMBEDDER)")
    return p


def _retrieval_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--k", type=int, help="chunks to retrieve (env RAG_TOP_K)")
    p.add_argument("--min-score", type=float, help="refusal threshold on cosine similarity (env RAG_MIN_SCORE)")
    p.add_argument("--hybrid", action="store_true", default=None, help="dense + BM25 with RRF (env RAG_HYBRID=1)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rag", description="Local RAG over your PDFs/notes.")
    sub = parser.add_subparsers(dest="command", required=True)

    ing = sub.add_parser("ingest", parents=[_common()], help="sync the index with the data folder")
    ing.add_argument("--reset", action="store_true", help="delete the collection first, then rebuild")
    ing.add_argument("--chunk-size", type=int, help="env RAG_CHUNK_SIZE")
    ing.add_argument("--chunk-overlap", type=int, help="env RAG_CHUNK_OVERLAP")

    q = sub.add_parser("query", parents=[_common()], help="answer a question with citations")
    q.add_argument("query_text", help="the question")
    _retrieval_flags(q)
    q.add_argument("--json", action="store_true", help="print the structured answer as JSON")

    ev = sub.add_parser("evaluate", parents=[_common()], help="retrieval metrics over a labelled JSONL set")
    ev.add_argument("--questions", type=Path, required=True, help="JSONL question set")
    _retrieval_flags(ev)
    ev.add_argument("--judge", action="store_true", help="also generate answers and grade them with the LLM judge")
    ev.add_argument("--output", type=Path, help="write the full JSON report here")
    return parser


def settings_from_args(args: argparse.Namespace) -> Settings:
    return Settings.from_env().with_overrides(
        data_path=getattr(args, "data", None),
        chroma_path=getattr(args, "chroma", None),
        collection=getattr(args, "collection", None),
        embedder=getattr(args, "embedder", None),
        chunk_size=getattr(args, "chunk_size", None),
        chunk_overlap=getattr(args, "chunk_overlap", None),
        top_k=getattr(args, "k", None),
        min_score=getattr(args, "min_score", None),
        hybrid=getattr(args, "hybrid", None),
    )


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, dict):
        return ", ".join(f"{k}={_fmt(v)}" for k, v in value.items())
    return str(value)


def cmd_ingest(settings: Settings, reset: bool) -> int:
    if reset:
        print(f"Resetting collection {settings.collection!r} in {settings.chroma_path}")
    report, store = pipeline.ingest(settings, reset=reset)
    print(report.summary())
    print(f"Chunks in index: {store.count()} (embedder {settings.embedder}, cosine distance)")
    return 1 if report.failed else 0


def cmd_query(settings: Settings, question: str, as_json: bool) -> int:
    answer = pipeline.query(settings, question)
    print(json.dumps(answer.to_dict(), indent=2) if as_json else answer.format())
    return 0


def cmd_evaluate(settings: Settings, questions_path: Path, judge: bool, output: Path | None) -> int:
    questions = load_questions(questions_path)
    embedder = pipeline.build_embedder(settings)
    store = pipeline.open_store(settings, embedder, create=False)
    retriever = pipeline.build_retriever(settings, store, embedder)
    report = evaluate_retrieval(questions, retriever, k=settings.top_k)
    mode = "hybrid (dense+BM25, RRF)" if settings.hybrid else "dense"
    print(f"Retrieval evaluation: {questions_path} | embedder {settings.embedder} | {mode} | chunks {store.count()}")
    for key, value in report["summary"].items():
        print(f"  {key:24s} {_fmt(value)}")
    if judge:
        llm = make_llm(settings.llm_model, settings.ollama_base_url)
        judge_llm = make_llm(settings.judge_model, settings.ollama_base_url)
        report["answers"] = evaluate_answers(questions, lambda q: answer_question(q, retriever, llm), judge_llm)
        print(f"Answer evaluation (generator {settings.llm_model}, judge {settings.judge_model}):")
        for key, value in report["answers"]["summary"].items():
            print(f"  {key:24s} {_fmt(value)}")
    if output:
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Full report written to {output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = settings_from_args(args)
    try:
        if args.command == "ingest":
            return cmd_ingest(settings, args.reset)
        if args.command == "query":
            return cmd_query(settings, args.query_text, args.json)
        return cmd_evaluate(settings, args.questions, args.judge, args.output)
    except (EmbedderMismatchError, IndexNotFoundError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        if not _is_connection_error(exc):
            raise
        models = [settings.llm_model]
        provider, _, embed_model = settings.embedder.partition(":")
        if provider == "ollama" and embed_model:
            models.insert(0, embed_model)
        pulls = " and ".join(f"`ollama pull {m}`" for m in models)
        print(
            f"error: cannot reach Ollama at {settings.ollama_base_url} ({exc}). "
            f"Start it with `ollama serve` and pull the models: {pulls}.",
            file=sys.stderr,
        )
        return 3


def _is_connection_error(exc: BaseException) -> bool:
    """The ollama client raises ConnectionError for some calls but lets httpx errors escape from
    streaming generation."""
    try:
        import httpx

        kinds: tuple[type[BaseException], ...] = (ConnectionError, httpx.ConnectError, httpx.ConnectTimeout)
    except ImportError:  # pragma: no cover - httpx comes with the ollama client
        kinds = (ConnectionError,)
    return isinstance(exc, kinds)


if __name__ == "__main__":
    raise SystemExit(main())
