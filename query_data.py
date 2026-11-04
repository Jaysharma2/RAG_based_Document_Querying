"""Ask a question about the indexed documents (backward-compatible entry point).

    python query_data.py "How many seeds does a player start with?"

Equivalent to ``python -m rag query``; see ``python -m rag query --help`` for all options.
"""

import sys

from rag import pipeline
from rag.cli import main as _cli_main
from rag.config import Settings


def query_rag(query_text: str) -> str:
    """Original API: print the answer with its sources and return the answer text."""
    answer = pipeline.query(Settings.from_env(), query_text)
    print(answer.format())
    return answer.answer


def main(argv: list[str] | None = None) -> int:
    return _cli_main(["query", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
