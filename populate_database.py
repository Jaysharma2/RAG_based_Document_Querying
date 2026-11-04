"""Build or update the vector index from the data folder (backward-compatible entry point).

    python populate_database.py            # sync: add new, re-embed edited, drop deleted files
    python populate_database.py --reset    # delete the collection and rebuild it

Equivalent to ``python -m rag ingest``; see ``python -m rag ingest --help`` for all options.
"""

import sys

from rag.cli import main as _cli_main


def main(argv: list[str] | None = None) -> int:
    return _cli_main(["ingest", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
