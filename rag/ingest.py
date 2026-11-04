"""Load documents, split them into chunks and keep the vector store in sync with ``data/``.

Sync semantics (the original code was add-only):

* new file                  -> its chunks are embedded and added
* edited file               -> all old chunks of that file are deleted, new ones added
* unchanged file            -> skipped without parsing (file SHA-256 + chunking params match)
* deleted / renamed file    -> its chunks are deleted (a rename = delete + add)
* chunk size/overlap change -> affected files are re-chunked automatically

Chunk IDs keep the original scheme ``<source>:<page>:<index>`` (``page`` is 0-based as returned by
the PDF reader; citations show ``page_label`` = page + 1). ``source`` is the path relative to
the data folder. Every chunk stores ``content_hash`` (SHA-256 of its text) and ``source_hash``
(SHA-256 of the file) in its metadata.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from .embeddings import Embedder
from .store import Chunk, VectorStore, delete_source

SUPPORTED_SUFFIXES = (".pdf", ".txt", ".md")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def chunking_label(chunk_size: int, chunk_overlap: int) -> str:
    return f"recursive-char:{chunk_size}/{chunk_overlap}"


def discover_files(data_path: Path) -> dict[str, Path]:
    """Map ``source`` (POSIX path relative to ``data_path``) -> file, for supported files."""
    data_path = Path(data_path)
    if not data_path.is_dir():
        raise FileNotFoundError(f"Data folder not found: {data_path}")
    files: dict[str, Path] = {}
    for path in sorted(data_path.rglob("*")):
        rel = path.relative_to(data_path)
        if any(part.startswith(".") for part in rel.parts):
            continue  # hidden files / folders
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            files[rel.as_posix()] = path
    return files


def load_pages(path: Path) -> list[tuple[int, str]]:
    """Return ``[(page_index_0_based, text), ...]``. Text files are a single page 0."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    return [(0, path.read_text(encoding="utf-8", errors="replace"))]


def _splitter(chunk_size: int, chunk_overlap: int):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len, is_separator_regex=False
    )


def chunk_id(source: str, page: int, index: int) -> str:
    return f"{source}:{page}:{index}"


def split_file(
    source: str, path: Path, source_hash: str, chunk_size: int = 800, chunk_overlap: int = 80
) -> list[Chunk]:
    """Split one file into chunks. Chunk indices restart on every page (counter per page)."""
    splitter = _splitter(chunk_size, chunk_overlap)
    doc_type = "pdf" if path.suffix.lower() == ".pdf" else "text"
    chunks: list[Chunk] = []
    for page, text in load_pages(path):
        pieces = [p for p in splitter.split_text(text.replace("\x00", "")) if p.strip()]
        for index, piece in enumerate(pieces):
            meta = {
                "source": source,
                "page": page,
                "page_label": page + 1,
                "chunk_index": index,
                "doc_type": doc_type,
                "content_hash": sha256_bytes(piece.encode("utf-8")),
                "source_hash": source_hash,
                "chunking": chunking_label(chunk_size, chunk_overlap),
            }
            chunks.append(Chunk(chunk_id(source, page, index), piece, meta))
    return chunks


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    empty: list[str] = field(default_factory=list)  # no extractable text (e.g. scanned PDF)
    failed: dict[str, str] = field(default_factory=dict)  # source -> error
    chunks_added: int = 0
    chunks_deleted: int = 0

    def summary(self) -> str:
        lines = [
            f"added files: {len(self.added)}, updated: {len(self.updated)}, deleted: {len(self.deleted)}, "
            f"unchanged: {len(self.unchanged)}, failed: {len(self.failed)}",
            f"chunks added: {self.chunks_added}, chunks deleted: {self.chunks_deleted}",
        ]
        for source in self.empty:
            lines.append(f"WARNING: no extractable text in {source} (scanned PDF? OCR is not supported)")
        for source, err in self.failed.items():
            lines.append(f"ERROR: could not read {source}: {err} (its previous chunks, if any, were kept)")
        return "\n".join(lines)


def sync_directory(
    data_path: Path,
    store: VectorStore,
    embedder: Embedder,
    chunk_size: int = 800,
    chunk_overlap: int = 80,
) -> SyncReport:
    """Make ``store`` reflect exactly the supported files currently in ``data_path``."""
    files = discover_files(data_path)
    indexed = store.source_signatures()
    label = chunking_label(chunk_size, chunk_overlap)
    report = SyncReport()

    for source, path in files.items():
        file_hash = sha256_file(path)
        if indexed.get(source) == {f"{file_hash}|{label}"}:
            report.unchanged.append(source)
            continue
        try:
            chunks = split_file(source, path, file_hash, chunk_size, chunk_overlap)
        except Exception as exc:  # a single unreadable file must not abort the whole run
            report.failed[source] = f"{type(exc).__name__}: {exc}"
            continue
        # Embed before deleting, so an embedder outage cannot leave the source half-indexed.
        embeddings = embedder.embed_documents([c.text for c in chunks]) if chunks else []
        report.chunks_deleted += delete_source(store, source)  # stale IDs first (edited/shrunk pages)
        store.add(chunks, embeddings)
        report.chunks_added += len(chunks)
        (report.updated if source in indexed else report.added).append(source)
        if not chunks:
            report.empty.append(source)

    for source in sorted(set(indexed) - set(files)):
        report.chunks_deleted += delete_source(store, source)
        report.deleted.append(source)
    return report
