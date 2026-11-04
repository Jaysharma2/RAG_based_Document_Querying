from pathlib import Path

import pytest
from conftest import EXAMPLE_CORPUS
from pdf_helpers import BEACON_MANUAL_PAGES, build_pdf, write_pdf

from rag.ingest import chunk_id, discover_files, sha256_bytes, sha256_file, split_file, sync_directory
from rag.store import InMemoryVectorStore


def _texts(store: InMemoryVectorStore, source: str) -> list[str]:
    return [c.text for c in store.all_chunks() if c.metadata["source"] == source]


def test_example_pdf_is_reproducible_from_helper():
    # Provenance of the committed synthetic PDF: it is exactly what tests/pdf_helpers.py generates.
    assert (EXAMPLE_CORPUS / "beacon_tower_manual.pdf").read_bytes() == build_pdf(BEACON_MANUAL_PAGES)


def test_discover_files_relative_sources_and_filters(tmp_path: Path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.md").write_text("alpha")
    (tmp_path / "sub" / "b.txt").write_text("beta")
    (tmp_path / "c.docx").write_text("unsupported")
    (tmp_path / ".hidden.md").write_text("hidden")
    write_pdf(tmp_path / "d.PDF", [["delta"]])
    assert list(discover_files(tmp_path)) == ["a.md", "d.PDF", "sub/b.txt"]


def test_discover_files_missing_folder(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        discover_files(tmp_path / "nope")


def test_pdf_pages_ids_and_1_based_labels(tmp_path: Path):
    pdf = write_pdf(tmp_path / "m.pdf", [["first page text"], ["second page text"]])
    chunks = split_file("m.pdf", pdf, sha256_file(pdf))
    assert [c.id for c in chunks] == ["m.pdf:0:0", "m.pdf:1:0"]  # original ID scheme, 0-based page
    assert [c.metadata["page"] for c in chunks] == [0, 1]
    assert [c.metadata["page_label"] for c in chunks] == [1, 2]  # what citations show
    assert "second page text" in chunks[1].text
    for c in chunks:
        assert c.metadata["content_hash"] == sha256_bytes(c.text.encode())
        assert c.metadata["source_hash"] == sha256_file(pdf)
        assert c.metadata["doc_type"] == "pdf"


def test_chunk_index_restarts_per_page_and_respects_size(tmp_path: Path):
    long_line = " ".join(f"word{i}" for i in range(60))  # ~ 470 chars
    pdf = write_pdf(tmp_path / "m.pdf", [[long_line, long_line], [long_line, long_line]])
    chunks = split_file("m.pdf", pdf, "h", chunk_size=300, chunk_overlap=30)
    assert all(len(c.text) <= 300 for c in chunks)
    by_page: dict[int, list[int]] = {}
    for c in chunks:
        by_page.setdefault(c.metadata["page"], []).append(c.metadata["chunk_index"])
        assert c.id == chunk_id("m.pdf", c.metadata["page"], c.metadata["chunk_index"])
    assert set(by_page) == {0, 1}
    for indices in by_page.values():
        assert indices == list(range(len(indices))) and len(indices) > 1


def test_text_files_are_single_page(tmp_path: Path):
    f = tmp_path / "n.md"
    f.write_text("# Title\n\nSome notes.")
    (chunk,) = split_file("n.md", f, sha256_file(f))
    assert chunk.id == "n.md:0:0" and chunk.metadata["doc_type"] == "text"


def test_first_sync_adds_everything_second_run_is_noop(corpus_dir, memory_store, embedder):
    report = sync_directory(corpus_dir, memory_store, embedder)
    assert sorted(report.added) == sorted(discover_files(corpus_dir))
    assert report.chunks_added == memory_store.count() > 0
    embedded_before = len(embedder.embedded)

    report2 = sync_directory(corpus_dir, memory_store, embedder)
    assert report2.added == report2.updated == report2.deleted == []
    assert len(report2.unchanged) == len(report.added)
    assert len(embedder.embedded) == embedded_before  # unchanged files are not re-embedded


def test_edited_file_replaces_stale_chunks(tmp_path: Path, memory_store, embedder):
    # Regression: the original add-only ingestion kept the old text when a page was edited.
    f = tmp_path / "rules.md"
    f.write_text("Players start with 1500 coins.\n\nThe bank holds the rest.")
    sync_directory(tmp_path, memory_store, embedder, chunk_size=40, chunk_overlap=0)
    f.write_text("Players start with 2000 coins.\n\nThe bank holds the rest.")
    report = sync_directory(tmp_path, memory_store, embedder, chunk_size=40, chunk_overlap=0)
    texts = _texts(memory_store, "rules.md")
    assert report.updated == ["rules.md"]
    assert any("2000" in t for t in texts)
    assert not any("1500" in t for t in texts)


def test_shrunk_file_leaves_no_orphan_chunks(tmp_path: Path, memory_store, embedder):
    f = tmp_path / "notes.txt"
    f.write_text("\n\n".join(f"Paragraph number {i} with some text." for i in range(6)))
    sync_directory(tmp_path, memory_store, embedder, chunk_size=40, chunk_overlap=0)
    assert memory_store.count() == 6
    f.write_text("Paragraph number 0 with some text.")
    report = sync_directory(tmp_path, memory_store, embedder, chunk_size=40, chunk_overlap=0)
    assert memory_store.count() == 1 and report.chunks_deleted == 6 and report.chunks_added == 1


def test_deleted_and_renamed_files_are_removed(corpus_dir, memory_store, embedder):
    # Regression: the original never removed chunks of deleted files (ghost content).
    sync_directory(corpus_dir, memory_store, embedder)
    (corpus_dir / "glassworks_safety.txt").unlink()
    (corpus_dir / "moss_library_policy.md").rename(corpus_dir / "library.md")
    report = sync_directory(corpus_dir, memory_store, embedder)
    sources = {c.metadata["source"] for c in memory_store.all_chunks()}
    assert report.deleted == ["glassworks_safety.txt", "moss_library_policy.md"]
    assert report.added == ["library.md"]
    assert "glassworks_safety.txt" not in sources and "moss_library_policy.md" not in sources
    assert "library.md" in sources


def test_chunking_change_triggers_rechunk(corpus_dir, memory_store, embedder):
    sync_directory(corpus_dir, memory_store, embedder, chunk_size=800, chunk_overlap=80)
    n_before = memory_store.count()
    report = sync_directory(corpus_dir, memory_store, embedder, chunk_size=200, chunk_overlap=20)
    assert len(report.updated) == len(discover_files(corpus_dir))
    assert memory_store.count() > n_before
    assert {c.metadata["chunking"] for c in memory_store.all_chunks()} == {"recursive-char:200/20"}


def test_unreadable_file_is_reported_and_keeps_previous_chunks(tmp_path: Path, memory_store, embedder):
    pdf = write_pdf(tmp_path / "m.pdf", [["valid content"]])
    (tmp_path / "ok.md").write_text("fine")
    sync_directory(tmp_path, memory_store, embedder)
    pdf.write_bytes(b"%PDF-1.4 this is not a valid pdf")
    report = sync_directory(tmp_path, memory_store, embedder)
    assert list(report.failed) == ["m.pdf"]
    assert "ERROR: could not read m.pdf" in report.summary()
    assert _texts(memory_store, "m.pdf") == ["valid content"]  # previous version kept, not half-deleted


def test_pdf_without_text_is_reported_empty(tmp_path: Path, memory_store, embedder):
    write_pdf(tmp_path / "scan.pdf", [[]])
    report = sync_directory(tmp_path, memory_store, embedder)
    assert report.empty == ["scan.pdf"] and memory_store.count() == 0
    assert "OCR" in report.summary()


def test_embedder_failure_does_not_delete_existing_chunks(tmp_path: Path, memory_store, embedder):
    f = tmp_path / "a.md"
    f.write_text("version one")
    sync_directory(tmp_path, memory_store, embedder)
    f.write_text("version two")

    class Down:
        name = embedder.name

        def embed_documents(self, texts):
            raise ConnectionError("ollama down")

    with pytest.raises(ConnectionError):
        sync_directory(tmp_path, memory_store, Down())
    assert _texts(memory_store, "a.md") == ["version one"]
