from test_retrieval import FakeEmbedder

from rag.chat import (
    MAX_UPLOAD_BYTES,
    check_upload,
    display_text,
    escape_markdown,
    is_lock_error,
    list_documents,
    save_and_ingest,
    source_rows,
    timing_line,
)
from rag.citations import NOT_FOUND, check_citations
from rag.config import Settings
from rag.generate import Generation
from rag.ingest import Chunk
from rag.pipeline import Answer
from rag.store import Hit


def test_upload_checks():
    assert "PDF" in check_upload("a.docx", 10, [])
    assert "20 MB" in check_upload("a.pdf", MAX_UPLOAD_BYTES + 1, [])
    assert "already" in check_upload("ADA_lovelace.PDF", 10, ["Ada_Lovelace.pdf"])
    assert check_upload("new.md", 10, ["a.pdf"]) is None
    assert check_upload("../x.md", 10, []) is not None
    assert check_upload("", 10, []) is not None


def test_refusals_show_only_the_refusal_phrase():
    assert display_text("The documents do not state X. Y [1].", "soft_refusal") == NOT_FOUND
    assert display_text("I couldn't find that in your documents.", "not_found") == NOT_FOUND
    assert display_text("A [1].", "ok") == "A [1]."


def _answer(text):
    hits = [
        Hit(Chunk("a.pdf:1:0", "a.pdf", 1, "first   chunk"), 0.9),
        Hit(Chunk("b.md:0:0", "b.md", None, "second\nchunk " + "x" * 300), 0.8),
    ]
    gen = Generation(text, 53.0, 59.0, 100, 10, False)
    return Answer("q", hits, gen, check_citations(text, len(hits)))


def test_source_rows_list_cited_chunks_only():
    rows = source_rows(_answer("A [2]."))
    assert [r.number for r in rows] == [2]
    assert rows[0].label == "b.md"
    assert rows[0].snippet.startswith("second chunk x")
    assert len(rows[0].snippet) <= 200
    assert source_rows(_answer("The documents do not state it [1].")) == []


def test_timing_line():
    assert timing_line(Generation("a", 53.0, 59.0, 1, 1, False)) == (
        "53.0 s to first word · 59.0 s total"
    )
    assert "n/a" in timing_line(Generation("a", None, 59.0, 1, 1, False))


def test_lock_error_detection():
    msg = "Storage folder qdrant_data is already accessed by another instance of Qdrant client."
    assert is_lock_error(RuntimeError(msg))
    assert not is_lock_error(ValueError("x"))


def test_upload_is_stored_and_empty_files_are_removed(tmp_path):
    settings = Settings(qdrant_path=str(tmp_path / "q"))
    emb = FakeEmbedder()
    folder = tmp_path / "uploads"
    assert save_and_ingest("notes.md", b"Penguins eat fish.", settings, emb, folder) is None
    assert list_documents(settings, emb) == ["notes.md"]
    err = save_and_ingest("blank.txt", b"   ", settings, emb, folder)
    assert err is not None
    assert not (folder / "blank.txt").exists()
    assert list_documents(settings, emb) == ["notes.md"]


def test_snippets_are_shown_as_plain_text():
    assert escape_markdown("# Title *x* [1]") == r"\# Title \*x\* \[1\]"
