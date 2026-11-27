from pathlib import Path

import pytest

from rag.ingest import Page, chunk_page, chunk_pages, find_files, load_file, word_count


def _page(text, page=3):
    return Page("doc.pdf", page, text)


def test_short_page_is_one_chunk():
    chunks = chunk_page(_page("Hello world. This is short."), word_count, 50, 5)
    assert len(chunks) == 1
    assert chunks[0].text == "Hello world. This is short."
    assert chunks[0].page == 3
    assert chunks[0].chunk_id == "doc.pdf:3:0"


def test_chunks_respect_size_limit():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_page(_page(text), word_count, 40, 8)
    assert len(chunks) > 5
    assert all(word_count(c.text) <= 40 for c in chunks)


def test_chunks_overlap():
    text = " ".join(f"Fact {i} matters." for i in range(60))
    chunks = chunk_page(_page(text), word_count, 30, 6)
    for a, b in zip(chunks, chunks[1:], strict=False):
        last_sentence = a.text.split(". ")[-1]
        assert last_sentence.rstrip(".") in b.text


def test_no_text_is_lost():
    text = " ".join(f"Item{i}." for i in range(300))
    chunks = chunk_page(_page(text), word_count, 25, 5)
    joined = " ".join(c.text for c in chunks)
    for i in range(300):
        assert f"Item{i}." in joined


def test_long_sentence_is_split_by_words():
    text = " ".join(["word"] * 120)
    chunks = chunk_page(_page(text), word_count, 50, 0)
    assert [word_count(c.text) for c in chunks] == [50, 50, 20]


def test_empty_page_gives_no_chunks():
    assert chunk_page(_page("   \n\n "), word_count, 50, 5) == []


def test_overlap_must_be_smaller():
    with pytest.raises(ValueError):
        chunk_page(_page("x"), word_count, 10, 10)


def test_chunks_never_cross_pages():
    pages = [Page("a.pdf", 1, "Alpha text."), Page("a.pdf", 2, "Beta text.")]
    chunks = chunk_pages(pages, word_count, 100, 10)
    assert [(c.page, c.text) for c in chunks] == [(1, "Alpha text."), (2, "Beta text.")]


def test_text_file_has_no_page(tmp_path: Path):
    f = tmp_path / "notes.md"
    f.write_text("# Title\n\nSome notes.", encoding="utf-8")
    pages = load_file(f)
    assert pages == [Page("notes.md", None, "# Title\n\nSome notes.")]
    assert chunk_pages(pages, word_count)[0].chunk_id == "notes.md:0:0"


def test_find_files_skips_unsupported(tmp_path: Path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "b.png").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.md").write_text("y")
    assert [p.name for p in find_files(tmp_path)] == ["a.txt", "c.md"]
