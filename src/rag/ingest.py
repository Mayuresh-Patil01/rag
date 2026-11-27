"""Load documents and cut them into chunks.

Idea: a model can only read a limited amount of text, so we split every document
into overlapping chunks of roughly `chunk_tokens` tokens. Chunks never cross a
page boundary, so every chunk knows exactly which page it came from.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".pdf", ".md", ".markdown", ".txt", ".rst"}

TokenCounter = Callable[[str], int]


@dataclass(frozen=True)
class Page:
    source: str  # file name, e.g. "report.pdf"
    page: int | None  # 1-based page number for PDFs, None for text files
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "file:page:index", stable across re-ingests
    source: str
    page: int | None
    text: str
    context: str = ""  # optional 1-2 sentences written by the LLM (contextual retrieval)

    @property
    def search_text(self) -> str:
        """What gets embedded and keyword-indexed: context (if any) + the chunk."""
        return f"{self.context}\n\n{self.text}" if self.context else self.text


# ---------- loading ----------


def load_file(path: str | Path) -> list[Page]:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(p))
        return [
            Page(p.name, i, page.extract_text() or "") for i, page in enumerate(reader.pages, 1)
        ]
    if suffix in SUPPORTED:
        return [Page(p.name, None, p.read_text(encoding="utf-8", errors="replace"))]
    raise ValueError(f"Unsupported file type: {p.name}")


def find_files(folder: str | Path) -> list[Path]:
    root = Path(folder)
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED else []
    return sorted(f for f in root.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED)


# ---------- chunking ----------

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # join words hyphenated across lines
    return text


def _units(text: str, count: TokenCounter, max_tokens: int) -> list[str]:
    """Split text into pieces no bigger than max_tokens: paragraphs, then sentences, then words."""
    out: list[str] = []
    for para in re.split(r"\n\s*\n", _clean(text)):
        para = " ".join(para.split())
        if not para:
            continue
        if count(para) <= max_tokens:
            out.append(para)
            continue
        for sent in _SENTENCE_END.split(para):
            if count(sent) <= max_tokens:
                out.append(sent)
                continue
            words, buf = sent.split(), []
            for w in words:
                if buf and count(" ".join([*buf, w])) > max_tokens:
                    out.append(" ".join(buf))
                    buf = []
                buf.append(w)
            if buf:
                out.append(" ".join(buf))
    return out


def chunk_page(
    page: Page, count: TokenCounter, chunk_tokens: int = 500, overlap: int = 60
) -> list[Chunk]:
    if overlap >= chunk_tokens:
        raise ValueError("overlap must be smaller than chunk_tokens")
    units = _units(page.text, count, chunk_tokens)
    chunks: list[str] = []
    current: list[str] = []
    for unit in units:
        if current and count(" ".join([*current, unit])) > chunk_tokens:
            chunks.append(" ".join(current))
            # carry over the last few units (up to `overlap` tokens) for context
            tail: list[str] = []
            for prev in reversed(current):
                if count(" ".join([prev, *tail])) > overlap:
                    break
                tail.insert(0, prev)
            current = tail
            if current and count(" ".join([*current, unit])) > chunk_tokens:
                current = []
        current.append(unit)
    if current:
        chunks.append(" ".join(current))
    page_key = page.page if page.page is not None else 0
    return [
        Chunk(f"{page.source}:{page_key}:{i}", page.source, page.page, text)
        for i, text in enumerate(chunks)
    ]


def chunk_pages(
    pages: Iterable[Page], count: TokenCounter, chunk_tokens: int = 500, overlap: int = 60
) -> list[Chunk]:
    out: list[Chunk] = []
    for page in pages:
        out.extend(chunk_page(page, count, chunk_tokens, overlap))
    return out


def word_count(text: str) -> int:
    """Rough token counter (used in tests and as a fallback)."""
    return len(text.split())
