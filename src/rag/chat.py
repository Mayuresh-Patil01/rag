"""Small helpers behind the chat page (app/streamlit_app.py), kept here so they can be tested."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from rag.citations import NOT_FOUND
from rag.config import Settings
from rag.embed import Embedder
from rag.generate import Generation, source_label
from rag.ingest import SUPPORTED
from rag.pipeline import Answer, ingest
from rag.store import VectorStore

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
SNIPPET_CHARS = 200
REFUSALS = {"not_found", "soft_refusal"}


def check_upload(name: str, size: int, existing: Iterable[str]) -> str | None:
    """Why this upload can't be added, or None if it's fine."""
    if not name or Path(name).name != name or name in {".", ".."}:
        return f"'{name}' is not a plain file name."
    if Path(name).suffix.lower() not in SUPPORTED:
        return f"{name}: only PDF, Markdown and text files are supported."
    if size > MAX_UPLOAD_BYTES:
        return f"{name} is larger than 20 MB."
    if name.casefold() in {e.casefold() for e in existing}:
        # same name would replace that document's chunks (and Windows names ignore case)
        return f"A document called {name} is already added. Rename the file to add it."
    return None


def save_and_ingest(
    name: str, data: bytes, settings: Settings, embedder: Embedder, folder: Path
) -> str | None:
    """Save the upload and add it to the index. Returns an error message, or None."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(data)
    report = ingest(path, settings, embedder)
    if report.chunks == 0:
        path.unlink(missing_ok=True)
        return f"No text found in {name} (a scanned PDF?), so it was not added."
    return None


def list_documents(settings: Settings, embedder: Embedder) -> list[str]:
    store = VectorStore(settings.qdrant_path, settings.active_collection, embedder.dim)
    try:
        return sorted({c.source for c in store.all_chunks()})
    finally:
        store.close()


def display_text(answer: str, status: str) -> str:
    """A refusal (even one in the model's own words) shows only the refusal phrase."""
    return NOT_FOUND if status in REFUSALS else answer


@dataclass(frozen=True)
class SourceRow:
    number: int
    label: str
    snippet: str


def source_rows(answer: Answer) -> list[SourceRow]:
    if answer.check.status in REFUSALS:
        return []
    rows = []
    for n in answer.check.valid:
        chunk = answer.hits[n - 1].chunk
        rows.append(SourceRow(n, source_label(chunk), " ".join(chunk.text.split())[:SNIPPET_CHARS]))
    return rows


def timing_line(gen: Generation) -> str:
    first = f"{gen.time_to_first_token:.1f} s" if gen.time_to_first_token is not None else "n/a"
    return f"{first} to first word · {gen.total_time:.1f} s total"


def is_lock_error(exc: Exception) -> bool:
    """Qdrant local mode lets only one program open the folder at a time."""
    return "already accessed by another instance" in str(exc)


_MARKDOWN = set(r"\`*_{}[]()#+-.!|>~<$")


def escape_markdown(text: str) -> str:
    """Show document text literally on the page (a '# heading' line must not become a heading)."""
    return "".join("\\" + ch if ch in _MARKDOWN else ch for ch in text)
