"""Glue the steps together: ingest a folder, or answer a question."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rag.citations import CitationCheck, check_citations
from rag.config import Settings
from rag.embed import Embedder, SentenceTransformerEmbedder
from rag.generate import Generation, generate
from rag.ingest import chunk_pages, find_files, load_file
from rag.retrieve import retrieve
from rag.store import Hit, VectorStore


@dataclass
class IngestReport:
    files: int
    chunks: int
    skipped: list[str]


@dataclass
class Answer:
    question: str
    hits: list[Hit]
    generation: Generation
    check: CitationCheck

    @property
    def text(self) -> str:
        return self.generation.text


def ingest(
    folder: str | Path, settings: Settings, embedder: Embedder | None = None
) -> IngestReport:
    embedder = embedder or SentenceTransformerEmbedder(settings.embed_model)
    store = VectorStore(settings.qdrant_path, settings.collection, embedder.dim)
    files, total, skipped = 0, 0, []
    try:
        for path in find_files(folder):
            pages = load_file(path)
            chunks = chunk_pages(
                pages, embedder.count_tokens, settings.chunk_tokens, settings.chunk_overlap
            )
            if not chunks:
                skipped.append(path.name)  # e.g. a scanned PDF with no text layer
                continue
            vectors = embedder.embed_documents([c.text for c in chunks])
            store.delete_source(path.name)
            store.add(chunks, vectors)
            files += 1
            total += len(chunks)
    finally:
        store.close()
    return IngestReport(files, total, skipped)


def ask(
    question: str,
    settings: Settings,
    embedder: Embedder | None = None,
    on_token: Callable[[str], None] | None = None,
) -> Answer:
    embedder = embedder or SentenceTransformerEmbedder(settings.embed_model)
    store = VectorStore(settings.qdrant_path, settings.collection, embedder.dim)
    try:
        hits = retrieve(question, embedder, store, settings.top_k)
    finally:
        store.close()
    gen = generate(
        question,
        [h.chunk for h in hits],
        model=settings.llm_model,
        host=settings.ollama_host,
        num_ctx=settings.num_ctx,
        temperature=settings.temperature,
        on_token=on_token,
    )
    return Answer(question, hits, gen, check_citations(gen.text, len(hits)))
