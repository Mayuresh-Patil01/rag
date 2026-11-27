"""Find the chunks most relevant to a question (top-k vector search)."""

from __future__ import annotations

from rag.embed import Embedder
from rag.store import Hit, VectorStore


def retrieve(question: str, embedder: Embedder, store: VectorStore, k: int) -> list[Hit]:
    return store.search(embedder.embed_query(question), k)
