"""Retrieval tests against a real local Qdrant, with a tiny fake embedder (no model download)."""

import hashlib
import math

from rag.ingest import Chunk
from rag.retrieve import retrieve
from rag.store import VectorStore


class FakeEmbedder:
    """Bag-of-words hashed into 64 dims: texts sharing words get similar vectors."""

    dim = 64

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in text.lower().replace(".", " ").replace("?", " ").split():
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)

    def count_tokens(self, text):
        return len(text.split())


CHUNKS = [
    Chunk("zoo.pdf:1:0", "zoo.pdf", 1, "Elephants eat grass and drink water at the river."),
    Chunk("zoo.pdf:2:0", "zoo.pdf", 2, "Penguins swim in cold water and eat fish."),
    Chunk("code.md:0:0", "code.md", None, "Python functions should have docstrings."),
]


def _store(tmp_path, emb):
    store = VectorStore(str(tmp_path / "q"), "test", emb.dim)
    store.add(CHUNKS, emb.embed_documents([c.text for c in CHUNKS]))
    return store


def test_finds_the_relevant_chunk_with_metadata(tmp_path):
    emb = FakeEmbedder()
    store = _store(tmp_path, emb)
    hits = retrieve("What do penguins eat?", emb, store, k=2)
    store.close()
    assert hits[0].chunk == CHUNKS[1]
    assert hits[0].chunk.page == 2
    assert hits[0].score >= hits[1].score


def test_top_k_limits_results(tmp_path):
    emb = FakeEmbedder()
    store = _store(tmp_path, emb)
    assert len(retrieve("water", emb, store, k=1)) == 1
    store.close()


def test_reingest_replaces_old_chunks(tmp_path):
    emb = FakeEmbedder()
    store = _store(tmp_path, emb)
    assert store.count() == 3
    store.delete_source("zoo.pdf")
    assert store.count() == 1
    store.add(CHUNKS[:1], emb.embed_documents([CHUNKS[0].text]))
    store.add(CHUNKS[:1], emb.embed_documents([CHUNKS[0].text]))  # same id twice -> no duplicate
    assert store.count() == 2
    store.close()


def test_text_file_page_is_none_after_roundtrip(tmp_path):
    emb = FakeEmbedder()
    store = _store(tmp_path, emb)
    hits = retrieve("python docstrings", emb, store, k=1)
    store.close()
    assert hits[0].chunk.source == "code.md"
    assert hits[0].chunk.page is None
