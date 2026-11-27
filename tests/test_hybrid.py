import pytest
from test_retrieval import CHUNKS, FakeEmbedder

from rag.ingest import Chunk
from rag.retrieve import BM25Index, Retriever, rrf_merge, tokenize
from rag.store import VectorStore


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("What is the MIL-STD-1815 standard?") == ["mil", "std", "1815", "standard"]


def test_rrf_rewards_items_high_in_both_lists():
    merged = rrf_merge([["a", "b", "c"], ["b", "c", "d"]])
    ids = [i for i, _ in merged]
    assert ids[0] == "b"  # 2nd + 1st beats 1st + absent
    assert set(ids) == {"a", "b", "c", "d"}
    assert merged[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_bm25_finds_exact_rare_word():
    # (BM25 gives zero weight to words in half the documents, so use more than two)
    chunks = [Chunk(f"n:0:{i}", "n", None, f"General note number {i}.") for i in range(4)]
    chunks.append(Chunk("b:0:0", "b", None, "The standard is MIL-STD-1815."))
    hits = BM25Index(chunks).search("MIL-STD-1815", 5)
    assert hits[0].chunk.chunk_id == "b:0:0"


def test_bm25_empty_index():
    assert BM25Index([]).search("anything", 3) == []


def _store(tmp_path):
    emb = FakeEmbedder()
    store = VectorStore(str(tmp_path / "q"), "test", emb.dim)
    store.add(CHUNKS, emb.embed_documents([c.text for c in CHUNKS]))
    return emb, store


def test_hybrid_returns_k_unique_chunks(tmp_path):
    emb, store = _store(tmp_path)
    hits = Retriever(emb, store, mode="hybrid", candidates=10).search("penguins fish", 2)
    store.close()
    assert len(hits) == 2
    assert len({h.chunk.chunk_id for h in hits}) == 2
    assert hits[0].chunk == CHUNKS[1]


def test_reranker_decides_final_order(tmp_path):
    emb, store = _store(tmp_path)

    def prefer_docstrings(question, texts):
        return [1.0 if "docstrings" in t else 0.0 for t in texts]

    r = Retriever(emb, store, mode="vector", candidates=10, reranker=prefer_docstrings)
    hits = r.search("penguins", 1)
    store.close()
    assert hits[0].chunk.source == "code.md"


def test_bad_mode_is_rejected(tmp_path):
    emb, store = _store(tmp_path)
    with pytest.raises(ValueError):
        Retriever(emb, store, mode="magic")
    store.close()


def test_all_chunks_returns_everything(tmp_path):
    _, store = _store(tmp_path)
    assert {c.chunk_id for c in store.all_chunks()} == {c.chunk_id for c in CHUNKS}
    store.close()
