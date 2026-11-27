from test_retrieval import FakeEmbedder

from rag.config import Settings
from rag.contextualize import ContextCache, add_context, build_prompt, doc_head
from rag.ingest import Chunk, word_count
from rag.store import VectorStore

CHUNKS = [
    Chunk("a.pdf:1:0", "a.pdf", 1, "Ada Lovelace was a mathematician. " * 10),
    Chunk("a.pdf:2:0", "a.pdf", 2, "He died in April 1824 when she was eight."),
    Chunk("b.md:0:0", "b.md", None, "The reef is large."),
]


def test_search_text_prepends_context():
    assert CHUNKS[1].search_text == CHUNKS[1].text
    c = Chunk("x", "x", None, "body", "context line")
    assert c.search_text == "context line\n\nbody"


def test_doc_head_is_cut_to_size():
    head = doc_head(CHUNKS[:2], word_count, max_tokens=20)
    assert 20 <= word_count(head) <= 70  # checked every 50 words


def test_prompt_mentions_source_and_page():
    p = build_prompt("HEAD", CHUNKS[1])
    assert 'document "a.pdf", page 2' in p
    assert "HEAD" in p and CHUNKS[1].text in p


def test_add_context_uses_cache(tmp_path):
    calls = []

    def fake_write(prompt):
        calls.append(prompt)
        return "About Ada."

    cache = ContextCache(tmp_path / "ctx.json")
    out = add_context(CHUNKS, fake_write, word_count, cache, "m")
    assert [c.context for c in out] == ["About Ada."] * 3
    assert len(calls) == 3
    # second run: everything comes from the on-disk cache
    again = add_context(CHUNKS, fake_write, word_count, ContextCache(tmp_path / "ctx.json"), "m")
    assert len(calls) == 3
    assert again == out


def test_context_survives_store_roundtrip(tmp_path):
    emb = FakeEmbedder()
    store = VectorStore(str(tmp_path / "q"), "c", emb.dim)
    c = Chunk("a:0:0", "a", None, "body text", "ctx")
    store.add([c], emb.embed_documents([c.search_text]))
    assert store.all_chunks() == [c]
    store.close()


def test_contextual_uses_its_own_collection():
    assert Settings().active_collection == "docs"
    assert Settings(contextual=True).active_collection == "docs_ctx"
