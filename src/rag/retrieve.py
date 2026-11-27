"""Find the chunks most relevant to a question.

Three steps, each behind a switch in .env:
1. vector search: chunks whose *meaning* is close to the question (always on)
2. hybrid (RAG_RETRIEVAL=hybrid): also BM25 keyword search, which is good at exact
   names, numbers and rare words; the two ranked lists are merged with reciprocal
   rank fusion (RRF): score = sum of 1 / (60 + rank) over the lists a chunk appears in
3. rerank (RAG_RERANK=true): a cross-encoder reads the question and each candidate
   together and re-scores them; slower than vectors but more accurate
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from rag.embed import Embedder
from rag.ingest import Chunk
from rag.store import Hit, VectorStore

RRF_K = 60  # standard constant from the RRF paper; dampens the effect of top ranks

_STOPWORDS = set(
    "a an and are as at be by did do does for from has have how in is it its of on or "
    "that the their this to was were what when where which who whom why with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


def rrf_merge(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Merge ranked lists of ids into one list of (id, score), best first."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class BM25Index:
    """Keyword index over every chunk in the store (built once per Retriever)."""

    def __init__(self, chunks: list[Chunk]):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.bm25 = (
            BM25Okapi([tokenize(c.search_text) or ["_"] for c in chunks]) if chunks else None
        )

    def search(self, question: str, k: int) -> list[Hit]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(question))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]


# (question, [chunk texts]) -> one relevance score per text
RerankFn = Callable[[str, list[str]], list[float]]


def cross_encoder_reranker(model_name: str) -> RerankFn:
    from sentence_transformers import CrossEncoder

    try:
        model = CrossEncoder(model_name, device="cpu", local_files_only=True)
    except Exception:  # first run: download once
        model = CrossEncoder(model_name, device="cpu")

    def rerank(question: str, texts: list[str]) -> list[float]:
        return [float(s) for s in model.predict([(question, t) for t in texts], batch_size=16)]

    return rerank


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        *,
        mode: str = "vector",
        candidates: int = 40,
        reranker: RerankFn | None = None,
    ):
        if mode not in {"vector", "hybrid"}:
            raise ValueError(f"RAG_RETRIEVAL must be 'vector' or 'hybrid', not {mode!r}")
        self.embedder, self.store, self.mode = embedder, store, mode
        self.candidates, self.reranker = candidates, reranker
        self.bm25 = BM25Index(store.all_chunks()) if mode == "hybrid" else None

    def search(self, question: str, k: int) -> list[Hit]:
        depth = max(k, self.candidates) if (self.bm25 or self.reranker) else k
        hits = self.store.search(self.embedder.embed_query(question), depth)
        if self.bm25 is not None:
            keyword_hits = self.bm25.search(question, depth)
            by_id = {h.chunk.chunk_id: h.chunk for h in hits + keyword_hits}
            merged = rrf_merge(
                [[h.chunk.chunk_id for h in hits], [h.chunk.chunk_id for h in keyword_hits]]
            )
            hits = [Hit(by_id[cid], score) for cid, score in merged]
        if self.reranker is not None and hits:
            scores = self.reranker(question, [h.chunk.search_text for h in hits])
            hits = [
                Hit(h.chunk, s)
                for h, s in sorted(zip(hits, scores, strict=True), key=lambda p: p[1], reverse=True)
            ]
        return hits[:k]


def build_retriever(embedder: Embedder, store: VectorStore, settings) -> Retriever:
    reranker = cross_encoder_reranker(settings.rerank_model) if settings.rerank else None
    return Retriever(
        embedder,
        store,
        mode=settings.retrieval,
        candidates=settings.candidates,
        reranker=reranker,
    )


def retrieve(question: str, embedder: Embedder, store: VectorStore, k: int) -> list[Hit]:
    """Plain vector search (kept for simple use and tests)."""
    return store.search(embedder.embed_query(question), k)
