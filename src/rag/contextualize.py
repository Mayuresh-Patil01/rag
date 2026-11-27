"""Contextual retrieval: the local model writes 1-2 sentences of context for each chunk.

Why: a chunk like "He died in April 1824 when she was eight" doesn't say who "he"
and "she" are. Prepending "From Ada Lovelace's biography, about her father Lord
Byron's death" makes it findable by both vector and keyword search.

CPU adaptation: the original method shows the model the *whole* document for every
chunk, which is far too slow without a GPU. We show the opening of the document
(the same text for every chunk of that file, so Ollama can reuse it from its
prompt cache) plus the chunk itself. Results are cached on disk by chunk text, so
re-ingesting never redoes the slow work.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

from rag.ingest import Chunk

HEAD_TOKENS = 600  # how much of the document opening the model sees

CONTEXT_PROMPT = """<document_start>
{head}
</document_start>

Here is a chunk from the document "{source}"{page}:
<chunk>
{chunk}
</chunk>

Write 1-2 short sentences that situate this chunk within the overall document, to improve
search retrieval of the chunk. Name the main people, places or topics it is about. Answer
with only the sentences."""


def doc_head(
    chunks: list[Chunk], count: Callable[[str], int], max_tokens: int = HEAD_TOKENS
) -> str:
    """The opening of a document: its first chunks, cut to about max_tokens."""
    words: list[str] = []
    for c in chunks:
        for w in c.text.split():
            words.append(w)
            if len(words) % 50 == 0 and count(" ".join(words)) >= max_tokens:
                return " ".join(words)
    return " ".join(words)


def build_prompt(head: str, chunk: Chunk) -> str:
    page = f", page {chunk.page}" if chunk.page is not None else ""
    return CONTEXT_PROMPT.format(head=head, source=chunk.source, page=page, chunk=chunk.text)


def cache_key(model: str, chunk: Chunk) -> str:
    return hashlib.sha256(f"{model}\n{chunk.source}\n{chunk.text}".encode()).hexdigest()


class ContextCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.data: dict[str, str] = (
            json.loads(self.path.read_text(encoding="utf-8")) if self.path.is_file() else {}
        )

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def put(self, key: str, value: str) -> None:
        self.data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=0), encoding="utf-8")
        tmp.replace(self.path)  # save after every chunk: safe to stop and resume


def ollama_writer(model: str, host: str, num_ctx: int) -> Callable[[str], str]:
    import ollama

    client = ollama.Client(host=host)

    def write(prompt: str) -> str:
        res = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            think=False,
            options={"num_ctx": num_ctx, "temperature": 0, "num_predict": 80},
        )
        return " ".join((res.message.content or "").split())

    return write


def add_context(
    chunks: list[Chunk],
    write: Callable[[str], str],
    count: Callable[[str], int],
    cache: ContextCache,
    model: str,
    progress: Callable[[int, int, float], None] | None = None,
) -> list[Chunk]:
    """Return copies of `chunks` with .context filled in (from cache when possible)."""
    by_source: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_source.setdefault(c.source, []).append(c)
    heads = {src: doc_head(cs, count) for src, cs in by_source.items()}

    out: list[Chunk] = []
    started = time.perf_counter()
    for n, c in enumerate(chunks, 1):
        key = cache_key(model, c)
        ctx = cache.get(key)
        if ctx is None:
            ctx = write(build_prompt(heads[c.source], c))
            cache.put(key, ctx)
        out.append(Chunk(c.chunk_id, c.source, c.page, c.text, ctx))
        if progress:
            progress(n, len(chunks), time.perf_counter() - started)
    return out
