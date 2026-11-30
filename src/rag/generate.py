"""Ask the local model (via Ollama) to answer from the retrieved chunks, streaming tokens."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from rag.citations import NOT_FOUND, defuse_brackets
from rag.ingest import Chunk

SYSTEM_PROMPT = f"""You answer questions using ONLY the numbered sources provided.
Rules:
- Every sentence of your answer must end with the number of the source it came from, like [1] or [2, 3].
- Use only facts stated in the sources. Do not use outside knowledge.
- If the sources do not contain the answer, reply with exactly: {NOT_FOUND}
- Be concise: a few sentences."""


def source_label(chunk: Chunk) -> str:
    return f"{chunk.source}, page {chunk.page}" if chunk.page is not None else chunk.source


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    blocks = [
        f"[{i}] ({source_label(c)})\n{defuse_brackets(c.text)}" for i, c in enumerate(chunks, 1)
    ]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"


@dataclass
class Generation:
    text: str
    time_to_first_token: float | None  # seconds
    total_time: float  # seconds
    prompt_tokens: int | None
    output_tokens: int | None
    context_overflow: bool  # True if the prompt may have been cut off by num_ctx
    load_time: float | None = None  # seconds Ollama spent loading the model into RAM
    prompt_time: float | None = None  # seconds spent reading the prompt
    answer_time: float | None = None  # seconds spent writing the answer


def generate(
    question: str,
    chunks: list[Chunk],
    *,
    model: str,
    host: str,
    num_ctx: int,
    temperature: float,
    on_token: Callable[[str], None] | None = None,
) -> Generation:
    import ollama

    client = ollama.Client(host=host)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(question, chunks)},
    ]
    start = time.perf_counter()
    first: float | None = None
    parts: list[str] = []
    prompt_tokens = output_tokens = None
    load_s = prompt_s = answer_s = None
    stream = client.chat(
        model=model,
        messages=messages,
        stream=True,
        think=False,  # "thinking" tokens are slow on CPU; we want a direct answer
        options={"num_ctx": num_ctx, "temperature": temperature},
    )
    for part in stream:
        token = part.message.content or ""
        if token:
            if first is None:
                first = time.perf_counter() - start
            parts.append(token)
            if on_token:
                on_token(token)
        if part.done:
            prompt_tokens = part.prompt_eval_count
            output_tokens = part.eval_count

            def _s(ns):
                return ns / 1e9 if ns else None  # Ollama reports nanoseconds

            load_s = _s(part.load_duration)
            prompt_s = _s(part.prompt_eval_duration)
            answer_s = _s(part.eval_duration)
    total = time.perf_counter() - start
    overflow = prompt_tokens is not None and prompt_tokens >= num_ctx
    return Generation(
        "".join(parts).strip(),
        first,
        total,
        prompt_tokens,
        output_tokens,
        overflow,
        load_s,
        prompt_s,
        answer_s,
    )
