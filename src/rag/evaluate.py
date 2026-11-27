"""Measurement helpers for the eval (see eval/run_eval.py).

Retrieval metrics need no LLM, so they are the most trustworthy numbers:
- recall@k: share of questions whose answer passage is in the top k results.
- MRR (mean reciprocal rank): 1/rank of the first right passage, averaged.
  1.0 = always first, 0.5 = usually second, 0 = never found.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from rag.ingest import Chunk


@dataclass(frozen=True)
class GoldenItem:
    id: str
    question: str
    answer: str | None  # None = the documents can't answer this
    source: str | None
    page: int | None
    evidence: list[str] = field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return self.answer is not None


def load_golden(path: str | Path) -> list[GoldenItem]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            items.append(
                GoldenItem(
                    d["id"], d["question"], d["answer"], d["source"], d["page"], d["evidence"]
                )
            )
    return items


def normalize(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"')
    text = text.replace("”", '"').replace("﻿", "")
    return " ".join(text.lower().split())


def is_relevant(chunk: Chunk, item: GoldenItem) -> bool:
    """A chunk is 'right' if it comes from the expected file and contains an evidence quote."""
    if not item.answerable or chunk.source != item.source:
        return False
    text = normalize(chunk.text)
    return any(normalize(e) in text for e in item.evidence)


def first_relevant_rank(chunks: list[Chunk], item: GoldenItem) -> int | None:
    for rank, chunk in enumerate(chunks, 1):
        if is_relevant(chunk, item):
            return rank
    return None


def recall_at_k(ranks: list[int | None], k: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def mrr(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r is not None) / len(ranks) if ranks else 0.0


def share(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


# ---------- LLM judge ----------

JUDGE_PROMPT = """You are grading an answer to a question. Compare it with the reference answer.
Say CORRECT if the answer contains the key facts of the reference answer and does not contradict it.
Extra correct detail is fine. Say INCORRECT if key facts are missing or wrong.

Question: {question}
Reference answer: {reference}
Answer to grade: {answer}

Reply with one word: CORRECT or INCORRECT."""

_CITE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")


def parse_verdict(text: str) -> bool | None:
    t = text.upper()
    if "INCORRECT" in t:
        return False
    if "CORRECT" in t:
        return True
    return None


def judge(
    question: str, reference: str, answer: str, *, model: str, host: str, num_ctx: int
) -> bool | None:
    """Ask the local model whether `answer` matches `reference`. None = unclear verdict."""
    import ollama

    prompt = JUDGE_PROMPT.format(
        question=question, reference=reference, answer=_CITE.sub("", answer).strip()
    )
    res = ollama.Client(host=host).chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        think=False,
        options={"num_ctx": num_ctx, "temperature": 0, "num_predict": 8},
    )
    return parse_verdict(res.message.content or "")
