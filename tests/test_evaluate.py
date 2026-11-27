from pathlib import Path

from rag.evaluate import (
    GoldenItem,
    first_relevant_rank,
    is_relevant,
    load_golden,
    mrr,
    normalize,
    parse_verdict,
    recall_at_k,
)
from rag.ingest import Chunk

GOLDEN = Path(__file__).parent.parent / "eval" / "golden.jsonl"

ITEM = GoldenItem("x", "When?", "In 1981.", "a.md", None, ["World Heritage Site in 1981"])


def test_relevant_needs_source_and_evidence():
    assert is_relevant(Chunk("a.md:0:0", "a.md", None, "a World  Heritage\nsite in 1981."), ITEM)
    assert not is_relevant(Chunk("b.md:0:0", "b.md", None, "World Heritage Site in 1981"), ITEM)
    assert not is_relevant(Chunk("a.md:0:1", "a.md", None, "Something else"), ITEM)


def test_unanswerable_item_has_no_relevant_chunk():
    item = GoldenItem("n", "Q?", None, None, None, [])
    assert not is_relevant(Chunk("a.md:0:0", "a.md", None, "anything"), item)


def test_rank_and_metrics():
    other = Chunk("a.md:0:1", "a.md", None, "nope")
    hit = Chunk("a.md:0:2", "a.md", None, "World Heritage Site in 1981")
    assert first_relevant_rank([other, hit], ITEM) == 2
    assert first_relevant_rank([other], ITEM) is None
    ranks = [1, 2, None, 6]
    assert recall_at_k(ranks, 5) == 0.5
    assert mrr(ranks) == (1 + 0.5 + 1 / 6) / 4


def test_normalize_handles_curly_quotes_and_bom():
    assert normalize("﻿Taylor’s  Memoirs") == "taylor's memoirs"


def test_parse_verdict():
    assert parse_verdict("CORRECT") is True
    assert parse_verdict("Incorrect.") is False
    assert parse_verdict("maybe") is None


def test_golden_set_is_well_formed():
    items = load_golden(GOLDEN)
    assert 25 <= len(items) <= 40
    assert len({i.id for i in items}) == len(items)
    unanswerable = [i for i in items if not i.answerable]
    assert len(unanswerable) >= 3
    for i in items:
        if i.answerable:
            assert i.source and i.evidence, i.id
