from rag.citations import (
    NOT_FOUND,
    check_citations,
    cited_numbers,
    defuse_brackets,
    is_not_found,
    is_refusal,
)
from rag.generate import build_prompt
from rag.ingest import Chunk


def test_parses_single_and_grouped_citations():
    assert cited_numbers("A [1]. B [2, 3]. C [3][1].") == [1, 2, 3]


def test_ignores_non_numeric_brackets():
    assert cited_numbers("See [note] and [a, b].") == []


def test_ok_when_all_citations_were_retrieved():
    c = check_citations("Paris is the capital [1]. It is big [2].", num_sources=5)
    assert c.status == "ok"
    assert c.valid == [1, 2]


def test_invalid_when_citing_a_missing_source():
    c = check_citations("Claim [1]. Other claim [7].", num_sources=5)
    assert c.status == "invalid"
    assert c.invalid == [7]
    assert c.valid == [1]


def test_zero_is_invalid():
    assert check_citations("Claim [0].", num_sources=3).invalid == [0]


def test_uncited_answer_is_flagged():
    assert check_citations("Paris is the capital of France.", num_sources=5).status == "uncited"


def test_not_found_needs_no_citation():
    assert check_citations(NOT_FOUND, num_sources=5).status == "not_found"


def test_not_found_with_curly_apostrophe():
    assert is_not_found("I couldn’t find that in your documents.")


def test_prompt_numbers_chunks_and_shows_pages():
    chunks = [Chunk("a.pdf:2:0", "a.pdf", 2, "Alpha."), Chunk("b.md:0:0", "b.md", None, "Beta.")]
    prompt = build_prompt("What?", chunks)
    assert "[1] (a.pdf, page 2)\nAlpha." in prompt
    assert "[2] (b.md)\nBeta." in prompt
    assert prompt.endswith("Question: What?\nAnswer:")


def test_reworded_refusal_is_not_a_valid_answer():
    a = "The provided documents do not state whom Ada married. Her father was X [5]."
    assert is_refusal(a)
    assert check_citations(a, 5).status == "soft_refusal"
    assert is_refusal("The sources don\u2019t explicitly mention it.")


def test_partial_answers_and_normal_negatives_are_not_refusals():
    assert not is_refusal("Ada married in 1835 [1]. The documents do not state the church.")
    assert not is_refusal("The document does not need a summary line [1].")
    assert not is_refusal("Reef 2050 does not include climate measures [1].")


def test_source_footnotes_cannot_look_like_citations():
    assert defuse_brackets("later 1840s.[35] Then (x)[1][2, 3] end") == "later 1840s. Then (x) end"
    assert defuse_brackets("x = items[0]") == "x = items(0)"
    prompt = build_prompt("Q?", [Chunk("a:0:0", "a", None, "word[1] fact.[2]")])
    assert cited_numbers(prompt) == [1]  # only our own source number is left
    assert "word(1) fact." in prompt
