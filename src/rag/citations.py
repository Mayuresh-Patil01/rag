"""Check the model's citations in code.

Small models don't always follow instructions, so we never trust the citations
blindly: every [n] must point to a chunk we actually gave the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NOT_FOUND = "I couldn't find that in your documents."

# matches [1], [2, 3], [1,2,5]
_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True)
class CitationCheck:
    status: str  # "ok" | "not_found" | "soft_refusal" | "uncited" | "invalid"
    cited: list[int]  # every number the answer cites, in order of first use
    invalid: list[int]  # cited numbers that don't match a retrieved chunk

    @property
    def valid(self) -> list[int]:
        return [n for n in self.cited if n not in self.invalid]


def is_not_found(answer: str) -> bool:
    text = answer.replace("’", "'").lower()
    return (
        "couldn't find that in your documents" in text
        or "could not find that in your documents" in text
    )


# "The provided documents do not state ...": a refusal in the model's own words
_SOFT_REFUSAL = re.compile(
    r"^\W*(?:unfortunately,?\s+)?the\s+(?:provided\s+|given\s+|available\s+)?"
    r"(?:documents?|sources?|text|passages?|context)(?:\s+provided)?\s+"
    r"(?:do(?:es)?\s+not|don't|doesn't)\s+(?:\w+\s+)?"
    r"(?:state|mention|contain|provide|specify|include|say|give|explain|describe)\b",
    re.IGNORECASE,
)


def is_refusal(answer: str) -> bool:
    """Exact refusal phrase, or an answer that opens by saying the documents don't say."""
    return is_not_found(answer) or bool(_SOFT_REFUSAL.match(answer.replace("\u2019", "'")))


def defuse_brackets(text: str) -> str:
    """Remove a source's own footnotes like [35], which the model would copy as citations.

    After a letter, digit or underscore it could be code (items[0]), so it becomes items(0):
    no longer citation-like, but nothing is lost.
    """
    text = re.sub(r"(?<=\w)\[(\d+(?:\s*,\s*\d+)*)\]", r"(\1)", text)
    return _CITE.sub("", text)


def cited_numbers(answer: str) -> list[int]:
    seen: list[int] = []
    for group in _CITE.findall(answer):
        for n in (int(x) for x in group.split(",")):
            if n not in seen:
                seen.append(n)
    return seen


def check_citations(answer: str, num_sources: int) -> CitationCheck:
    cited = cited_numbers(answer)
    invalid = [n for n in cited if not 1 <= n <= num_sources]
    if is_not_found(answer) and not (set(cited) - set(invalid)):
        return CitationCheck("not_found", cited, invalid)
    if is_refusal(answer):
        return CitationCheck("soft_refusal", cited, invalid)
    if invalid:
        return CitationCheck("invalid", cited, invalid)
    if not cited:
        return CitationCheck("uncited", cited, invalid)
    return CitationCheck("ok", cited, invalid)
