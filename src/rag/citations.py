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
    status: str  # "ok" | "not_found" | "uncited" | "invalid"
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
    if invalid:
        return CitationCheck("invalid", cited, invalid)
    if not cited:
        return CitationCheck("uncited", cited, invalid)
    return CitationCheck("ok", cited, invalid)
