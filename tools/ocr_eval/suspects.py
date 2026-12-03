"""The transcription's words every model read otherwise: a second look may find a slip there.

A record holds, per page, the positions of the transcription's words a reading got wrong — numbers
only.  A word that every run misses, across several models, is more likely a slip of the
transcription than a word all of them misread.  This module lines the records up against the
local page set and names those words; the words are read from the developer's own transcriptions
and printed, never stored.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .metrics import reference_of
from .pages import PageSet
from .records import SCORER_VERSION
from .runs import Stored

LEAST_MODELS = 3
"""How many models must have read a page before a word they all missed is named."""


@dataclass(frozen=True)
class Suspect:
    """One word of a transcription that every run of the page read otherwise."""

    page: str
    group: str
    index: int
    """The word's position among the transcription's tokens, from 0."""
    word: str
    braced: bool
    """Whether the transcription marks the word as the student's mistake."""
    models: int
    """How many models read the page and missed the word."""


def suspects(
    found: Sequence[Stored], page_set: PageSet, *, least: int = LEAST_MODELS
) -> tuple[list[Suspect], list[str]]:
    """Return the words every run of a page missed, and what was left out and why.

    A page counts only when runs of at least *least* models read it.  A run of another scorer
    version holds positions among other tokens, so it is left out, and said.  A run whose word
    count of a page differs from the transcription's was scored against another text, so that page
    of it is left out, and said.
    """
    cases = {case.page_id: case for case in page_set.cases}
    missed: dict[str, list[set[int]]] = {}
    models: dict[str, set[str]] = {}
    notes: list[str] = []
    for one in found:
        if one.record.header.scorer_version != SCORER_VERSION:
            notes.append(f"{one.name}: scored with another scorer version")
            continue
        for page in one.record.pages:
            case = cases.get(page.page)
            if case is None:
                notes.append(f"{one.name}: page {page.page} is not in this page set")
                continue
            reference = reference_of(case.reference)
            if len(reference.words) - len(reference.illegible) != page.words:
                notes.append(f"{one.name}: page {page.page} was scored against another text")
                continue
            missed.setdefault(page.page, []).append(set(page.missed))
            models.setdefault(page.page, set()).add(one.header.model)
    found_words: list[Suspect] = []
    for case in page_set.cases:
        seen = missed.get(case.page_id)
        if not seen or len(models[case.page_id]) < least:
            continue
        reference = reference_of(case.reference)
        found_words.extend(
            Suspect(
                page=case.page_id,
                group=case.group,
                index=index,
                word=reference.words[index],
                braced=index in reference.braced,
                models=len(models[case.page_id]),
            )
            for index in sorted(set.intersection(*seen))
            if index < len(reference.words)
        )
    return found_words, notes


def table(found: Sequence[Suspect]) -> str:
    """Return the suspects as a markdown table, in the set's order."""
    lines = [
        "| Group | Page | Word # | Word | Braced | Models |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    lines.extend(
        f"| {one.group} | {one.page} | {one.index + 1} | {one.word.replace('|', '\\|')} "
        f"| {'yes' if one.braced else ''} | {one.models} |"
        for one in found
    )
    return "\n".join(lines)
