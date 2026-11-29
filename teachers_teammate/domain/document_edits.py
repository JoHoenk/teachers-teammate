"""Plain-position edits applied to a formatted document, with the notation kept.

A card action of the Check tab is a :class:`~.proofreading.text_edits.TextEdit` in character
offsets of the *plain* text (:func:`~.formatted_text.flat_chunks`), while the document it changes
carries the notation: bold, italic, crossed-out runs, tables, lists.  This module is the one rule
that turns the first into the second, without a widget:

===============  ==========================================================
Replacement      The new text takes the style of the run it replaces; a
                 replacement across style boundaries gets none.
Insertion        Style only when both neighbours are the same run.
Deletion         Gone, with its style.
Layout           List markers, table separators and the gap between two
                 blocks are never edited: an edit writes only to the words
                 it covers, and one that covers no word is not applied.  One
                 that reaches into the next block keeps the blocks: its text
                 goes into the first one, split at the gap when it carries
                 it, and the words it covers behind the gap are dropped.
===============  ==========================================================

The rules are :mod:`~.proofreading.markdown_shield`'s, which restores them from a model's answer.
They are stated once here, for the edits the app makes itself.

Pure: no I/O, no Qt, no parser imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

from .formatted_text import (
    LIST_INDENT,
    Block,
    FormattedDocument,
    Span,
    Style,
    list_markers,
    merge_spans,
    strip_spans,
)
from .proofreading.text_edits import TextEdit

#: Where an atom goes: ``()`` is the block's own spans, ``(row, cell)`` a table cell, ``None``
#: is layout (a list marker, a separator, a figure's placeholder) that no edit may write to.
Field = tuple[int, int] | tuple[()] | None


@dataclass(frozen=True)
class _Atom:
    """One character of the plain text: its style, and the place it goes back to."""

    char: str
    style: Style
    block: int
    field: Field
    span: int
    """The run of the source the character came from; ``-1`` for layout."""


def apply_edits(doc: FormattedDocument, edits: Sequence[TextEdit]) -> FormattedDocument:
    """Return *doc* with *edits* applied, the notation of the untouched text kept.

    The edits are in character offsets of the plain text of *doc* and must be disjoint; they
    are applied in one pass, so each offset refers to the text as it was given.
    """
    atoms = _atoms(doc)
    if not atoms:
        return doc
    written: list[_Atom] = []
    cursor = 0
    for edit in sorted(edits, key=lambda item: (item.start, item.end)):
        placed = _placed(atoms, edit.start, edit.end)
        if placed is None:
            continue
        start, end = placed
        written.extend(atoms[cursor:start])
        written.extend(_replacement(atoms, start, end, edit.text))
        cursor = end
    written.extend(atoms[cursor:])
    return _rebuild(doc, written)


def _placed(atoms: Sequence[_Atom], start: int, end: int) -> tuple[int, int] | None:
    """Return the range the edit ``start``..``end`` covers, or ``None`` when it is not applied.

    An insertion that stands on the gap behind a block belongs to that block, as the window puts
    it: its words go behind the last word of the block, not in front of the next one.  An edit
    that lies outside the text, or covers layout only, is not applied at all; the layout an edit
    covers stays.
    """
    if not atoms or not 0 <= start <= end <= len(atoms):
        return None
    if start == end:
        behind = start > 0 and atoms[start - 1].field is not None
        ahead = start < len(atoms) and atoms[start].field is not None
        return (start, start) if behind or ahead else None
    if all(atom.field is None for atom in atoms[start:end]):
        return None
    return (start, end)


def _replacement(atoms: Sequence[_Atom], start: int, end: int, text: str) -> list[_Atom]:
    """Return the atoms *text* becomes in place of ``atoms[start:end]``.

    The words of the range may lie in more than one place — a paragraph, a list item, a table
    cell.  The text goes into the first of them, split at the gap between two places when it
    carries it, one part per place: a gap inside a span would be a new block on the next parse.
    The words of a place that gets no part are dropped.
    """
    places = _places(atoms, start, end)
    if not places:
        return _insertion(atoms, start, text)
    gaps = [
        "".join(atom.char for atom in atoms[before[1] : after[0]])
        for before, after in pairwise(places)
    ]
    written: list[_Atom] = []
    for (first, last), part in zip(places, split_at_gaps(text, gaps), strict=False):
        covered = atoms[first:last]
        styles = {atom.style for atom in covered}
        style = covered[0].style if len(styles) == 1 else Style.NONE
        place = covered[0]
        written.extend(_Atom(char, style, place.block, place.field, place.span) for char in part)
    return written


def _places(atoms: Sequence[_Atom], start: int, end: int) -> list[tuple[int, int]]:
    """Return the ranges of the covered words, one per place the edit reaches into.

    A place is what one block holds as one stretch of text: a paragraph or list item, a table
    cell, a figure.  The layout between two of them is part of neither.
    """
    places: list[tuple[int, int]] = []
    for index in range(start, end):
        atom = atoms[index]
        if atom.field is None:
            continue
        if places and places[-1][1] == index:
            first = atoms[places[-1][0]]
            if (first.block, first.field) == (atom.block, atom.field):
                places[-1] = (places[-1][0], index + 1)
                continue
        places.append((index, index + 1))
    return places


def split_at_gaps(text: str, gaps: Sequence[str]) -> list[str]:
    """Return *text* split at *gaps*: one part per place, the last part the rest.

    A gap the text does not carry leaves the rest of it to the place reached so far, so the words
    of the places behind it are dropped: a rule that carries the newline between two blocks over
    would make one block of them on the next parse.
    """
    parts: list[str] = []
    rest = text
    for gap in gaps:
        if not gap or gap not in rest:
            parts.append(rest)
            rest = ""
            continue
        part, rest = rest.split(gap, 1)
        parts.append(part)
    parts.append(rest)
    return parts


def _insertion(atoms: Sequence[_Atom], at: int, text: str) -> list[_Atom]:
    """Return the atoms *text* becomes where nothing is replaced at *at*."""
    before = atoms[at - 1] if at > 0 else None
    after = atoms[at] if at < len(atoms) else None
    target = after if after is not None and after.field is not None else before
    if target is None or target.field is None:
        return []
    shares = (
        before is not None
        and after is not None
        and before.field is not None
        and after.field is not None
        and (before.block, before.field, before.span) == (after.block, after.field, after.span)
    )
    style = before.style if shares else Style.NONE
    return [_Atom(char, style, target.block, target.field, target.span) for char in text]


def _atoms(doc: FormattedDocument) -> list[_Atom]:
    """Return the plain text of *doc* one character at a time, with the place each goes to.

    The walk is :func:`~.formatted_text.flat_chunks`': the same blocks, the same list markers and
    table separators, the same gap between two blocks, so the offsets are the ones the
    :class:`~.proofreading.text_edits.TextEdit` values of a card action are in.
    """
    atoms: list[_Atom] = []
    emitted = False
    previous_was_item = False
    for block_index, (block, marker) in enumerate(list_markers(doc.blocks)):
        pieces = _pieces(block, marker)
        if not "".join(span.text for _field, spans in pieces for span in spans).strip():
            continue
        is_item = block.kind == "list_item"
        if emitted:
            gap = "\n" if is_item and previous_was_item else "\n\n"
            atoms.extend(_Atom(char, Style.NONE, block_index, None, -1) for char in gap)
        for field, spans in pieces:
            for span_index, span in enumerate(spans):
                atoms.extend(
                    _Atom(
                        char,
                        span.style,
                        block_index,
                        field,
                        -1 if field is None else span_index,
                    )
                    for char in span.text
                )
        previous_was_item = is_item
        emitted = True
    return atoms


def _pieces(block: Block, marker: str) -> list[tuple[Field, tuple[Span, ...]]]:
    """Return the text of *block* in the pieces an edit may write to.

    A paragraph-like block is one piece (with the list marker in front of it, which is layout), a
    table is one piece per cell, a figure is its placeholder and nothing else.
    """
    if block.kind == "figure":
        return [(None, (Span(f"[{block.text.strip() or 'image'}]"),))]
    if block.kind == "table":
        pieces: list[tuple[Field, tuple[Span, ...]]] = []
        for row_index, row in enumerate(block.rows):
            if not row:
                continue
            if pieces:
                pieces.append((None, (Span("\n"),)))
            for cell_index, cell in enumerate(row):
                if cell_index:
                    pieces.append((None, (Span(" | "),)))
                pieces.append(((row_index, cell_index), strip_spans(cell)))
        return pieces
    spans = strip_spans(block.spans)
    if block.kind == "list_item" and spans:
        return [(None, (Span(LIST_INDENT * block.level + marker),)), ((), spans)]
    return [((), spans)]


def _rebuild(doc: FormattedDocument, atoms: Sequence[_Atom]) -> FormattedDocument:
    """Return the document *atoms* make: every character back in the place it came from."""
    written: dict[tuple[int, Field], list[Span]] = {}
    for atom in atoms:
        if atom.field is None:
            continue
        written.setdefault((atom.block, atom.field), []).append(Span(atom.char, atom.style))
    blocks: list[Block] = []
    for block_index, block in enumerate(doc.blocks):
        if block.kind == "table":
            rows = tuple(
                tuple(
                    merge_spans(written.get((block_index, (row_index, cell_index)), []))
                    for cell_index in range(len(row))
                )
                for row_index, row in enumerate(block.rows)
            )
            blocks.append(replace(block, rows=rows))
        elif block.kind == "figure":
            blocks.append(block)
        else:
            blocks.append(replace(block, spans=merge_spans(written.get((block_index, ()), []))))
    return FormattedDocument(tuple(blocks))
