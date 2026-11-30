"""Where the characters of a text end up in another text.

A text is rarely the same length as the one its positions are held against, and every offset after
a difference moves.  Two things make that difference, and both are a run of this map: a text whose
runs were replaced (putting a name back in place of a placeholder, ``[PERSON_1]`` → ``Anna
Müller``) and a text that was diffed against another one.  :meth:`OffsetMap.of_runs` builds the
map from the replaced runs, :meth:`OffsetMap.between` from the diff of two texts, so a position of
either can be carried over without searching for it again.

Outside the runs a position moves by the length difference of the runs before it, so a stretch the
two texts share keeps its characters — the layout whitespace included, which a sum of the word
diff's hunk lengths does not know.  What the other text put in at a position (a run of no width)
goes with what follows it: the position stays before it, as a start and as an end.

Pure: no I/O, no provider imports.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

from .proofreading.word_diff import diff_opcodes, token_offsets, tokenize

Run = tuple[int, int, int, int]
"""``(old_start, old_end, new_start, new_end)``: one changed stretch, in both texts."""


@dataclass(frozen=True)
class OffsetMap:
    """Positions of a text before and after some of its stretches changed.

    ``runs`` holds one :data:`Run` per changed stretch, sorted by ``old_start`` and disjoint.
    Outside the runs a position moves by the length difference of the runs that begin before it;
    inside a changed stretch it has no single counterpart, so :meth:`start` and :meth:`end` widen
    it to the replacement's own bounds.  A position where a run of no width stands is before what
    that run put in.
    """

    runs: tuple[Run, ...] = ()

    @classmethod
    def of_runs(cls, runs: Iterable[Run]) -> OffsetMap:
        """Return the map of a text whose *runs* were replaced.

        *runs* holds one :data:`Run` per replaced stretch, sorted by ``old_start`` and disjoint:
        what :func:`~.anonymization.restore_with_offsets` records for the names it puts back.
        """
        return cls(tuple(runs))

    @classmethod
    def between(cls, text: str, other: str) -> OffsetMap:
        """Return the map of *text* onto *other*, the text it was diffed against.

        Every stretch the word diff reports as changed becomes a run, and a stretch both texts
        share keeps its characters, one to one.  Both texts must be plain (see
        ``Text.plain``): the offsets are character offsets into exactly these
        strings.
        """
        tokens, other_tokens = tokenize(text), tokenize(other)
        at, other_at = token_offsets(tokens), token_offsets(other_tokens)
        runs: list[Run] = []
        for _tag, i1, i2, j1, j2 in diff_opcodes(tokens, other_tokens):
            if tokens[i1:i2] != other_tokens[j1:j2]:
                runs.append((at[i1], at[i2], other_at[j1], other_at[j2]))
        return cls.of_runs(runs)

    def start(self, offset: int) -> int:
        """Return where *offset* begins in the new text.

        A position inside a changed stretch becomes the start of its replacement: the words that
        stood there are gone, and what stands there now begins at that point.
        """
        run = self._run_at(offset)
        if run is not None:
            return run[2]
        return offset + self._shift(offset)

    def end(self, offset: int) -> int:
        """Return where *offset* ends in the new text.

        A position inside a changed stretch becomes the end of its replacement, so a span that
        reaches into one covers the whole replacement.  A span that ends exactly where a run
        begins stops before the replacement: the run is not part of it, nor is what a run of no
        width put in there.
        """
        run = self._run_at(offset)
        if run is not None and offset > run[0]:
            return run[3]
        return offset + self._shift(offset)

    def back(self, offset: int) -> int:
        """Return where *offset* of the new text stands in the old one.

        A position inside a replacement becomes the start of the run it replaced: the words that
        stand there now are not the ones that were there.  The inverse of :meth:`start`.
        """
        index = bisect_right(self._new_ends, offset)
        if index < len(self.runs):
            old_start, _old_end, new_start, new_end = self.runs[index]
            if new_start <= offset < new_end:
                return old_start
        return offset - self._shifts[index]

    @cached_property
    def _old_starts(self) -> tuple[int, ...]:
        """Where each run begins in the old text (sorted, for the bisect)."""
        return tuple(run[0] for run in self.runs)

    @cached_property
    def _new_ends(self) -> tuple[int, ...]:
        """Where each run's replacement ends in the new text (sorted, for the bisect)."""
        return tuple(run[3] for run in self.runs)

    @cached_property
    def _shifts(self) -> tuple[int, ...]:
        """The shift after the first *n* runs, for *n* = 0 … ``len(runs)``."""
        shifts = [0]
        for old_start, old_end, new_start, new_end in self.runs:
            shifts.append(shifts[-1] + (new_end - new_start) - (old_end - old_start))
        return tuple(shifts)

    def _run_at(self, offset: int) -> Run | None:
        """Return the run that holds *offset*, or ``None``.

        The runs are half-open, so a position at a run's end is already past it.
        """
        index = bisect_right(self._old_starts, offset) - 1
        if index < 0:
            return None
        run = self.runs[index]
        return run if offset < run[1] else None

    def _shift(self, offset: int) -> int:
        """Return how far the new text runs ahead of the old one at *offset*.

        Only the runs that begin before *offset* count: for a run with width that is the same as
        ending at or before it, and a run of no width at *offset* stays after it.
        """
        return self._shifts[bisect_left(self._old_starts, offset)]
