"""Proofreading a text that is too long for one request, in several pieces.

:class:`ChunkingCorrector` decorates any :class:`~teachers_teammate.application.engines.Corrector` whose
connection can only carry a limited amount of text per request; its
:meth:`~teachers_teammate.application.engines.Corrector.pieces` counts the requests a text takes, so the
console line and the run cannot disagree.

The pieces are the engines' own concern, not the exchange's: an online provider manages its own
window and is left unwrapped, while the Ollama port asks for a fixed one.
"""

from __future__ import annotations

from collections.abc import Sequence

from ...domain.formatted_text import TextFormat
from ...domain.proofreading.result import CorrectionOutcome
from ...domain.proofreading.review import CorrectionReview, fits, merge_reviews
from ...domain.text import Text
from ...domain.text_chunks import Chunk, split_for_budget
from ...messages import Message, chunk_failure, explanations_missing
from ..ports import Corrector


class ChunkingCorrector(Corrector):
    """Proofreads a text that is too long for one request in several pieces.

    Wraps a corrector whose connection can only carry a limited amount of text per request.  The
    wrapped corrector says how much that is (:meth:`Corrector.max_text_chars`), asked for each
    call because the budget depends on the notation: Markdown adds a notation hint to the
    system prompt.  A text that fits — and every text when the budget is not positive — goes to
    the wrapped corrector unchanged, so the common case behaves exactly as before.  A longer
    text is split by :func:`~teachers_teammate.domain.text_chunks.split_for_budget` at
    paragraph, then sentence boundaries; each piece is corrected on its own and the answers are
    merged back into one text, with the original whitespace between the pieces.

    Splitting costs the context across a boundary: a change that depends on a sentence before
    the cut cannot be made.  Cutting at paragraph and sentence ends keeps that rare.

    Failure is all-or-nothing: one piece that failed — a ``failed`` outcome, or a
    :exc:`~teachers_teammate.exceptions.StageError` that goes up as it is — fails the whole text,
    because a half-corrected text must never be stored; a ``failed`` outcome keeps the original
    text.  The pieces after a failed one are not sent: their answers would be thrown away, and
    with an unreachable server each would wait out the timeout.  A piece whose explanation step failed only costs the explanations of that
    piece; the file is not failed and says so in the warning.
    """

    def __init__(self, inner: Corrector) -> None:
        self._inner = inner

    @property
    def inner(self) -> Corrector:
        """Return the corrector that handles one piece."""
        return self._inner

    def split(
        self, transcription: str, language: str, *, text_format: TextFormat
    ) -> tuple[Chunk, ...] | None:
        """Return the pieces *transcription* is proofread in, or ``None`` when it goes out whole.

        A text goes out whole when the wrapped corrector has no budget, or the text fits it.
        The one place that decides, so :meth:`correct` and a tool that counts the requests of a
        text cannot disagree.
        """
        max_chars = self._inner.max_text_chars(language, text_format=text_format)
        if max_chars is None or max_chars <= 0 or len(transcription) <= max_chars:
            return None
        return tuple(split_for_budget(transcription, max_chars, text_format))

    def max_text_chars(self, language: str, *, text_format: TextFormat) -> int | None:
        """Return the budget of one piece: the wrapped corrector's."""
        return self._inner.max_text_chars(language, text_format=text_format)

    def pieces(self, text: str, language: str, *, text_format: TextFormat) -> int | None:
        """Return how many requests proofreading *text* takes, ``None`` when unbounded."""
        if self._inner.max_text_chars(language, text_format=text_format) is None:
            return None
        chunks = self.split(text, language, text_format=text_format)
        if chunks is None:
            return 1
        return max(1, sum(1 for chunk in chunks if chunk.text.strip()))

    def correct(
        self, transcription: str, language: str, *, text_format: TextFormat
    ) -> CorrectionOutcome:
        """Return the proofread text, merging the reviews of all the pieces."""
        chunks = self.split(transcription, language, text_format=text_format)
        if chunks is None:
            return self._inner.correct(transcription, language, text_format=text_format)
        outcomes: list[CorrectionOutcome] = []
        for chunk in chunks:
            if not chunk.text.strip():
                # Whitespace-only pieces carry nothing to proofread; a request would be wasted.
                outcomes.append(CorrectionOutcome(text=chunk.text))
                continue
            outcome = self._inner.correct(chunk.text, language, text_format=text_format)
            if outcome.failed:
                return CorrectionOutcome(
                    text=transcription,
                    review=None,
                    warnings=outcome.warnings or (chunk_failure(),),
                    failed=True,
                )
            outcomes.append(outcome)
        answerable = [
            outcome for outcome, chunk in zip(outcomes, chunks, strict=True) if chunk.text.strip()
        ]
        reviews = [outcome.review for outcome in answerable if outcome.review is not None]
        merged, lost = merged_review(
            outcomes, [chunk.text for chunk in chunks], transcription, text_format
        )
        incomplete = lost or (bool(reviews) and len(reviews) < len(answerable))
        warnings = join_warnings(
            *(outcome.warnings for outcome in outcomes),
            (explanations_missing(),) if incomplete else (),
        )
        return CorrectionOutcome(
            text=_join_text(outcomes, chunks),
            review=merged,
            warnings=warnings,
            left_out=sum(outcome.left_out for outcome in outcomes),
            fell_back=any(outcome.fell_back for outcome in outcomes),
        )


def join_warnings(*warnings: tuple[Message, ...]) -> tuple[Message, ...]:
    """Return the distinct warnings of every piece, in the order they happened."""
    return tuple(dict.fromkeys(warning for piece in warnings for warning in piece))


def _join_text(outcomes: list[CorrectionOutcome], chunks: tuple[Chunk, ...]) -> str:
    """Return the corrected pieces joined with the separators of the source text."""
    return "".join(
        outcome.text + chunk.separator for outcome, chunk in zip(outcomes, chunks, strict=True)
    )


def merged_review(
    outcomes: Sequence[CorrectionOutcome],
    pieces: Sequence[str],
    transcription: str,
    text_format: TextFormat,
) -> tuple[CorrectionReview | None, bool]:
    """Return one review over *transcription* from the answers to its *pieces*, and whether a piece
    lost its review.

    A piece's review is anchored in the plain text of that piece, so it is found in the plain
    text of the whole from a forward cursor and shifted there.  A piece whose plain text is not
    found, or whose shifted review no longer quotes the words it points at, loses its review:
    the file keeps the explanations of the other pieces and says that some are missing.
    """
    whole = Text.parse(transcription, text_format).plain
    cursor = 0
    found: list[tuple[int, CorrectionReview]] = []
    lost = False
    for outcome, piece in zip(outcomes, pieces, strict=True):
        if not piece.strip():
            continue
        piece_plain = Text.parse(piece, text_format).plain
        start = whole.find(piece_plain, cursor)
        if start >= 0:
            # Every piece moves the cursor, a piece without a review too: a later piece with the
            # same words (a repeated paragraph) must not be found at the earlier one's place.
            cursor = start + len(piece_plain)
        if outcome.review is None:
            continue
        if start < 0:
            lost = True
            continue
        shifted = outcome.review.shifted(start)
        if not fits(shifted, whole):
            lost = True
            continue
        found.append((start, outcome.review))
    if not found:
        return None, lost
    return merge_reviews(found, whole), lost
