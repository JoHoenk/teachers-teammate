"""The one place a stored document becomes the view a reader shows.

The cache holds the machine's texts; the teacher's work holds theirs.  Every reader — the queue,
checking a document, Export, Copy, *What is sent* — shows the document as it is *now*, which is the
merge of the two.  That merge happens here and nowhere else: nothing outside the cache's own code
reads the texts of a ``DocumentState``.

A stored review that no longer quotes the words it points at in the transcription is dropped here,
with one logged warning, so the queue, checking a document and Export all see the same one.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import logging
from pathlib import Path

from ...domain.document_state import DocumentState, reset_fields
from ...domain.document_texts import DocumentTexts
from ...domain.document_view import DocumentStateView, to_view
from ...domain.freshness import (
    ExpectedHashes,
    correction_kept_over_settings,
    first_stale_stage_for_hashes,
    stage_hashes,
)
from ...domain.proofreading.review import CorrectionReview, fitted_review
from ...domain.stages import Stage
from ...domain.text import Text
from ._queue import source_id_of

_logger = logging.getLogger(__name__)


def merged_view(
    view: DocumentStateView,
    state: DocumentState,
    texts: DocumentTexts,
    *,
    kept_over_settings: bool = False,
) -> DocumentStateView:
    """Return *view* with *texts*, and what the teacher did to them.

    *texts* are the document's merge of its record and its work
    (:func:`~teachers_teammate.domain.document_state.document_texts_of`), which is what every
    reader got from the store.  *kept_over_settings* says the stored answer is stale only by its
    settings and was kept because the teacher worked on it; only a caller that knows the expected
    hashes can say so.
    """
    return replace(
        view,
        transcription=texts.transcription.source,
        text_format=texts.format,
        answer_review=_fitted(
            view.answer_review,
            texts.transcription,
            source_id=view.source_id,
            name=view.name,
        ),
        corrected=texts.corrected,
        answer_text=texts.answer.corrected if texts.answer is not None else "",
        task_marks=state.task_marks,
        not_task=texts.work.not_task if texts.work is not None else (),
        work=texts.status(kept_over_settings=kept_over_settings),
    )


def _fitted(
    review: CorrectionReview | None,
    transcription: Text,
    *,
    source_id: str,
    name: str,
) -> CorrectionReview | None:
    """Return *review*, or ``None`` when it no longer quotes the words it points at.

    A review that does not fit the transcription would put the model's explanations on other
    words than the ones it changed, and a half-right review is worse than none: the text still
    diffs against the corrected one, so the changes stay visible as changes without a reason.
    """
    fitted = fitted_review(review, transcription.plain)
    if review is not None and fitted is None:
        _warn_dropped(source_id, name, review)
    return fitted


@lru_cache(maxsize=256)
def _warn_dropped(
    source_id: str,  # noqa: ARG001  # the cache key: one warning per document and review
    name: str,
    review: CorrectionReview,  # noqa: ARG001
) -> None:
    """Log the dropped review of one document once: every read of it comes through here."""
    _logger.warning("Dropped the review of %s: it does not match the text it was made for", name)


def forget_texts() -> None:
    """Empty the cache of this module: the reviews whose warning was already logged."""
    _warn_dropped.cache_clear()


def reconciled_view(
    file: Path,
    state: DocumentState,
    texts: DocumentTexts,
    expected: ExpectedHashes,
) -> DocumentStateView:
    """Return the view of *state* as the next run would find it, merged with *texts*.

    A stage whose settings changed is shown as not done, unless the teacher's work keeps it
    (:func:`~teachers_teammate.domain.freshness.stage_hashes` decides, the
    same way for the queue, the run and the commands that edit), and a proofreading kept over
    other settings says so.  The texts stay: the queue still shows them.
    """
    flags = stage_hashes(state, texts, expected)
    stale_stage = first_stale_stage_for_hashes(flags)
    if stale_stage is not None:
        state = _without_done_flags(state, stale_stage)
    return merged_view(
        to_view(file, state, source_id=source_id_of(file)),
        state,
        texts,
        kept_over_settings=correction_kept_over_settings(flags),
    )


def _without_done_flags(state: DocumentState, stale_stage: Stage) -> DocumentState:
    """Return *state* with the ``*_done`` flags of *stale_stage* and later cleared."""
    return replace(
        state,
        **{
            name: value
            for name, value in reset_fields(stale_stage).items()
            if name.endswith("_done")
        },
    )
