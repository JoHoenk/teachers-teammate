"""The stored document's view, built from a state without the store.

The view is what a reader is given: the machine's texts, the pages and how each stored result
was sent.  What the teacher changed is the application's to fill in, so a view built here says
they did nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from teachers_teammate.domain.data_location import SentRecord
from teachers_teammate.domain.document_state import DocumentState
from teachers_teammate.domain.document_view import to_view
from teachers_teammate.domain.stages import Stage
from teachers_teammate.domain.teacher_work import WorkStatus

SOURCE = Path("/scans/essay.jpg")
"""One source document; the view's id is the resolved path its caller passes."""

READING = "Die Katze sitzt auf dem Dach."
"""The text the reader read, which the proofreading left as it was."""


def _state(**overrides: Any) -> DocumentState:
    """Return a stored record of :data:`SOURCE`, read and proofread."""
    return DocumentState(
        schema_version=1,
        source_path=str(SOURCE),
        source_hash="hash",
        reading=READING,
        answer_text=READING,
        text_format="plain",
        ocr_done=True,
        correction_done=True,
        **overrides,
    )


def test_a_state_becomes_the_view_a_reader_is_given() -> None:
    """
    Given  a stored record, read and proofread, with no content review
    When   the view is built from it
    Then   the machine's texts and the notation are the view's, the steps that ran are done, and
           nothing of the teacher's work is in it
    """
    view = to_view(SOURCE, _state(), source_id=str(SOURCE.resolve()))

    assert view.source_id == str(SOURCE.resolve())
    assert view.name == SOURCE.name
    assert view.transcription == READING
    assert view.reading == READING
    assert view.reading_format == "plain"
    assert view.corrected == READING
    assert view.answer_text == READING
    assert view.text_format == "plain"
    assert view.ocr_done
    assert view.correction_done
    assert not view.evaluation_done
    assert view.task_marks == ()
    assert view.not_task == ()
    assert view.work == WorkStatus()


def test_a_stage_that_did_not_run_has_no_sent_line() -> None:
    """
    Given  a record whose proofreading and content review were both sent, and a state that says
           only the proofreading is done
    When   the view is built from it
    Then   the proofreading has a line saying where it went, and the review has none, because a
           stage that is not done has no stored result to have sent
    """
    record = SentRecord(provider="ollama", model="gemma4:e4b", endpoint="http://127.0.0.1:11434")

    view = to_view(
        SOURCE,
        _state(
            evaluation_done=False,
            sent=record.to_dict(),
            evaluation_sent=record.to_dict(),
        ),
        source_id=str(SOURCE.resolve()),
    )

    assert set(view.sent) == {Stage.CORRECTION}
    assert view.sent[Stage.CORRECTION].record.provider == "ollama"
