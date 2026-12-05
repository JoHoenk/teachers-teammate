"""What one file's processing answers: a saved file, one left out, one stopped, one that failed.

The stages of a file raise :class:`Stopped` to say that the teacher pressed "Stop now".
:class:`~teachers_teammate.application.run._file.FileProcessor` turns every way out into a
:class:`ProcessingResult`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...messages import Message

if TYPE_CHECKING:
    from ...domain.proofreading.review import CorrectionReview
    from ...domain.stages import Stage
    from ...domain.text import Text


@dataclass(frozen=True)
class ProcessingResult:
    """Result of processing a single input file through all pipeline stages.

    A saved file carries its texts and the output files it wrote (the run counts the changes of
    its proofreading); a file that failed or was left out says why and carries nothing else.
    """

    ok: bool
    message: Message | None = None
    """Why the file failed or was left out; ``None`` when it was saved or stopped."""
    saved: tuple[str, ...] = ()
    """With ``ok``: the output files written, named below the output folder; empty when the run
    wrote none."""
    preview_img: str = ""
    transcription: Text | None = None
    """The document's text: what was read, or the teacher's fix where they made one."""
    corrected: Text | None = None
    """The text a teacher reads: the teacher's own where they edited it, else the machine's
    answer.  ``None`` until something was proofread."""
    evaluation_text: str = ""
    warnings: tuple[Message, ...] = ()
    answer_review: CorrectionReview | None = None
    """Explanations and unclear expressions of the proofreading, ``None`` without a review."""
    answer_warnings: tuple[Message, ...] = ()
    """Why this file has no review (e.g. the fallback to corrections-only); empty when none."""
    skipped: bool = False
    """The file was left out on purpose (a scan while text recognition is off): neither a
    success nor a failure.  ``ok`` is ``False`` and ``message`` says why."""
    stopped: bool = False
    """The run was stopped before this file was complete: neither a success nor a failure.
    ``ok`` is ``False`` and ``stopped_stage`` says before which step; the steps that were done
    are stored and reused by the next run."""
    stopped_stage: str = ""
    """With ``stopped``: the :class:`~teachers_teammate.domain.stages.Stage` the stop cut short
    (``"ocr"``, ``"correction"`` or ``"evaluation"``); empty when the file did not get as far as
    telling."""

    @classmethod
    def failure(cls, message: Message) -> ProcessingResult:
        """Return the result of a file that failed, with the message that says why."""
        return cls(False, message)

    @classmethod
    def left_out(cls, message: Message) -> ProcessingResult:
        """Return the result of a file skipped on purpose; *message* says why."""
        return cls(False, message, skipped=True)

    @classmethod
    def stopped_at(
        cls,
        stage: str = "",
        *,
        preview_img: str = "",
        transcription: Text | None = None,
        corrected: Text | None = None,
        answer_review: CorrectionReview | None = None,
        answer_warnings: tuple[Message, ...] = (),
    ) -> ProcessingResult:
        """Return the result of a file stopped at *stage*, carrying only what is stored.

        *stage* stays empty when no stage of this file turned the stop into a result.
        """
        return cls(
            False,
            preview_img=preview_img,
            transcription=transcription,
            corrected=corrected,
            answer_review=answer_review,
            answer_warnings=answer_warnings,
            stopped=True,
            stopped_stage=stage,
        )


class Stopped(Exception):
    """Ends this file because the teacher pressed "Stop now"; it carries the result to report.

    Not a failure and not an error: the steps that were done are stored, and the next run picks
    them up.
    """

    def __init__(self, result: ProcessingResult) -> None:
        super().__init__()
        self.result = result


def stopped_result(
    stage: Stage,
    *,
    preview_img: str = "",
    transcription: Text | None = None,
    corrected: Text | None = None,
    answer_review: CorrectionReview | None = None,
    answer_warnings: tuple[Message, ...] = (),
) -> Stopped:
    """Return the stop that ends a file at *stage*.

    It carries only what is already stored (the texts, and the review and warning that belong
    to a stored correction), so the row shows what the next run reuses.
    """
    return Stopped(
        ProcessingResult.stopped_at(
            stage,
            preview_img=preview_img,
            transcription=transcription,
            corrected=corrected,
            answer_review=answer_review,
            answer_warnings=answer_warnings,
        )
    )
