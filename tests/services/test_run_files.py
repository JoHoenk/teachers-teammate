"""Unit tests for teachers_teammate.application.run._files."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from unittest.mock import MagicMock, call

import pytest

from teachers_teammate.domain.proofreading.edits import EditPart
from teachers_teammate.domain.proofreading.review import (
    CorrectionReview,
    EditNote,
    UnclearNote,
    align,
)
from teachers_teammate.domain.run_events import FileDone, FileSeconds, FileStarted
from teachers_teammate.domain.run_summary import RunStatus, RunSummary
from teachers_teammate.domain.run_summary import FileOutcome, FileStatus
from teachers_teammate.domain.text import Text
from teachers_teammate.domain.text import text_of
from teachers_teammate.messages import MessageKey, detail
from teachers_teammate.application.run._files import run_files
from teachers_teammate.application.run._results import ProcessingResult
from tests.fakes.recorded_events import RecordedEvents

# ── Helpers ────────────────────────────────────────────────────────────────


def _success(path: Path) -> ProcessingResult:
    return ProcessingResult(
        True,
        saved=(path.stem + ".docx",),
        preview_img="preview.png",
        transcription=Text.plain_text("raw"),
        corrected=Text.plain_text("corrected"),
        evaluation_text="eval",
    )


def _failure(path: Path) -> ProcessingResult:
    return ProcessingResult(False, detail("OCR model timeout"))


def _seconds(_source_id: str) -> FileSeconds:
    """Return no time: these tests hold what a run says, never how long it took."""
    return FileSeconds()


# ── All succeed ────────────────────────────────────────────────────────────


@pytest.mark.use_case("Batch_OCR_Processing")
def test_run_files_all_succeed(tmp_path: Path) -> None:
    """
    Given  two files and a process_file function that succeeds for both
    When   run_files is called
    Then   both file names are in succeeded and failed is empty
    """
    f1 = tmp_path / "a.png"
    f2 = tmp_path / "b.png"
    summary = run_files(
        [f1, f2],
        process_file=_success,
        seconds=_seconds,
        cleanup_tmp=MagicMock(),
        events=RecordedEvents(),
    )
    assert summary.succeeded == ("a.png", "b.png")
    assert summary.failed == ()
    assert summary.skipped == ()
    assert summary.status is RunStatus.DONE


def test_run_files_one_failure(tmp_path: Path) -> None:
    """
    Given  two files and process_file fails on the second
    When   run_files is called
    Then   first file is in succeeded, second is in failed
    """
    f1 = tmp_path / "ok.png"
    f2 = tmp_path / "bad.png"

    def process(path: Path) -> ProcessingResult:
        if path == f2:
            return _failure(path)
        return _success(path)

    summary = run_files(
        [f1, f2],
        process_file=process,
        seconds=_seconds,
        cleanup_tmp=MagicMock(),
        events=RecordedEvents(),
    )

    assert "ok.png" in summary.succeeded
    assert "bad.png" in summary.failed
    assert summary.exit_code == 1


def test_run_files_an_unexpected_error_fails_only_its_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Given  three files and process_file raising a ValueError for the second
    When   run_files is called
    Then   files one and three are saved, the second is failed, and the traceback is logged
    """
    files = [tmp_path / f"{name}.png" for name in ("one", "two", "three")]

    def process(path: Path) -> ProcessingResult:
        if path == files[1]:
            raise ValueError("the stage broke")
        return _success(path)

    done = RecordedEvents()
    with caplog.at_level(logging.ERROR):
        summary = run_files(
            files,
            process_file=process,
            seconds=_seconds,
            cleanup_tmp=MagicMock(),
            events=done,
        )

    assert summary.succeeded == ("one.png", "three.png")
    assert summary.failed == ("two.png",)
    outcomes = [event.outcome for event in done.of(FileDone)]
    assert [outcome.status for outcome in outcomes] == [
        FileStatus.SAVED,
        FileStatus.FAILED,
        FileStatus.SAVED,
    ]
    error = outcomes[1].error
    assert error is not None and error.key is MessageKey.UNEXPECTED_ERROR
    assert any("the stage broke" in line for line in caplog.text.splitlines())


@pytest.mark.use_case("Batch_OCR_Processing")
def test_a_review_that_cannot_be_counted_fails_only_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Given  two files whose results carry a review, and a diff that raises for the first
    When   run_files is called
    Then   the first file fails alone, with its traceback in the log, and the second is saved
    """
    files = [tmp_path / "one.png", tmp_path / "two.png"]
    review = CorrectionReview(
        edits=(
            EditNote(
                id=1,
                parts=(EditPart(raw_start=0, raw_end=3, original="She", corrected="He"),),
                sentences=(0,),
                category="word_choice",
                explanation="Reference.",
            ),
        ),
        unclear=(),
    )

    def process(path: Path) -> ProcessingResult:
        return ProcessingResult(
            True,
            saved=(path.stem + ".docx",),
            transcription=Text.plain_text("She met him."),
            corrected=Text.plain_text("He met him."),
            answer_review=review,
        )

    calls = {"count": 0}

    def counting(raw: str, corrected: str, answer: CorrectionReview) -> object:
        calls["count"] += 1
        if calls["count"] == 1:
            raise ValueError("the diff broke")
        return align(raw, corrected, answer)

    monkeypatch.setattr("teachers_teammate.application.run._files.align", counting)
    done = RecordedEvents()
    with caplog.at_level(logging.ERROR):
        summary = run_files(
            files,
            process_file=process,
            seconds=_seconds,
            cleanup_tmp=lambda: None,
            events=done,
        )

    assert summary.failed == ("one.png",)
    assert summary.succeeded == ("two.png",)
    outcomes = [event.outcome for event in done.of(FileDone)]
    assert [outcome.status for outcome in outcomes] == [FileStatus.FAILED, FileStatus.SAVED]
    error = outcomes[0].error
    assert error is not None and error.key is MessageKey.UNEXPECTED_ERROR
    assert any("the diff broke" in line for line in caplog.text.splitlines())


@pytest.mark.parametrize("control", [KeyboardInterrupt, SystemExit])
def test_run_files_leaves_a_control_exception_to_the_caller(
    tmp_path: Path, control: type[BaseException]
) -> None:
    """
    Given  a process_file function that raises an interrupt or a SystemExit
    When   run_files is called
    Then   the exception reaches the caller: it is not one file's failure
    """

    def process(_path: Path) -> ProcessingResult:
        raise control

    with pytest.raises(control):
        run_files(
            [tmp_path / "a.png"],
            process_file=process,
            seconds=_seconds,
            cleanup_tmp=MagicMock(),
            events=RecordedEvents(),
        )


def test_run_files_a_skipped_file_is_neither_succeeded_nor_failed(tmp_path: Path) -> None:
    """
    Given  two files and process_file reports the second as skipped
    When   run_files is called
    Then   the second is listed under skipped only, and its FileDone carries the status
    """
    f1 = tmp_path / "text.txt"
    f2 = tmp_path / "scan.png"

    def process(path: Path) -> ProcessingResult:
        if path == f2:
            return ProcessingResult(False, detail("Needs text recognition"), skipped=True)
        return _success(path)

    done = RecordedEvents()

    summary = run_files(
        [f1, f2],
        process_file=process,
        seconds=_seconds,
        cleanup_tmp=MagicMock(),
        events=done,
    )

    assert (summary.succeeded, summary.failed, summary.skipped) == (
        ("text.txt",),
        (),
        ("scan.png",),
    )
    assert [event.outcome.status for event in done.of(FileDone)] == [
        FileStatus.SAVED,
        FileStatus.SKIPPED,
    ]


# ── What the run says ─────────────────────────────────────────────────────


@pytest.mark.use_case("Batch_OCR_Processing")
def test_run_files_says_which_file_it_starts(tmp_path: Path) -> None:
    """
    Given  two files
    When   run_files is called
    Then   one FileStarted event per file names the file, its place and how many there are
    """
    f1 = tmp_path / "x.png"
    f2 = tmp_path / "y.png"
    events = RecordedEvents()

    run_files(
        [f1, f2],
        process_file=_success,
        seconds=_seconds,
        cleanup_tmp=MagicMock(),
        events=events,
    )

    assert [(event.file.name, event.number, event.total) for event in events.of(FileStarted)] == [
        ("x.png", 1, 2),
        ("y.png", 2, 2),
    ]


@pytest.mark.use_case("Batch_OCR_Processing")
def test_run_files_says_how_each_file_ended(tmp_path: Path) -> None:
    """
    Given  one file that is saved with the document it wrote
    When   run_files is called
    Then   one FileDone event carries the outcome and the files that were written
    """
    f1 = tmp_path / "doc.png"
    events = RecordedEvents()

    run_files(
        [f1],
        process_file=_success,
        seconds=_seconds,
        cleanup_tmp=MagicMock(),
        events=events,
    )

    done = events.of(FileDone)
    assert len(done) == 1
    assert done[0].outcome.name == "doc.png"
    assert done[0].outcome.status is FileStatus.SAVED
    assert done[0].saved == ("doc.docx",)


# ── Stop event ─────────────────────────────────────────────────────────────


def test_run_files_stop_event_set_skips_all_files(tmp_path: Path) -> None:
    """
    Given  stop_event is already set before run_files begins
    When   run_files is called with two files
    Then   process_file is never called and both files are reported as not started
    """
    f1 = tmp_path / "a.png"
    f2 = tmp_path / "b.png"
    stop = threading.Event()
    stop.set()
    process_file = MagicMock()

    summary = run_files(
        [f1, f2],
        process_file=process_file,
        seconds=_seconds,
        cleanup_tmp=MagicMock(),
        stop_event=stop,
        events=RecordedEvents(),
    )

    process_file.assert_not_called()
    assert summary.succeeded == ()
    assert summary.failed == ()
    assert summary.not_started == ("a.png", "b.png")
    assert summary.status is RunStatus.STOPPED
    assert summary.exit_code == 0


def test_run_files_stop_after_file_lets_the_current_file_finish(tmp_path: Path) -> None:
    """
    Given  three files and "Stop after this file" is pressed while the first one is processed
    When   run_files is called
    Then   the first file succeeds completely, the other two are not started, and the run is
           stopped, not failed
    """
    files = [tmp_path / "a.png", tmp_path / "b.png", tmp_path / "c.png"]
    stop_after = threading.Event()
    events = RecordedEvents()

    def process(path: Path) -> ProcessingResult:
        stop_after.set()
        return _success(path)

    summary = run_files(
        files,
        process_file=process,
        seconds=_seconds,
        cleanup_tmp=MagicMock(),
        stop_after_file_event=stop_after,
        events=events,
    )

    assert summary.succeeded == ("a.png",)
    assert summary.not_started == ("b.png", "c.png")
    assert summary.status is RunStatus.STOPPED
    # One file's turn began, and the two left over never started.
    assert [event.file.name for event in events.of(FileStarted)] == ["a.png"]


def test_run_files_stop_on_the_last_file_after_it_finished_is_done(tmp_path: Path) -> None:
    """
    Given  one file and "Stop after this file" is pressed while it is processed
    When   run_files is called
    Then   nothing was left undone, so the run is done (not stopped)
    """
    stop_after = threading.Event()

    def process(path: Path) -> ProcessingResult:
        stop_after.set()
        return _success(path)

    summary = run_files(
        [tmp_path / "a.png"],
        process_file=process,
        seconds=_seconds,
        cleanup_tmp=MagicMock(),
        stop_after_file_event=stop_after,
        events=RecordedEvents(),
    )

    assert summary.status is RunStatus.DONE


def test_run_files_a_stopped_file_is_neither_succeeded_nor_failed(tmp_path: Path) -> None:
    """
    Given  two files and process_file reports the first as stopped by "Stop now"
    When   run_files is called
    Then   it is listed under stopped only, no error is logged, its FileDone carries the status,
           and the second file is not started
    """
    f1 = tmp_path / "a.png"
    f2 = tmp_path / "b.png"
    stop = threading.Event()
    done = RecordedEvents()

    def process(path: Path) -> ProcessingResult:
        stop.set()
        return ProcessingResult(
            False,
            preview_img="p.png",
            transcription=Text.plain_text("raw"),
            stopped=True,
            stopped_stage="proofreading",
        )

    summary = run_files(
        [f1, f2],
        process_file=process,
        seconds=_seconds,
        cleanup_tmp=MagicMock(),
        stop_event=stop,
        events=done,
    )

    assert summary.stopped == ("a.png",)
    assert summary.failed == ()
    assert summary.not_started == ("b.png",)
    assert summary.status is RunStatus.STOPPED
    stopped = [event.outcome for event in done.of(FileDone)]
    assert [outcome.status for outcome in stopped] == [FileStatus.STOPPED]
    assert stopped[0].stopped_stage == "proofreading"


# ── cleanup_tmp always called ──────────────────────────────────────────────


def test_run_files_cleanup_called_after_success(tmp_path: Path) -> None:
    """
    Given  a normal run
    When   run_files completes
    Then   cleanup_tmp is called exactly once
    """
    f = tmp_path / "doc.png"
    cleanup = MagicMock()

    run_files(
        [f],
        process_file=_success,
        seconds=_seconds,
        cleanup_tmp=cleanup,
        events=RecordedEvents(),
    )

    cleanup.assert_called_once()


def test_run_files_cleanup_called_even_when_stopped(tmp_path: Path) -> None:
    """
    Given  stop_event is set so no files are processed
    When   run_files completes
    Then   cleanup_tmp is still called (via finally)
    """
    stop = threading.Event()
    stop.set()
    cleanup = MagicMock()

    run_files(
        [],
        process_file=MagicMock(),
        seconds=_seconds,
        cleanup_tmp=cleanup,
        stop_event=stop,
        events=RecordedEvents(),
    )

    cleanup.assert_called_once()


def test_run_files_empty_list_returns_empty_and_cleans_up(tmp_path: Path) -> None:
    """
    Given  an empty file list
    When   run_files is called
    Then   nothing is reported and cleanup_tmp is called
    """
    cleanup = MagicMock()

    summary = run_files(
        [],
        process_file=MagicMock(),
        seconds=_seconds,
        cleanup_tmp=cleanup,
        events=RecordedEvents(),
    )

    assert summary == RunSummary()
    cleanup.assert_called_once()


def test_run_files_reports_the_outcome_without_the_texts(tmp_path: Path) -> None:
    """
    Given  a file whose result carries Markdown text
    When   run_files is called
    Then   the FileDone it says names the file and its status, and carries no text
    """
    f1 = tmp_path / "doc.png"
    events = RecordedEvents()

    def _markdown(_file: Path) -> ProcessingResult:
        return ProcessingResult(
            True, saved=("doc.docx",), transcription=text_of("**x**", "markdown")
        )

    run_files(
        [f1],
        process_file=_markdown,
        seconds=_seconds,
        cleanup_tmp=MagicMock(),
        events=events,
    )

    done = events.of(FileDone)
    assert len(done) == 1
    result = done[0].outcome
    assert isinstance(result, FileOutcome)
    assert result.source_id == str(f1.resolve())
    assert result.status is FileStatus.SAVED
    assert not hasattr(result, "reading")


def test_run_files_reports_the_counts_of_the_diff_not_of_the_notes(tmp_path: Path) -> None:
    """
    Given  a result whose single note explains an edit that the word diff splits in two hunks,
           plus one unclear expression
    When   run_files(
               events=RecordedEvents(),
                  ) reports the file
    Then   the summary line counts the two hunks and the unclear expression
    """
    review = CorrectionReview(
        edits=(
            EditNote(
                id=1,
                parts=(
                    EditPart(
                        raw_start=8, raw_end=18, original="his friend", corrected="her friends"
                    ),
                ),
                sentences=(0,),
                category="word_choice",
                explanation="Agreement.",
            ),
        ),
        unclear=(
            UnclearNote(
                raw_start=0, raw_end=3, expression="She", why="Who?", recommendation="Anna"
            ),
        ),
    )
    result = ProcessingResult(
        True,
        saved=("doc.docx",),
        preview_img="preview.png",
        transcription=Text.plain_text("She met his friend."),
        corrected=Text.plain_text("She met her friends."),
        answer_review=review,
    )
    events = RecordedEvents()

    run_files(
        [tmp_path / "doc.png"],
        process_file=lambda _p: result,
        seconds=_seconds,
        cleanup_tmp=lambda: None,
        events=events,
    )

    assert "       \u2192 2 changes, 1 unclear" in events.texts()
