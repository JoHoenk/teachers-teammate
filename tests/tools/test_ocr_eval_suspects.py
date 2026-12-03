"""The words every model read otherwise: named from the local transcriptions, never stored."""

from __future__ import annotations

from pathlib import Path

from tools.ocr_eval import pages, records, runs, suspects


def _set(root: Path, text: str = "Der {Hund} bellt laut") -> pages.PageSet:
    """Write a page set of one page and return it loaded."""
    group = root / "handwritten_scan"
    group.mkdir(parents=True)
    (group / "s01.png").write_bytes(b"page")
    (group / f"s01{pages.REFERENCE_SUFFIX}").write_text(text, encoding="utf-8")
    (root / pages.METADATA_NAME).write_text('{"id": "s01", "writer": "w1"}\n', encoding="utf-8")
    return pages.load(root)


def _run(
    model: str,
    missed: tuple[int, ...],
    *,
    words: int = 4,
    scorer_version: int = records.SCORER_VERSION,
) -> runs.Stored:
    """Return a run of *model* that missed the words at *missed* on page s01."""
    record = records.RunRecord(
        header=records.Header(
            model=model,
            engine="ollama",
            prompt="app",
            preset="R",
            scorer_version=scorer_version,
        ),
        pages=(
            records.PageNumbers(
                page="s01",
                group="handwritten_scan",
                split="tune",
                cer=0.1,
                wer=0.1,
                bag_wer=0.1,
                kept=None,
                words=words,
                characters=20,
                missed=missed,
            ),
        ),
    )
    return runs.Stored(runs.run_name(record.header), record)


def test_a_word_every_model_missed_is_named(tmp_path: Path) -> None:
    """Given three models that each missed the third word, and one of them another word too
    When   the suspects are found
    Then   only the third word is named, with its page and the models that read the page
    """
    page_set = _set(tmp_path)
    found = [_run("a", (2,)), _run("b", (2, 3)), _run("c", (1, 2))]

    named, notes = suspects.suspects(found, page_set)

    assert [(one.page, one.index, one.word, one.models) for one in named] == [
        ("s01", 2, "bellt", 3)
    ]
    assert notes == []
    assert "| handwritten_scan | s01 | 3 | bellt |  | 3 |" in suspects.table(named)


def test_a_braced_word_is_named_as_the_student_s_mistake(tmp_path: Path) -> None:
    """Given three models that each missed the braced word
    When   the suspects are found
    Then   the word is named and marked as braced, so the reader sees it may be a correction
    """
    named, _notes = suspects.suspects(
        [_run("a", (1,)), _run("b", (1,)), _run("c", (1,))], _set(tmp_path)
    )

    assert [(one.word, one.braced) for one in named] == [("Hund", True)]


def test_a_run_of_another_scorer_version_is_left_out(tmp_path: Path) -> None:
    """Given three models that missed one word, one of them scored with an older version
    When   the suspects are found
    Then   the older run is left out and said, because its positions count other tokens
    """
    found = [_run("a", (2,)), _run("b", (2,)), _run("c", (2,), scorer_version=1)]

    named, notes = suspects.suspects(found, _set(tmp_path))

    assert named == []
    assert notes == [f"{found[2].name}: scored with another scorer version"]


def test_too_few_models_name_nothing(tmp_path: Path) -> None:
    """Given two models that both missed one word
    When   the suspects are found with three models asked for
    Then   nothing is named: two models agreeing is not enough to doubt the transcription
    """
    named, _notes = suspects.suspects([_run("a", (2,)), _run("b", (2,))], _set(tmp_path))

    assert named == []


def test_a_run_scored_against_another_text_is_left_out_and_said(tmp_path: Path) -> None:
    """Given a run whose page held five words where the transcription now holds four
    When   the suspects are found
    Then   that run's page is left out, and a note names it
    """
    found = [_run("a", (2,)), _run("b", (2,)), _run("c", (2,)), _run("d", (0,), words=5)]

    named, notes = suspects.suspects(found, _set(tmp_path))

    assert [one.word for one in named] == ["bellt"]
    assert len(notes) == 1
    assert "another text" in notes[0]
