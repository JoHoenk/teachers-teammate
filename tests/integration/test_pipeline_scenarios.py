"""End-to-end scenario tests for the OCR pipeline.

These exercise stages that the other integration modules don't cover:
correction → DOCX (both formats), automatic evaluation, anonymization, the
resume/freshness cache path, and multi-page PDF OCR.  The proofreading step is a
:class:`~tests.fakes.fake_corrector.FakeCorrector` handed to the run, and the DOCX
builder runs for real.
"""

from __future__ import annotations

import os
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any
import zipfile
from unittest.mock import MagicMock, patch

import pytest
from docx import Document
from PIL import Image

from teachers_teammate.application.ports import Evaluator
from teachers_teammate.composition import build_app_services
from teachers_teammate.domain.anonymization import restore
from teachers_teammate.domain.evaluation import EvaluationOutcome
from teachers_teammate.domain.formatted_text import normalize_text_format
from teachers_teammate.domain.proofreading.edits import EditPart
from teachers_teammate.domain.proofreading.result import CorrectionOutcome
from teachers_teammate.domain.proofreading.review import CorrectionReview, EditNote, fits
from teachers_teammate.messages import detail
from teachers_teammate.domain.proofreading.word_diff import word_diff
from teachers_teammate.domain.text import Text
from teachers_teammate.exceptions import OCRError
from teachers_teammate.infrastructure.file_discovery import FileDiscovery
from teachers_teammate.infrastructure.model_files import MODELS_DIR_ENV
from teachers_teammate.application.run import RunBatch, TaskTextService
from teachers_teammate.application.engines import ChunkingCorrector
from teachers_teammate.application.ports import Corrector, Evaluator
from teachers_teammate.infrastructure.state_repository import StateRepository
from teachers_teammate.infrastructure.storage_root import resolve_artifact_dir
from tests.conftest import (
    app_anonymizer,
    make_config,
    pipeline_dependencies,
    with_settings,
    reader_store,
    teacher_work_store,
    skip_no_reader_models,
)
from tests.fakes.fake_corrector import FakeCorrector, no_llm
from tests.fakes.fake_page_reader import FakePageReader


def _state_for(cfg, source: Path):
    return StateRepository(resolve_artifact_dir(cfg.output_dir) / "state").load(source)


def _dependencies(
    tmp_path: Path, corrector: Corrector, *, evaluator: Evaluator | None = None, **builders: Any
):
    """Return what a run is given from outside: *corrector* proofreads, *evaluator* reviews."""
    return pipeline_dependencies(
        tmp_path,
        corrector=corrector,
        evaluator=evaluator,
        llm=no_llm,
        **builders,
    )


# ── correction → DOCX (both formats) ─────────────────────────────────────────


@pytest.mark.parametrize("fmt", ["table", "comments"])
@pytest.mark.criterion("DOCX_Report_Export_Run_Writes_One_Per_Document")
def test_correction_produces_openable_docx(tmp_path: Path, fmt: str) -> None:
    """
    Given  correction enabled and docx_enabled with the given format
    When   RunBatch.run() processes a TXT file
    Then   a .docx is written for that file and is openable by python-docx
    """
    cfg = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider="openai",
        docx_enabled=True,
        docx_format=fmt,
    )
    source = cfg.input_dir / "essay.txt"
    source.write_text("teh quik broWn fox", encoding="utf-8")

    corrector = FakeCorrector(CorrectionOutcome("the quick brown fox"))

    rc = (
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=_dependencies(tmp_path, corrector),
        )
        .run()
        .exit_code
    )

    assert rc == 0
    docx_file = cfg.output_dir / "essay.docx"
    assert docx_file.is_file()
    # Opening confirms it is a structurally valid .docx, not just bytes on disk.
    assert Document(str(docx_file)) is not None


# ── automatic evaluation ─────────────────────────────────────────────────────


@pytest.mark.criterion("Automatic_Content_Evaluation_Run_Reviews_After_Proofreading")
def test_evaluation_stage_runs_and_persists(tmp_path: Path) -> None:
    """
    Given  correction and evaluation enabled for a batch run
    When   RunBatch.run() processes a TXT file
    Then   the evaluator is invoked with the corrected text and the result is cached
    """
    cfg = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider="openai",
        evaluation_enabled=True,
        evaluate_provider="openai",
        docx_enabled=False,
    )
    source = cfg.input_dir / "graded.txt"
    source.write_text("student answer", encoding="utf-8")

    corrector = FakeCorrector(CorrectionOutcome("corrected answer"))
    evaluator = MagicMock()
    evaluator.evaluate.return_value = EvaluationOutcome("Grade: A. Well done.")

    rc = (
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=_dependencies(tmp_path, corrector, evaluator=evaluator),
        )
        .run()
        .exit_code
    )

    assert rc == 0
    assert evaluator.evaluate.call_args.args[0] == "corrected answer"
    state = _state_for(cfg, source)
    assert state is not None
    assert state.evaluation_done is True
    assert state.evaluation_text == "Grade: A. Well done."


# ── anonymization ────────────────────────────────────────────────────────────


@pytest.mark.criterion("AI_Proofreading_Correction_Same_With_Names_Hidden")
@pytest.mark.criterion("PII_Anonymization_Before_Correction_Real_Values_Come_Back")
def test_anonymizer_runs_before_correction_and_restores(tmp_path: Path) -> None:
    """
    Given  correction + anonymization enabled
    When   RunBatch.run() processes a TXT file
    Then   the text is anonymized before correction and the PII is restored afterwards
    """
    cfg = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider="openai",
        anonymization_enabled=True,
        docx_enabled=False,
    )
    source = cfg.input_dir / "letter.txt"
    source.write_text("Dear Alice", encoding="utf-8")

    anonymizer = MagicMock()
    anonymizer.anonymize.return_value = ("Dear <NAME_0>", {"<NAME_0>": "Alice"})
    anonymizer.restore.return_value = "Dear Alice (corrected)"
    corrector = FakeCorrector(CorrectionOutcome("Dear <NAME_0> (corrected)"))

    with (
        patch(
            "teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer",
            return_value=anonymizer,
        ),
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=_dependencies(tmp_path, corrector, anonymizer=app_anonymizer()),
            )
            .run()
            .exit_code
        )

    assert rc == 0
    # Correction must see the anonymized text, not the raw PII.
    assert corrector.texts == ["Dear <NAME_0>"]
    anonymizer.restore.assert_called_once()
    state = _state_for(cfg, source)
    assert state is not None
    assert state.answer_text == "Dear Alice (corrected)"


# ── resume / freshness ───────────────────────────────────────────────────────


@pytest.mark.criterion("Config_Aware_Cache_Reuse_Unchanged_Run_Asks_Nothing_Again")
def test_second_run_reuses_cached_correction(tmp_path: Path) -> None:
    """
    Given  a file already corrected and cached by a first run
    When   RunBatch.run() runs again with identical config
    Then   the correction LLM is not invoked again (cached output is reused)
    """
    cfg = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider="openai",
        docx_enabled=False,
    )
    source = cfg.input_dir / "doc.txt"
    source.write_text("original text", encoding="utf-8")

    corrector = FakeCorrector(CorrectionOutcome("corrected text"))

    assert (
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=_dependencies(tmp_path, corrector),
        )
        .run()
        .exit_code
        == 0
    )
    assert len(corrector.requests) == 1
    # Second run with unchanged config should hit the cache.
    assert (
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=_dependencies(tmp_path, corrector),
        )
        .run()
        .exit_code
        == 0
    )
    assert len(corrector.requests) == 1


@pytest.mark.criterion("Config_Aware_Cache_Reuse_Proofreading_Settings_Keep_The_Reading")
def test_changed_correction_config_recomputes(tmp_path: Path) -> None:
    """
    Given  a file corrected and cached with one set of notes for the AI
    When   RunBatch.run() runs again with different notes
    Then   the correction stage is re-executed (cache is stale)
    """
    source_text = "original text"
    corrector = FakeCorrector(CorrectionOutcome("corrected text"))

    cfg1 = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider="openai",
        correction_notes="Fix spelling.",
        docx_enabled=False,
    )
    source = cfg1.input_dir / "doc.txt"
    source.write_text(source_text, encoding="utf-8")

    assert (
        RunBatch(
            cfg1,
            FileDiscovery().collect_input_files(cfg1),
            dependencies=_dependencies(tmp_path, corrector),
        )
        .run()
        .exit_code
        == 0
    )
    assert len(corrector.requests) == 1

    # Same input/output dirs, different notes → stale correction stage.
    cfg2 = make_config(
        tmp_path,
        input_dir=cfg1.input_dir,
        output_dir=cfg1.output_dir,
        correction_enabled=True,
        correction_provider="openai",
        correction_notes="Rewrite formally.",
        docx_enabled=False,
    )
    assert (
        RunBatch(
            cfg2,
            FileDiscovery().collect_input_files(cfg2),
            dependencies=_dependencies(tmp_path, corrector),
        )
        .run()
        .exit_code
        == 0
    )
    assert len(corrector.requests) == 2


# ── multi-page PDF OCR (the real built-in reader) ────────────────────────────


@pytest.mark.needs_reader_models
@skip_no_reader_models
@pytest.mark.criterion("Batch_OCR_Processing_Pages_Of_A_Pdf_Become_One_Text")
def test_multipage_pdf_ocr_concatenates_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a two-page PDF with legible text on each page
    When   RunBatch.run() processes it with the built-in reader and its real models
    Then   it succeeds and the cached raw text is labelled per page and holds the words
    """

    monkeypatch.setenv(MODELS_DIR_ENV, str(reader_store(tmp_path).root()))
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

    in_dir = tmp_path / "input"
    in_dir.mkdir()
    pages = []
    for words in ("Hello World", "Second Page"):
        img = Image.new("RGB", (600, 200), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default(size=48)
        draw.text((40, 80), words, fill=(0, 0, 0), font=font)
        pages.append(img)
    pdf_path = in_dir / "scan.pdf"
    pages[0].save(str(pdf_path), "PDF", save_all=True, append_images=pages[1:])

    cfg = make_config(
        tmp_path,
        input_dir=in_dir,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
    )
    rc = (
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path),
        )
        .run()
        .exit_code
    )

    assert rc == 0
    state = _state_for(cfg, pdf_path)
    assert state is not None
    assert "Page 1:" in state.reading
    assert "Page 2:" in state.reading
    assert "Hello World" in state.reading
    assert "Second Page" in state.reading


# ── corrupt inputs ────────────────────────────────────────────────────────────


def test_pipeline_reports_nonzero_exit_when_all_inputs_corrupt(tmp_path: Path) -> None:
    """
    Given  an input directory containing only a PNG file with corrupt/empty content
    When   RunBatch.run() is called with a mocked OCR engine that raises on every image
    Then   the pipeline returns a non-zero exit code
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    corrupt_png = cfg.input_dir / "corrupt.png"
    corrupt_png.write_bytes(b"not a valid png")

    mock_ocr = MagicMock()
    mock_ocr.process_image.side_effect = OCRError(detail("corrupt image data"))

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_ocr,
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert rc != 0


# ── the stored review of a text with names hidden, in pieces ─────────────────


class _ScriptedReviewCorrector(Corrector):
    """A corrector that answers with a review built from the diff of what it was sent."""

    def __init__(self, budget: int) -> None:
        self._budget = budget
        self.sent: list[str] = []

    def max_text_chars(self, language: str, *, text_format: str = "plain") -> int:
        del language, text_format
        return self._budget

    def correct(
        self, reading: str, language: str, *, text_format: str = "plain"
    ) -> CorrectionOutcome:
        del language, text_format
        self.sent.append(reading)
        corrected = reading.replace("have", "has")
        return CorrectionOutcome(text=corrected, review=_review_of(reading, corrected))


def _review_of(raw: str, corrected: str) -> CorrectionReview:
    """Return a review whose edits are the hunks of *raw* → *corrected*, each explained."""
    return CorrectionReview(
        edits=tuple(
            EditNote(
                id=index,
                parts=(EditPart(hunk.raw_start, hunk.raw_end, hunk.original, hunk.corrected),),
                sentences=(),
                category="grammar",
                explanation="Third person singular.",
            )
            for index, hunk in enumerate(word_diff(raw, corrected), start=1)
        )
    )


@pytest.mark.criterion("AI_Proofreading_Correction_Long_Text_Is_Joined")
@pytest.mark.criterion("AI_Proofreading_Correction_Same_With_Names_Hidden")
def test_a_text_with_names_hidden_in_pieces_stores_a_review_that_fits(tmp_path: Path) -> None:
    """
    Given  a text with two names, hiding on, and a corrector that takes three pieces
    When   RunBatch.run() completes
    Then   the stored review quotes the words at its offsets in the plain stored text
    """
    cfg = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider="openai",
        anonymization_enabled=True,
        docx_enabled=False,
    )
    source = cfg.input_dir / "letter.txt"
    source.write_text(
        "Dear Alice, she have a dog.\nBob have a cat too.\nAlice have a bird as well.\n",
        encoding="utf-8",
    )
    mapping = {"[PERSON_1]": "Alice", "[PERSON_2]": "Bob"}
    anonymizer = MagicMock()
    anonymizer.anonymize.side_effect = lambda text: (
        text.replace("Alice", "[PERSON_1]").replace("Bob", "[PERSON_2]"),
        mapping,
    )
    anonymizer.restore.side_effect = lambda text, table: restore(text, table)
    corrector = ChunkingCorrector(_ScriptedReviewCorrector(budget=40))

    with (
        patch(
            "teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer",
            return_value=anonymizer,
        ),
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=_dependencies(tmp_path, corrector, anonymizer=app_anonymizer()),
            )
            .run()
            .exit_code
        )

    assert rc == 0
    assert len(corrector.inner.sent) == 3
    state = _state_for(cfg, source)
    assert state is not None
    assert state.answer_review is not None
    review = CorrectionReview.from_dict(state.answer_review)
    assert review is not None
    assert fits(review, Text.parse(state.reading, normalize_text_format(state.text_format)).plain)
    assert [note.original for note in review.edits] == ["have", "have", "have"]


# ── what name removal hides, with the app's own anonymizer ───────────────────

#: One value of each kind the app promises to hide; the name stands twice.
_PERSONAL = {
    "PERSON": "Anna Berg",
    "EMAIL": "anna.berg@example.org",
    "PHONE": "0151 23456789",
    "IBAN": "DE89370400440532013000",
    "STREET": "Hauptstraße 12",
    "DATE": "03.05.2009",
}
_LETTER = (
    "Anna Berg wohnt in der Hauptstraße 12 und ist am 03.05.2009 geboren.\n"
    "Mail: anna.berg@example.org, Telefon 0151 23456789.\n"
    "IBAN DE89370400440532013000\n"
    "Gruß, Anna Berg"
)


def _spacy_knowing(**names_by_model: tuple[str, ...]) -> SimpleNamespace:
    """Return a spaCy whose models find exactly the names listed for them.

    A model is loaded from its folder (``.../<model>/<revision>``), which names the model.
    ``any`` holds the names every other model finds.
    """

    def load(folder: Path):
        names = names_by_model.get(folder.parent.name, names_by_model.get("any", ()))

        def nlp(text: str):
            entities = [
                SimpleNamespace(label_="PER", start_char=at, end_char=at + len(name), text=name)
                for name in names
                for at in [text.find(name)]
                if at >= 0
            ]
            return SimpleNamespace(ents=entities)

        return nlp

    return SimpleNamespace(load=load, prefer_gpu=lambda: False)


def _installed_name_models(folder: Path) -> None:
    """Put every name-detection model in *folder* as installed, for a test that fakes spaCy."""
    from teachers_teammate.domain.local_models import MODEL_MARKER, model_folder  # noqa: PLC0415
    from teachers_teammate.domain.name_models import NAME_MODELS  # noqa: PLC0415

    for model in NAME_MODELS.values():
        target = folder / model_folder(model)
        target.mkdir(parents=True, exist_ok=True)
        (target / "meta.json").write_text(f'{{"name": "{model.repo}"}}\n', encoding="utf-8")
        (target / MODEL_MARKER).write_text(model.revision, encoding="utf-8")


def _run_hiding_names(
    tmp_path: Path, text: str, spacy: SimpleNamespace, **settings: object
) -> tuple[Any, Path, FakeCorrector, MagicMock]:
    """Run *text* with name removal, proofreading and review; both steps answer what they got.

    The name models are folders this test writes, and spaCy is the stand-in that reads them.
    """
    cfg = make_config(
        tmp_path,
        language="German",
        correction_enabled=True,
        correction_provider="openai",
        evaluation_enabled=True,
        evaluate_provider="openai",
        anonymization_enabled=True,
        **settings,
    )
    source = cfg.input_dir / "letter.txt"
    source.write_text(text, encoding="utf-8")
    corrector = FakeCorrector(lambda request: CorrectionOutcome(request.text))
    evaluator = MagicMock(spec=Evaluator)
    evaluator.evaluate.side_effect = lambda sent, *_a, **_k: EvaluationOutcome(f"Read: {sent}")

    models_dir = tmp_path / "name_models"
    _installed_name_models(models_dir)
    env = {MODELS_DIR_ENV: str(models_dir)}
    with patch.dict("sys.modules", {"spacy": spacy}), patch.dict(os.environ, env):
        summary = RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=_dependencies(
                tmp_path, corrector, evaluator=evaluator, anonymizer=app_anonymizer()
            ),
        ).run()

    assert summary.exit_code == 0
    return cfg, source, corrector, evaluator


@pytest.mark.criterion("PII_Anonymization_Before_Correction_Stand_Ins_Before_Anything_Is_Sent")
@pytest.mark.criterion("AI_Proofreading_Correction_Same_With_Names_Hidden")
def test_every_kind_of_personal_information_is_hidden_from_both_steps(tmp_path: Path) -> None:
    """
    Given  a letter holding a name, an e-mail address, a phone number, an IBAN, a street address
           and a date, with name removal, proofreading and content review on
    When   the run processes it
    Then   both steps are sent numbered stand-ins and none of the values
    """
    _cfg, _source, corrector, evaluator = _run_hiding_names(
        tmp_path, _LETTER, _spacy_knowing(any=("Anna Berg",))
    )

    [proofread] = corrector.texts
    reviewed = evaluator.evaluate.call_args.args[0]
    for sent in (proofread, reviewed):
        for kind, value in _PERSONAL.items():
            assert value not in sent, kind
            assert f"[{kind}_1]" in sent


@pytest.mark.criterion("PII_Anonymization_Before_Correction_Real_Values_Come_Back")
def test_the_same_value_gets_one_stand_in_and_the_outputs_hold_the_originals(
    tmp_path: Path,
) -> None:
    """
    Given  a letter that names one person twice, with Word and text files switched on
    When   the run proofreads and reviews it with names removed
    Then   both mentions are sent as the same stand-in, and the stored texts, the Word file and
           the text file hold the real values again
    """
    cfg, source, corrector, _evaluator = _run_hiding_names(
        tmp_path,
        _LETTER,
        _spacy_knowing(any=("Anna Berg",)),
        docx_enabled=True,
        text_enabled=True,
    )

    assert corrector.texts[0].count("[PERSON_1]") == 2
    assert "[PERSON_2]" not in corrector.texts[0]
    state = _state_for(cfg, source)
    assert state is not None
    docx_text = "\n".join(
        cell.text
        for table in Document(str(cfg.output_dir / "letter.docx")).tables
        for row in table.rows
        for cell in row.cells
    )
    written = (cfg.output_dir / "letter.txt").read_text(encoding="utf-8")
    for text in (state.answer_text, state.evaluation_text, docx_text, written):
        assert "Anna Berg" in text
        assert "[PERSON_1]" not in text


@pytest.mark.criterion("PII_Anonymization_Before_Correction_Always_And_Never_Hidden")
def test_the_teachers_hide_and_keep_lists_decide_what_is_sent(tmp_path: Path) -> None:
    """
    Given  a word on Always hidden, a detected name on Never hidden and a word on both lists
    When   the run proofreads a text holding all three
    Then   the first is sent as a stand-in, and the other two as written
    """
    _cfg, _source, corrector, _evaluator = _run_hiding_names(
        tmp_path,
        "Anna Berg liest Goethe in Mondschein bei Frau Winter.",
        _spacy_knowing(any=("Anna Berg", "Goethe")),
        anonymizer_hide=("Mondschein", "Winter"),
        anonymizer_keep=("Goethe", "Winter"),
    )

    [sent] = corrector.texts
    assert "Mondschein" not in sent
    assert "Anna Berg" not in sent
    assert "Goethe" in sent
    assert "Winter" in sent


@pytest.mark.criterion("Language_Model_Download_Second_Model_Finds_More")
def test_a_second_name_model_hides_what_the_first_one_misses(tmp_path: Path) -> None:
    """
    Given  a first name model that finds one name only, and a second model chosen beside it
    When   the run proofreads a text with two names
    Then   both are sent as stand-ins
    """
    spacy = _spacy_knowing(de_core_news_sm=("Anna Berg",), xx_ent_wiki_sm=("Thabo Nkosi",))

    _cfg, _source, corrector, _evaluator = _run_hiding_names(
        tmp_path,
        "Anna Berg schreibt an Thabo Nkosi.",
        spacy,
        anonymizer_primary_model="de_core_news_sm",
        anonymizer_secondary_model="xx_ent_wiki_sm",
    )

    assert corrector.texts == ["[PERSON_1] schreibt an [PERSON_2]."]


@pytest.mark.criterion("Delete_Stored_Results_Next_Run_Reads_Again")
def test_after_deleting_the_stored_results_a_run_does_the_work_again(tmp_path: Path) -> None:
    """
    Given  a scan a run has read and proofread
    When   the stored results are deleted and the run is repeated
    Then   the page is read again and the text proofread again
    """
    cfg = make_config(tmp_path, correction_enabled=True, docx_enabled=False)
    Image.new("RGB", (40, 40), "white").save(cfg.input_dir / "scan.png")
    reader = FakePageReader(("a page of text",))
    corrector = FakeCorrector(CorrectionOutcome("a page of Text"))

    def run() -> None:
        dependencies = _dependencies(tmp_path, corrector, page_reader=reader)
        files = FileDiscovery().collect_input_files(cfg)
        assert RunBatch(cfg, files, dependencies=dependencies).run().exit_code == 0

    run()
    run()
    assert (len(reader.calls), len(corrector.texts)) == (1, 1)

    build_app_services().stored.delete()
    run()

    assert (len(reader.calls), len(corrector.texts)) == (2, 2)


@pytest.mark.criterion("Stop_A_Run_Online_Request_Finishes_First")
def test_stop_now_lets_an_online_request_finish_and_keeps_its_answer(tmp_path: Path) -> None:
    """
    Given  proofreading and content review at an online service, over two documents
    When   Stop now is pressed while the first proofreading request is under way
    Then   that request's answer is kept, and neither the review nor the next document is asked
    """
    cfg = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider="openai",
        evaluation_enabled=True,
        evaluate_provider="openai",
        docx_enabled=False,
    )
    first = cfg.input_dir / "a.txt"
    first.write_text("first text", encoding="utf-8")
    (cfg.input_dir / "b.txt").write_text("second text", encoding="utf-8")
    stop_now = threading.Event()

    def pressed_during_the_request(_request) -> CorrectionOutcome:
        stop_now.set()
        return CorrectionOutcome("first Text")

    corrector = FakeCorrector(pressed_during_the_request)
    evaluator = MagicMock(spec=Evaluator)

    summary = RunBatch(
        cfg,
        FileDiscovery().collect_input_files(cfg),
        stop_event=stop_now,
        dependencies=_dependencies(tmp_path, corrector, evaluator=evaluator),
    ).run()

    assert corrector.texts == ["first text"]
    evaluator.evaluate.assert_not_called()
    assert summary.exit_code == 0
    state = _state_for(cfg, first)
    assert state is not None
    assert state.answer_text == "first Text"


# ── what a second run does again ─────────────────────────────────────────────


def _read_and_proofread(
    tmp_path: Path, reader: FakePageReader, corrector: FakeCorrector, **settings: object
) -> None:
    cfg = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider="openai",
        docx_enabled=False,
        **settings,
    )
    summary = RunBatch(
        cfg,
        FileDiscovery().collect_input_files(cfg),
        dependencies=_dependencies(tmp_path, corrector, page_reader=reader),
    ).run()
    assert summary.exit_code == 0


@pytest.mark.criterion("Config_Aware_Cache_Reuse_Proofreading_Settings_Keep_The_Reading")
def test_other_proofreading_notes_do_not_read_the_scan_again(tmp_path: Path) -> None:
    """
    Given  a scan read and proofread
    When   it runs again with other notes for the proofreading
    Then   the page is not read again, and the stored text is proofread once more
    """
    Image.new("RGB", (40, 40), "white").save(make_config(tmp_path).input_dir / "scan.png")
    reader = FakePageReader(("Ich war im Zoo.",))
    corrector = FakeCorrector(CorrectionOutcome("Ich war im Zoo."))

    _read_and_proofread(tmp_path, reader, corrector, correction_notes="Fix spelling.")
    _read_and_proofread(tmp_path, reader, corrector, correction_notes="Rewrite formally.")

    assert len(reader.calls) == 1
    assert [request.text for request in corrector.requests] == ["Ich war im Zoo."] * 2


@pytest.mark.criterion("Config_Aware_Cache_Reuse_Changed_File_Is_Read_Again")
def test_a_replaced_scan_is_read_again(tmp_path: Path) -> None:
    """
    Given  a scan read and proofread
    When   another picture is saved under its name and the run starts again
    Then   the page is read again, and the new text is proofread
    """
    source = make_config(tmp_path).input_dir / "scan.png"
    Image.new("RGB", (40, 40), "white").save(source)
    reader = FakePageReader(("Erste Fassung.", "Zweite Fassung."))
    corrector = FakeCorrector(lambda request: CorrectionOutcome(request.text))

    _read_and_proofread(tmp_path, reader, corrector)
    Image.new("RGB", (40, 40), "black").save(source)
    _read_and_proofread(tmp_path, reader, corrector)

    assert len(reader.calls) == 2
    assert [request.text for request in corrector.requests] == [
        "Erste Fassung.",
        "Zweite Fassung.",
    ]


@pytest.mark.criterion("Manual_Evaluation_On_Demand_Right_Click_Reviews_Those_Only")
@pytest.mark.criterion("Manual_Evaluation_On_Demand_Pages_Are_Not_Read_Again")
@pytest.mark.criterion("Manual_Evaluation_On_Demand_Report_Stays_Under_Content")
def test_a_review_asked_for_one_document_only_reviews_its_corrected_text(tmp_path: Path) -> None:
    """
    Given  two scans read and proofread
    When   the content review is asked for one of them, and the app starts again
    Then   no page is read or proofread again, only that document's corrected text is reviewed,
           and the Check tab of a new app shows the report
    """
    cfg = make_config(
        tmp_path, correction_enabled=True, correction_provider="openai", docx_enabled=False
    )
    first, second = cfg.input_dir / "a.png", cfg.input_dir / "b.png"
    Image.new("RGB", (40, 40), "white").save(first)
    Image.new("RGB", (40, 40), "black").save(second)
    reader = FakePageReader(("eins", "zwei"))
    corrector = FakeCorrector(lambda request: CorrectionOutcome(f"{request.text}!"))
    evaluator = MagicMock(spec=Evaluator)
    evaluator.evaluate.return_value = EvaluationOutcome("Gut lesbar.")

    def run(config, files):
        dependencies = _dependencies(tmp_path, corrector, evaluator=evaluator, page_reader=reader)
        assert RunBatch(config, files, dependencies=dependencies).run().exit_code == 0

    run(cfg, [first, second])
    asked = with_settings(cfg, evaluate_provider="openai")
    by_hand = build_app_services().run_checks.config_for_stage_run(asked, "evaluation")
    run(by_hand, [second])

    assert (len(reader.calls), len(corrector.requests)) == (2, 2)
    assert [call.args[0] for call in evaluator.evaluate.call_args_list] == ["zwei!"]
    documents = build_app_services().documents
    assert documents.check_document(by_hand, second).content_review == "Gut lesbar."
    assert documents.check_document(by_hand, first).content_review == ""


@pytest.mark.criterion("DOCX_Report_Export_Table_And_Comments_Layout")
@pytest.mark.parametrize("layout", ["table", "comments"])
def test_the_word_file_of_a_run_has_the_chosen_layout(tmp_path: Path, layout: str) -> None:
    """
    Given  a run that writes Word files in one of the two layouts
    When   a text is proofread with one change
    Then   the table layout has three columns holding both texts, and the comments layout
           carries the change as a comment
    """
    cfg = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider="openai",
        docx_enabled=True,
        docx_format=layout,
    )
    (cfg.input_dir / "essay.txt").write_text("Der Hund habe gebellt.", encoding="utf-8")
    corrector = FakeCorrector(CorrectionOutcome("Der Hund hat gebellt."))

    summary = RunBatch(
        cfg,
        FileDiscovery().collect_input_files(cfg),
        dependencies=_dependencies(tmp_path, corrector),
    ).run()

    assert summary.exit_code == 0
    written = Document(str(cfg.output_dir / "essay.docx"))
    with zipfile.ZipFile(cfg.output_dir / "essay.docx") as parts:
        commented = any("comments" in name for name in parts.namelist())
    if layout == "table":
        table = written.tables[0]
        assert len(table.columns) == 3
        cells = " ".join(cell.text for row in table.rows for cell in row.cells)
        assert "habe" in cells and "hat" in cells
        assert not commented
    else:
        assert commented


_PRINTED = "Beschreibe dein schönstes Ferienerlebnis in mindestens fünf Sätzen."
_ANSWERS = (
    "Ich war am Meer und habe eine Muschel gefunden.",
    "Wir sind mit dem Zug in die Berge gefahren.",
    "Meine Oma hat mit mir einen Kuchen gebacken.",
)


@pytest.mark.criterion("Leave_The_Printed_Text_Alone_Grey_And_Italic_In_Word")
@pytest.mark.criterion("Leave_The_Printed_Text_Alone_Can_Be_Switched_Off")
@pytest.mark.parametrize("left_alone", [True, False])
def test_a_run_leaves_the_printed_text_of_a_worksheet_alone_unless_switched_off(
    tmp_path: Path, left_alone: bool
) -> None:
    """
    Given  three copies of one worksheet, each with its own answer
    When   the run proofreads them and writes Word files, with the switch on and off
    Then   switched on, the printed line is not sent and stands grey and italic in the Word file;
           switched off, it is proofread like the rest
    """
    cfg = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider="openai",
        docx_enabled=True,
        skip_task_text=left_alone,
    )
    for number, answer in enumerate(_ANSWERS):
        (cfg.input_dir / f"sheet{number}.txt").write_text(
            f"{_PRINTED}\n{answer}\n", encoding="utf-8"
        )
    corrector = FakeCorrector(lambda request: CorrectionOutcome(request.text))
    marker = TaskTextService(
        state_store_factory=lambda config: StateRepository(
            resolve_artifact_dir(config.output_dir) / "state"
        ),
        work=teacher_work_store(),
    )

    summary = RunBatch(
        cfg,
        FileDiscovery().collect_input_files(cfg),
        dependencies=_dependencies(tmp_path, corrector, task_text=marker),
    ).run()

    assert summary.exit_code == 0
    assert any(_PRINTED in request.text for request in corrector.requests) is not left_alone
    written = Document(str(cfg.output_dir / "sheet0.docx"))
    printed = [
        run
        for table in written.tables
        for row in table.rows
        for cell in row.cells
        for paragraph in cell.paragraphs
        for run in paragraph.runs
        if _PRINTED in run.text
    ]
    assert printed
    assert any(run.italic for run in printed) is left_alone
