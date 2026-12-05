"""Steps ② and ③ replayed on the step-① answers of a stored run (``evaluate replay``).

The pieces of a stored corrected text, the exchange that takes step ① from the store, the checks
that refuse a source, and the command line end to end against the fake Ollama server.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from teachers_teammate.domain.correction_prompts import EXPLAIN_SYSTEM
from teachers_teammate.domain.request_profile import RequestProfile
from teachers_teammate.domain.text_chunks import Chunk
from teachers_teammate.application.engines import ProofreadContext, TextFirstExchange
from teachers_teammate.messages import detail
from tests.fakes.fake_ollama import FakeOllama, ProofreadingAnswers
from tests.fakes.fake_port import FakePort, answer
from tools import evaluate
from tools.evaluation.core import axes, protocol_table
from tools.evaluation.core.hashing import sha256_text
from tools.evaluation.core.manifest import Manifest, ManifestItem
from tools.evaluation.core.modes import Exchange, Step
from tools.evaluation.core.records import (
    Answer,
    Environment,
    Input,
    Protocol,
    RunFile,
    RunHeader,
    RunSettings,
    Session,
    TestRecord,
    key_sha256,
    question_sha256,
)
from tools.evaluation.run import replay
from tools.evaluation.store import layout, reader, writer
from teachers_teammate.infrastructure.ocr_formats import OcrOutputPostprocessor

NOTATION = OcrOutputPostprocessor()
"""The notation reader a run reads a model's answer with."""

SOURCE = "Ein Hund lauft.\n\nEr bellt laut."
CORRECTED = "Ein Hund läuft.\n\nEr bellt sehr laut."
CHUNKS = (Chunk("Ein Hund lauft.", "\n\n"), Chunk("Er bellt laut."))
MODEL = "gemma4:e4b"
TESTSET = "gec-2026-12"
MACHINE = "box"
DIGEST = "sha256:" + "a" * 64


def _record() -> TestRecord:
    """Return the one text every source here answers."""
    return TestRecord(id="de-01", language="de", source=SOURCE, reference=CORRECTED)


def _answer(record: TestRecord, **fields) -> Answer:
    """Return step ①'s stored answer of *record*: the corrected text unless *fields* say more."""
    stored = Answer(text="de/de-01", text_sha256=record.text_sha256, output=CORRECTED)
    return replace(stored, **fields)


def _header(record: TestRecord, **protocol) -> RunHeader:
    """Return the header of a correct-only run of *record*, repeat 2, with *protocol* applied."""
    asked = Protocol(
        model=MODEL,
        model_digest=DIGEST,
        steps=(Step.CORRECT,),
        temperature=0.4,
        fingerprint=protocol_table.fingerprints_of(protocol_table.current_version())[0],
    )
    return RunHeader(
        input=Input(
            testset=TESTSET,
            question_sha256=question_sha256([record]),
            texts=1,
            languages=("de",),
        ),
        protocol=replace(asked, **protocol),
        run=RunSettings(seed=20261110, repeat=2),
        environment=Environment(machine=MACHINE, ollama_version="0.40.16"),
    )


def _source(record: TestRecord, *answers: Answer, **protocol) -> replay.ReplaySource:
    """Return a stored run of *record* as a replay's source."""
    run = RunFile(header=_header(record, **protocol), answers=answers or (_answer(record),))
    return replay.ReplaySource(path=Path("source.run.jsonl"), run=run)


def _notes(*ids: int) -> str:
    """Return a step-② answer that explains the edits *ids*."""
    return json.dumps(
        {
            "edits": [
                {"id": number, "category": "spelling", "explanation": "Umlaut."} for number in ids
            ]
        }
    )


# ── the pieces of a stored corrected text ─────────────────────────────────────


def test_the_corrected_text_is_cut_where_the_app_cuts_its_source() -> None:
    """Given  a source the app sends in two pieces and its corrected text, with an edit in each
    When   the corrected text is cut where the pieces cut the source
    Then   each piece is the correction of its own piece, without the layout between them
    """
    pieces = replay.corrected_pieces(SOURCE, CORRECTED, CHUNKS)

    assert pieces == ("Ein Hund läuft.", "Er bellt sehr laut.")


def test_a_word_put_in_front_of_a_piece_belongs_to_that_piece() -> None:
    """Given  a corrected text that only put a word in front of the second piece
    When   it is cut where the pieces cut the source
    Then   the word starts the second piece, and the first piece ends where it did
    """
    pieces = replay.corrected_pieces(SOURCE, "Ein Hund lauft.\n\nUnd Er bellt laut.", CHUNKS)

    assert pieces == ("Ein Hund lauft.", "Und Er bellt laut.")


def test_a_word_between_two_pieces_is_refused() -> None:
    """Given  a corrected text that joined the two pieces into one sentence
    When   it is cut where the pieces cut the source
    Then   it is refused, because no cut gives each piece its own correction
    """
    with pytest.raises(ValueError, match="between two pieces"):
        replay.corrected_pieces(SOURCE, "Ein Hund läuft und er bellt laut.", CHUNKS)


# ── the exchange that takes step ① from the store ─────────────────────────────


def test_a_stored_text_is_reviewed_by_steps_two_and_three_alone() -> None:
    """Given  a stored step-① text with one edit, and a model that explains it and finds nothing
    When   the replay exchange proofreads the source
    Then   only steps ② and ③ are sent, and the text is the stored one with its edit explained
    """
    port = FakePort(answer(_notes(1)), answer(json.dumps({"unclear": []})))
    stored = {"Ein Hund lauft.": replay.Stored(corrected="Ein Hund läuft.")}
    exchange = replay.ReplayExchange(TextFirstExchange(port, notation=NOTATION), stored)

    result = exchange.proofread(
        "Ein Hund lauft.", ProofreadContext(language="German", text_format="plain")
    )

    assert [request.step for request in port.requests] == ["explain", "unclear"]
    assert result.text == "Ein Hund läuft."
    assert result.review is not None
    assert [note.explanation for note in result.review.edits] == ["Umlaut."]


def test_a_text_whose_step_one_failed_stays_failed_and_sends_nothing() -> None:
    """Given  a stored answer whose step ① failed, with the warning the teacher got
    When   the replay exchange proofreads its source
    Then   it fails with that warning and sends no request
    """
    port = FakePort()
    stored = {SOURCE: replay.Stored(failed=True, warning="The model dropped part of the text.")}
    exchange = replay.ReplayExchange(TextFirstExchange(port, notation=NOTATION), stored)

    result = exchange.proofread(SOURCE, ProofreadContext(language="German", text_format="plain"))

    assert result.failed
    assert result.warnings == (detail("The model dropped part of the text."),)
    assert port.requests == []


def test_step_three_runs_only_when_asked_and_allowed() -> None:
    """Given  a profile with the unclear check on, and one with it off
    When   a replay asks for step ② alone, or for both steps
    Then   step ③ runs only when it is asked for and the profile allows it
    """
    on, off = RequestProfile(unclear_check=True), RequestProfile(unclear_check=False)

    assert not replay.replay_profile(on, (Step.EXPLAIN,)).unclear_check
    assert replay.replay_profile(on, replay.REPLAY_STEPS).unclear_check
    assert not replay.replay_profile(off, replay.REPLAY_STEPS).unclear_check


# ── the sources a replay refuses ──────────────────────────────────────────────


@pytest.mark.parametrize(
    ("protocol", "answers", "said"),
    [
        ({"exchange": Exchange.ONE_REQUEST_TEXT, "steps": ()}, None, "text-first"),
        ({"replay": "a" * 64}, None, "itself a replay"),
        ({}, (), "finish the run"),
    ],
)
def test_a_source_without_its_own_step_one_answers_is_refused(
    protocol: dict, answers: tuple | None, said: str
) -> None:
    """Given  a one-request run, a replay, or a run that did not answer every text
    When   it is checked as the source of a replay
    Then   it is refused, saying why
    """
    record = _record()
    run = RunFile(
        header=_header(record, **protocol),
        answers=(_answer(record),) if answers is None else answers,
    )

    problem = replay.source_problem(replay.ReplaySource(path=Path("s.run.jsonl"), run=run))

    assert problem is not None and said in problem


def test_a_correct_only_run_can_be_replayed() -> None:
    """Given  a complete correct-only run of the text-first exchange
    When   it is checked as the source of a replay
    Then   nothing is in the way
    """
    assert replay.source_problem(_source(_record())) is None


def test_another_digest_on_the_server_is_named() -> None:
    """Given  a source made with one digest and a replay whose server holds another
    When   the two requests are compared
    Then   the digest is named, because the replay would ask other weights
    """
    record = _record()

    problem = replay.request_mismatch(
        _header(record), _header(record, model_digest="sha256:" + "b" * 64)
    )

    assert problem is not None and "model_digest" in problem


@pytest.mark.parametrize(
    ("stored", "said"),
    [
        ({"text_sha256": "f" * 64}, "another text"),
        ({"text": "de/de-02"}, "no answer"),
    ],
)
def test_a_stored_answer_that_does_not_fit_its_text_is_refused(stored: dict, said: str) -> None:
    """Given  a source whose answer is of another text, or names another text
    When   its table of step-① answers is built
    Then   it is refused, naming the text
    """
    record = _record()
    source = _source(record, _answer(record, **stored))

    problem = replay.check_source(
        source, [record], profile=RequestProfile(), steps=replay.REPLAY_STEPS, num_ctx=8192
    )

    assert problem is not None and "de/de-01" in problem and said in problem


# ── the command line, against the fake server ─────────────────────────────────


def _store(root: Path, record: TestRecord, source: RunFile) -> Path:
    """Write the test set, a card machine and *source* into a store at *root*; return its path."""
    manifest = Manifest(
        testset=TESTSET,
        built="2026-11-14T23:22:00+00:00",
        selection_seed=20261109,
        builder_revision="ffa440f",
        question_sha256=question_sha256([record]),
        key_sha256=key_sha256([record]),
        items=(
            ManifestItem(
                id=record.id,
                language=record.language,
                kind=record.kind,
                corpus="",
                band="page",
                pointer={},
                source={"sha256": sha256_text(record.source), "words": 1, "chars": 1},
                reference={"sha256": "0" * 64},
            ),
        ),
    )
    writer.write_testset(root, TESTSET, (record,), manifest)
    machine = {
        "format": 1,
        "id": MACHINE,
        "gpu": {"vendor": "amd", "name": "AMD Radeon", "vram_mb": 16304},
        "cpu": "Intel Core i5",
        "ram_gib": 31,
        "os": "Ubuntu 24",
        "accelerator_stack": "ROCm",
    }
    (root / "machines").mkdir(parents=True, exist_ok=True)
    (root / "machines" / f"{MACHINE}.json").write_text(json.dumps(machine), encoding="utf-8")
    path = layout.run_path(root, "source.run.jsonl")
    writer.write_run(path, source)
    return path


def _replay(store: Path, source: Path, url: str, *more: str) -> int:
    """Run ``evaluate replay`` of *source* into *store* against the server at *url*."""
    return evaluate.main(
        [
            "replay",
            "--store",
            str(store),
            "--run",
            str(source),
            "--machine",
            MACHINE,
            "--ollama-url",
            url,
            "--progress",
            "off",
            *more,
        ]
    )


def test_a_replay_writes_the_stored_corrections_with_a_new_review(tmp_path: Path) -> None:
    """Given  a correct-only run of one text, and a server that holds the same model
    When   steps ② and ③ are replayed on it
    Then   a file of its own holds the stored text with every edit explained, only steps ② and ③
           were sent, and its header names the source's series and repeat
    """
    record = _record()
    source = RunFile(
        header=_header(record),
        sessions=(Session(date="2026-11-28T10:00:00+00:00"),),
        answers=(_answer(record),),
    )
    root = tmp_path / "store"
    path = _store(root, record, source)

    with FakeOllama() as server:
        server.install(MODEL, digest=DIGEST)
        server.answer_chats(ProofreadingAnswers())
        code = _replay(root, path, server.url)

    replayed = [stored for stored in reader.read_runs(root) if stored.path != path]
    assert code == 0
    assert len(replayed) == 1
    run = reader.read_run(replayed[0].path)
    assert run.header.protocol.replay == axes.series_key_sha256(source.header)
    assert run.header.protocol.steps == (Step.CORRECT, Step.EXPLAIN, Step.UNCLEAR)
    assert run.header.run.repeat == 2
    (written,) = run.answers
    assert written.output == CORRECTED
    assert written.review is not None
    assert all(note.explanation for note in written.review.edits)
    assert {request.step for request in written.requests} <= {"explain", "unclear"}


def test_a_replay_of_step_two_alone_sends_no_step_three(tmp_path: Path) -> None:
    """Given  a correct-only run of one text, and a server that holds the same model
    When   step ② alone is replayed on it
    Then   only explain requests reach the server: step ③ is not sent
    """
    record = _record()
    source = RunFile(
        header=_header(record),
        sessions=(Session(date="2026-11-28T10:00:00+00:00"),),
        answers=(_answer(record),),
    )
    root = tmp_path / "store"
    path = _store(root, record, source)

    with FakeOllama() as server:
        server.install(MODEL, digest=DIGEST)
        server.answer_chats(ProofreadingAnswers())
        code = _replay(root, path, server.url, "--steps", "explain")
        systems = [chat["messages"][0]["content"] for chat in server.chats()]

    assert code == 0
    assert systems
    assert all(system == EXPLAIN_SYSTEM for system in systems)


def test_a_replay_on_other_weights_is_refused(tmp_path: Path, capsys) -> None:
    """Given  a source made with one digest, and a server whose tag points at other weights
    When   a replay of it is asked for
    Then   it is refused before a request, naming the digest
    """
    record = _record()
    root = tmp_path / "store"
    path = _store(root, record, RunFile(header=_header(record), answers=(_answer(record),)))

    with FakeOllama() as server:
        server.install(MODEL, digest="sha256:" + "c" * 64)
        code = _replay(root, path, server.url)
        chats = [request for request in server.requests if request.path == "/api/chat"]

    assert code == 2
    assert "model_digest" in capsys.readouterr().err
    assert chats == []
