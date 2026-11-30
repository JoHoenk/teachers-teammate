"""What the reports and the gates of an evaluation run are built from: a small store of records.

The report, the store and the gates of an evaluation are all read from a test set with runs beside
it, so the three test files write the same three candidates, the same labels and the same manifest.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from teachers_teammate.domain.proofreading.word_diff import text_offsets
from teachers_teammate.domain.proofreading.edit_agreement import ordered_edits

from tools.evaluation.core.labels import ReferenceLabel
from tools.evaluation.core.manifest import Manifest, ManifestItem
from tools.evaluation.core.records import Answer, RunFile, TestRecord, key_sha256, question_sha256
from tools.evaluation.store import layout, writer

#: A German candidate with one edit, and the teacher's own version of it.
SOURCE = "Gestern hat sie ins Kino gegangen mit sein Freundin."
REFERENCE = "Gestern ist sie mit ihrer Freundin ins Kino gegangen."


def _spans(text: str) -> tuple[tuple[int, int], ...]:
    """Return the character span of every sentence of *text*, the full stop included."""
    spans: list[tuple[int, int]] = []
    start = 0
    for index, char in enumerate(text):
        if char == ".":
            spans.append((start, index + 1))
            start = index + 2
    return tuple(spans)


def _label(
    source: str, reference: str, number: int = 0, code: str = "R:VERB:FORM"
) -> ReferenceLabel:
    """Return the *number*-th edit of *reference* against *source* as a label, in characters."""
    offsets = text_offsets(source)
    start, end, replacement = ordered_edits(source, reference)[number]
    return ReferenceLabel(
        start=offsets[start],
        end=offsets[end],
        replacement="".join(replacement),
        code=code,
    )


def _record(**changes) -> TestRecord:
    """Return a small German test record, with *changes* applied."""
    record = TestRecord(
        id="de-01",
        language="de",
        source=SOURCE,
        kind="errors",
        reference=REFERENCE,
        labels=(_label(SOURCE, REFERENCE),),
        sentence_spans=((0, len(SOURCE)),),
        origin="a test",
        band="short",
        corpus="falko-merlin",
    )
    return replace(record, **changes) if changes else record


def _answer(record: TestRecord, **changes) -> Answer:
    """Return one answer of *record* that fixes it as the reference does, with *changes* applied."""
    answer = Answer(
        text=f"{record.language}/{record.id}",
        text_sha256=record.text_sha256,
        output=record.reference or record.source,
    )
    return replace(answer, **changes) if changes else answer


def _manifest(records: tuple[TestRecord, ...]) -> Manifest:
    """Return a manifest that pins *records*, as the store writes it."""
    return Manifest(
        testset="gec-2026-12",
        built="2026-11-14T23:22:00+00:00",
        selection_seed=20261109,
        builder_revision="ffa440f",
        question_sha256=question_sha256(list(records)),
        key_sha256=key_sha256(list(records)),
        items=tuple(
            ManifestItem(
                id=record.id,
                language=record.language,
                kind=record.kind,
                corpus=record.corpus,
                band=record.band,
                pointer={},
                source={"sha256": "0" * 64, "words": 1, "chars": len(record.source)},
                reference={"sha256": "0" * 64},
            )
            for record in records
        ),
    )


def _store(root: Path, records: tuple[TestRecord, ...], *runs: RunFile) -> Path:
    """Write *records* and *runs* into a store at *root* and return the root."""
    writer.write_testset(root, "gec-2026-12", records, _manifest(records))
    for number, run in enumerate(runs):
        writer.write_run(layout.run_path(root, f"run-{number}.run.jsonl"), run)
    return root
