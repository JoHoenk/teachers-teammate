"""The output pass: what one file produced, written beside its source.

One :class:`OutputWriter` belongs to one run: an output file is claimed once for the whole run,
so two documents cannot silently write over each other.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import threading

from ...config import Config
from ...domain.formatted_text import TextFormat
from ...domain.output_document import TEXT, WORD, OutputDocument
from ...domain.output_files import (
    ANONYMIZED_TEXT_SUFFIX,
    DOCX_SUFFIX,
    TEXT_SUFFIX,
    feeds_inputs,
    output_path,
)
from ...domain.proofreading.review import CorrectionReview
from ...domain.task_text import Segment
from ...domain.text import text_of
from ...exceptions import StageError, StageErrorKind
from ...messages import (
    Message,
    docx_failed,
    log_failure,
    message_of,
    output_folder_not_created,
    output_not_saved,
    output_overwrites_input,
    output_read_back_as_input,
    output_replaces_another,
    text_files_failed,
)
from ..ports import DocumentWriter, NameHider
from ._results import ProcessingResult

_logger = logging.getLogger(__name__)


def create_output_folder(writer: DocumentWriter, folder: Path) -> Message | None:
    """Create *folder* before a run does any work; return why it cannot, or ``None``."""
    try:
        writer.prepare_folder(folder)
    except OSError as exc:
        log_failure(_logger, "The output folder could not be created", exc)
        return output_folder_not_created(message_of(exc))
    return None


@dataclass(frozen=True)
class OutputTexts:
    """The three texts one output pass writes: source, proofread and evaluation."""

    transcription: str
    corrected: str
    evaluation: str
    task: tuple[Segment, ...] = ()
    """Where the task text stands in the plain *corrected* text; empty when nothing is left alone."""


@dataclass(frozen=True)
class OutputPlan:
    """What a run writes beside each file, and how: the settings one output pass reads."""

    write_docx: bool
    """Write the Word document of each file."""
    docx_layout: str
    """The Word layout: ``"table"`` (three columns) or ``"comments"`` (changes as comments)."""
    labels_language: str
    """Language of the Word file's headings and column titles (empty: English)."""
    write_text: bool = False
    """Save the extracted text as ``<name>.txt``."""
    input_dir: Path | None = None
    """Root of the inputs; outputs keep the subfolders below it (``None`` = flat output)."""
    recursive: bool = True
    """Whether the run reads subfolders of *input_dir* (text files must not land in them)."""

    @classmethod
    def of(cls, config: Config) -> OutputPlan:
        """Return what a run over *config* writes beside each file."""
        return cls(
            write_docx=config.output.docx_enabled,
            write_text=config.output.text_enabled,
            docx_layout=config.output.docx_format,
            labels_language=config.proofreading.explanation_language or config.language,
            input_dir=config.input_dir,
            recursive=config.recursive,
        )


class OutputWriter:
    """Writes the outputs of one file and keeps one output file to one document per run."""

    def __init__(
        self,
        *,
        output_dir: Path,
        writer: DocumentWriter,
        plan: OutputPlan,
        text_anonymizer: NameHider | None = None,
    ) -> None:
        self._output_dir = output_dir
        self._writer = writer
        self._input_dir = plan.input_dir.resolve() if plan.input_dir is not None else None
        self._recursive = plan.recursive
        self._write_docx = plan.write_docx
        self._write_text = plan.write_text
        self._text_anonymizer = text_anonymizer
        self._docx_layout = plan.docx_layout
        self._labels_language = plan.labels_language
        # Output file -> the input document that owns it, for the whole run.
        self._claimed: dict[Path, Path] = {}
        self._claim_lock = threading.Lock()

    def write(
        self,
        file: Path,
        texts: OutputTexts,
        preview_img: str,
        source_image: Path | None,
        warnings: tuple[Message, ...] = (),
        *,
        text_format: TextFormat,
        review: CorrectionReview | None = None,
        anonymized_transcription: str | None = None,
    ) -> ProcessingResult:
        """Write every planned output of *file*; return the result a teacher reads."""

        def failed(message: Message) -> StageError:
            return StageError(message, kind=StageErrorKind.OUTPUT)

        targets = self._planned_outputs(file)
        try:
            self._claim_outputs(file, targets)
        except ValueError as exc:
            raise failed(output_not_saved(message_of(exc))) from exc

        saved: list[str] = []
        try:
            if DOCX_SUFFIX in targets:
                docx_file = targets[DOCX_SUFFIX]
                self._writer.write(
                    OutputDocument(
                        transcription=texts.transcription,
                        path=docx_file,
                        title=docx_file.stem,
                        text_format=text_format,
                        kind=WORD,
                        corrected=texts.corrected,
                        labels_language=self._labels_language,
                        layout=self._docx_layout,
                        review=review,
                        task=texts.task,
                        source_image=source_image,
                    )
                )
                saved.append(self._shown(docx_file))
        except Exception as exc:  # python-docx / PIL errors vary widely; surface the message
            raise failed(docx_failed(message_of(exc))) from exc
        try:
            self._write_text_files(
                targets, texts.transcription, text_format, saved, anonymized_transcription
            )
        except Exception as exc:  # NER / file-system errors vary; surface the message
            raise failed(text_files_failed(message_of(exc), ", ".join(saved))) from exc
        return ProcessingResult(
            True,
            saved=tuple(saved),
            preview_img=preview_img,
            transcription=text_of(texts.transcription, text_format),
            corrected=text_of(texts.corrected, text_format),
            evaluation_text=texts.evaluation,
            warnings=warnings,
            answer_review=review,
        )

    def _output_file(self, file: Path, suffix: str) -> Path:
        return output_path(file.resolve(), self._input_dir, self._output_dir, suffix)

    def _planned_outputs(self, file: Path) -> dict[str, Path]:
        """Return ``{suffix: path}`` for every output file this run writes for *file*."""
        suffixes: list[str] = []
        if self._write_docx:
            suffixes.append(DOCX_SUFFIX)
        if self._write_text:
            suffixes.append(TEXT_SUFFIX)
        if self._text_anonymizer is not None:
            suffixes.append(ANONYMIZED_TEXT_SUFFIX)
        return {suffix: self._output_file(file, suffix) for suffix in suffixes}

    def _shown(self, target: Path) -> str:
        """Name an output file by its path below the output folder (subfolders can repeat names)."""
        return target.relative_to(self._output_dir).as_posix()

    def _claim_outputs(self, file: Path, targets: dict[str, Path]) -> None:
        """Reserve *targets* for *file*; refuse targets that would harm inputs or other outputs.

        Nothing is written for a refused file, and nothing is reserved.

        Raises:
            ValueError: a text file would replace an input document or land where the run reads
                inputs, or another document of this run already writes the same output file.
        """
        source = file.resolve()
        for suffix, target in targets.items():
            if suffix == DOCX_SUFFIX:  # Word documents are not an input type
                continue
            if target.resolve() == source:
                raise ValueError(output_overwrites_input(target.name))
            if self._input_dir is not None and feeds_inputs(
                target.parent.resolve(), self._input_dir, recursive=self._recursive
            ):
                raise ValueError(output_read_back_as_input(self._shown(target)))
        with self._claim_lock:
            for target in targets.values():
                owner = self._claimed.get(target.resolve())
                if owner is not None and owner != source:
                    raise ValueError(output_replaces_another(self._shown(target), owner.name))
            for target in targets.values():
                self._claimed[target.resolve()] = source

    def _write_text_files(
        self,
        targets: dict[str, Path],
        transcription: str,
        text_format: TextFormat,
        saved: list[str],
        anonymized_transcription: str | None = None,
    ) -> None:
        """Save the extracted text (plain and/or anonymized) as UTF-8 text.

        Like the Export menu: the OCR text without markup; anonymizing runs on the text in
        its stored notation, and the placeholder mapping is dropped. Every file is appended
        to *saved* as soon as it is written, so a failure still reports what already exists.

        *anonymized_transcription* is the anonymized text of the pre-pass, when the same
        anonymizer produced it; otherwise the text file anonymizes on its own.
        """
        jobs: list[tuple[Path, str]] = []
        if TEXT_SUFFIX in targets:
            jobs.append((targets[TEXT_SUFFIX], transcription))
        if ANONYMIZED_TEXT_SUFFIX in targets and self._text_anonymizer is not None:
            if anonymized_transcription is None:
                anonymized_transcription, _mapping = self._text_anonymizer.anonymize(transcription)
            jobs.append((targets[ANONYMIZED_TEXT_SUFFIX], anonymized_transcription))
        for target, text in jobs:
            self._writer.write(
                OutputDocument(
                    transcription=text,
                    path=target,
                    title=target.stem,
                    text_format=text_format,
                    kind=TEXT,
                )
            )
            saved.append(self._shown(target))
