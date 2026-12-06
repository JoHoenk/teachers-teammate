"""Handing a document to the teacher: the Word file and the text file they save.

An export carries what the teacher sees and never the machine's texts behind it: the
transcription they fixed, their corrections, the review as it was stored.  The text the
clipboard copies and the text the text export writes come from one function
(:meth:`ExportService.text_for_copy`), so a copy and a saved file of the same document never
differ.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

from ...config import Config
from ...domain.anonymization import AnonymizerConfig
from ...domain.document_view import DocumentStateView
from ...domain.formatted_text import PLAIN, normalize_text_format
from ...domain.language import Language
from ...domain.output_document import TEXT, WORD, OutputDocument
from ...domain.output_files import feeds_inputs, output_path
from ...domain.text import Text
from ..anonymization import AnonymizationService
from ..ports import DocumentWriter
from ._queries import DocumentQueries


class NothingToExport(ValueError):
    """The document has no text to export yet."""


class WouldOverwriteInput(ValueError):
    """The export's target is an input document, which the export would replace."""

    def __init__(self, target: Path) -> None:
        super().__init__(f"{target.name} is an input document")
        self.target = target


@dataclass(frozen=True)
class AnonymizeText:
    """How a copy or a text export hides the personal data of a document.

    One value for the two things the anonymizer is built with, so a caller that hands over the
    text hands over the language it is read in too: a document whose language nobody named is
    hidden as English, which is a guess and not an answer.
    """

    language: Language
    """The document's language, as the teacher set it."""
    config: AnonymizerConfig | None = None
    """The anonymizer's settings; ``None`` takes the app's own."""


@dataclass(frozen=True)
class DocxExport:
    """Presentation options for :meth:`ExportService.export_docx`."""

    docx_format: str = "table"
    """``"table"`` (three columns) or ``"comments"`` (diff hunks as Word comments)."""
    labels_language: str = ""
    """Language of the review headings and column titles (empty: English)."""


class ExportService:
    """Writes a document out: the Word file, the text file, and the text for the clipboard."""

    def __init__(
        self,
        *,
        documents: DocumentQueries,
        anonymization: AnonymizationService,
        writer: DocumentWriter,
    ) -> None:
        # Read-only queries over the store: an export writes what the view holds.
        self._documents = documents
        # Personal-info removal, for the anonymized copy and the anonymized text file.
        self._anonymization = anonymization
        # The one writer of output files, shared with the run.
        self._writer = writer

    def export_docx(
        self,
        config: Config,
        source: Path,
        out_path: Path,
        *,
        options: DocxExport | None = None,
    ) -> None:
        """Write the Word file of *source* to *out_path*, from the texts it has now.

        The texts, their notation and the review come from the view, so an export carries what
        the teacher sees — their transcription and their corrections — and never the machine's
        texts behind them.  *options* selects the layout and the language of the headings.

        Raises:
            NothingToExport: the document has no text to export.
        """
        view = self._documents.load_view(config, source)
        if view is None or not view.transcription.strip():
            raise NothingToExport(source.name)
        chosen = options or DocxExport()
        self._writer.write(
            OutputDocument(
                transcription=view.transcription,
                path=out_path,
                title=source.stem,
                text_format=normalize_text_format(view.text_format),
                kind=WORD,
                corrected=view.corrected,
                labels_language=chosen.labels_language,
                layout=chosen.docx_format,
                review=view.answer_review,
                source_image=Path(view.preview_img) if view.preview_img else None,
            )
        )

    def text_for_copy(
        self,
        view: DocumentStateView,
        *,
        corrected: bool = False,
        anonymize: AnonymizeText | None = None,
    ) -> str:
        """Return the text of *view* as plain text, the way a text export writes it.

        One function for the clipboard and for the saved file, so a copy and an export of the
        same document never differ.  *corrected* takes the proofread text instead of the
        transcription.  With *anonymize* the personal data is replaced by placeholders
        (``[PERSON_1]``, ...) on the text in its stored notation, as the pipeline and the
        privacy preview do, in the document's language and with the settings it names.

        Raises:
            ImportError: *anonymize* is set and spacy is not installed.
            OSError: a required spacy model is not downloaded.
        """
        text = view.corrected if corrected else view.transcription
        if anonymize is not None:
            text, _mapping = self._anonymization.anonymize_text(
                text, anonymize.language, anonymize.config
            )
        return Text.parse(text, normalize_text_format(view.text_format)).plain

    def export_text(
        self,
        config: Config,
        source: Path,
        out_path: Path,
        *,
        anonymize: AnonymizeText | None = None,
        protected: Collection[Path] = (),
    ) -> None:
        """Write the transcription of *source* to *out_path* as a UTF-8 text file.

        The text and its notation come from the view, so the file carries the teacher's
        transcription where they fixed or checked it.  Markdown is written as plain text.  With
        *anonymize* the personal data is replaced by placeholders (``[PERSON_1]``, ...) using
        the local anonymizer, on the text in its stored notation (as the pipeline and the
        privacy preview do); the placeholder mapping is dropped, so the original names cannot
        be recovered from the file.

        Args:
            protected: Further documents that must not be overwritten (the other inputs of
                the same export); *source* itself is always protected.

        Raises:
            NothingToExport: the document has no text.
            WouldOverwriteInput: *out_path* is *source* or one of *protected* (an input
                document).
            ImportError: *anonymize* is set and spacy is not installed.
            OSError: the file cannot be written, or a required spacy model is not downloaded.
        """
        target = out_path.resolve()
        if target == source.resolve() or target in {p.resolve() for p in protected}:
            raise WouldOverwriteInput(out_path)
        view = self._documents.load_view(config, source)
        if view is None or not view.transcription.strip():
            raise NothingToExport(source.name)
        text = self.text_for_copy(view, anonymize=anonymize)
        self._writer.write(
            OutputDocument(
                transcription=text,
                path=out_path,
                title=source.stem,
                text_format=PLAIN,
                kind=TEXT,
            )
        )

    @staticmethod
    def is_in_input_folder(folder: Path, input_dir: Path, *, recursive: bool) -> bool:
        """Return whether files written to *folder* would be found as inputs of *input_dir*."""
        return feeds_inputs(folder.resolve(), input_dir.resolve(), recursive=recursive)

    @staticmethod
    def export_target(source: Path, input_dir: Path | None, folder: Path, suffix: str) -> Path:
        """Return where a folder export saves *source*: the subfolder it has below
        *input_dir*, recreated below *folder* (so same-named files in different subfolders
        do not replace each other).
        """
        return output_path(
            source.resolve(), input_dir.resolve() if input_dir else None, folder, suffix
        )
