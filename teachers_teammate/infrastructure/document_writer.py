"""Writing one output file: the Word document a teacher opens, or the text file they read.

Adapter of :class:`~teachers_teammate.application.ports.DocumentWriter`, over the Word builder and
the plain text file.  What the file says comes in as one
:class:`~teachers_teammate.domain.output_document.OutputDocument`, so a run and an export write the
same document the same way.
"""

from __future__ import annotations

from pathlib import Path

from ..domain.formatted_text import MARKDOWN
from ..domain.output_document import TEXT, OutputDocument
from ..domain.text import Text
from .docx_builder import DocxDocumentCreator


class OutputFiles:
    """Writes an output document as the Word file or as the text file its path names."""

    def prepare_folder(self, folder: Path) -> None:
        """Create *folder* and the folders above it.

        Raises:
            OSError: the folder cannot be created.
        """
        folder.mkdir(parents=True, exist_ok=True)

    def write(self, document: OutputDocument) -> None:
        """Write *document* to its path, its folder created if it is missing.

        Raises:
            OSError: the file cannot be written.
        """
        document.path.parent.mkdir(parents=True, exist_ok=True)
        if document.kind == TEXT:
            # Only Markdown needs the parser; plain text is written as it is.
            text = document.transcription
            if document.text_format == MARKDOWN:
                text = Text.parse(text, document.text_format).plain
            document.path.write_text(text, encoding="utf-8")
            return
        DocxDocumentCreator(fmt=document.layout, labels_language=document.labels_language).create(
            document.transcription,
            document.corrected,
            document.path,
            document.title,
            source_image=document.source_image,
            text_format=document.text_format,
            review=document.review,
            task=document.task,
        )
