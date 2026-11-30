"""What a Word file says, in the body and in the tables: what a written document is read back as."""

from __future__ import annotations

from pathlib import Path

from docx import Document


def docx_text(path: Path) -> str:
    """Return every text of a Word file, in the body and in the tables."""
    document = Document(str(path))
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.extend(paragraph.text for paragraph in cell.paragraphs)
    return "\n".join(parts)
