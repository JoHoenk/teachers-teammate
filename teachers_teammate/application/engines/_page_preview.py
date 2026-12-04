"""The preview of the image preparation: one page of a file, prepared as a run prepares it.

Nothing is read or sent, so no engine, model or privacy rule is asked.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from ...domain.page_preview import PreparedPreview
from ...messages import preview_needs_images

if TYPE_CHECKING:
    from ...config import OcrConfig
    from ..ports import PagePreparer


class PagePreview:
    """Prepares the first page of a file so the teacher sees what the preparation does."""

    def __init__(
        self,
        *,
        first_page: Callable[[Path, int, Path], Path | None],
        preparer_for: Callable[..., PagePreparer],
        new_folder: Callable[[], Path],
    ) -> None:
        """Hold what a preview needs from outside.

        Args:
            first_page: ``first_page(source, pdf_dpi, tmp_dir)``: the file's first page as an
                image, ``None`` for a file that holds only text.
            preparer_for: ``preparer_for(tmp_dir=...)``: the preparer a run builds.
            new_folder: Makes the folder one preview writes into.
        """
        self._first_page = first_page
        self._preparer_for = preparer_for
        self._new_folder = new_folder

    def new_folder(self) -> Path:
        """Return a fresh folder for one preview's pages; the caller removes it."""
        return self._new_folder()

    def prepare(self, source: Path, ocr: OcrConfig, tmp_dir: Path) -> PreparedPreview:
        """Return the first page of *source* as it is and as *ocr*'s recipe prepares it.

        Raises:
            ValueError: *source* holds no page images.
            PipelineInputError: the file cannot be read.
        """
        image = self._first_page(source, ocr.pdf_render_dpi, tmp_dir)
        if image is None:
            raise ValueError(preview_needs_images(source.name))
        prepared = self._preparer_for(tmp_dir=tmp_dir).prepare(image, ocr.recipe)
        return PreparedPreview(image, prepared.path, prepared.steps)
