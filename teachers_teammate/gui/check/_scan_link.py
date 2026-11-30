"""Where the cursor of a view's corrected text stands on the page.

All the placing is the application's (:func:`~teachers_teammate.application.check_document.
mark_for_cursor`); this module only undoes the masking of the text the view shows.
"""

from __future__ import annotations

from ...application.check_document import CheckDocument, mark_for_cursor
from ...domain.page_layout import Mark
from ._masking import Masking


def mark_in_corrected(doc: CheckDocument, offset: int, masking: Masking) -> Mark | None:
    """Return the mark for the plain *offset* of a view's corrected text, placeholders and all."""
    return mark_for_cursor(doc, masking.back(offset, doc.corrected_plain), corrected=True)
