"""The one way the run turns a stored text into the :class:`Text` it is.

What a state file, a teacher's fix and a model's answer store is a string and its notation; the
domain's parser holds the one parse, and this is where the run asks it.  Three modules of the run
read stored texts, so the call lives here once.
"""

from __future__ import annotations

from ...domain.formatted_text import normalize_text_format
from ...domain.text import Text


def text_of(source: str, text_format: str | None) -> Text:
    """Return stored *source* as the :class:`~teachers_teammate.domain.text.Text` it is."""
    return Text.parse(source, normalize_text_format(text_format))
