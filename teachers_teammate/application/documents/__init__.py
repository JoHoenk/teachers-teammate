"""The documents: the queue, checking one, the teacher's writes, and handing one out.

One package answers what the app says and does about the teacher's documents, in eight parts:

* :mod:`._queries` — what the store says about a document, :class:`DocumentQueries` and
  :class:`WorkedOn`, the documents a run would touch.
* :mod:`._commands` — the teacher's writes, :class:`DocumentCommands`.
* :mod:`._check` — checking one document, :class:`CheckDocument` and what a place in its scan
  marks.
* :mod:`._check_items` — the items a review lists, and moving through them.
* :mod:`._merged` — the store's texts merged with the teacher's work, the one place a stored
  document becomes the view a reader shows.
* :mod:`._queue` — :class:`QueueEntry`: an entry per file, per stage done, stale or kept, as the
  next run would find it.
* :mod:`._export` — the Word file and the text file, :class:`ExportService`.
* :mod:`._sent` — what each step that leaves this computer receives, and what the box of *What
  was read* shows.

The insides are private modules.  What a caller names is here, so the parts can move inside the
package without a caller following.  What this package needs from the rest of the application —
Privacy, the correction options — it takes by the constructor, so no private module reaches into
another component's files.

:func:`forget` is the package's own memory: the aligned reviews, the offset maps and the dropped
reviews it logged.  The domain's memos of parsed texts and diffs are the domain's, and
:func:`teachers_teammate.domain.text_memos.forget` clears those.
"""

from __future__ import annotations

from . import _check, _merged
from ._check import (
    CheckDocument,
    mark_for_cursor,
    mark_in_view,
)
from ._check_items import (
    MODEL_KINDS,
    CheckItem,
    ItemKind,
    countable_keys,
    counts_for_looked_at,
    first_unseen,
    is_minor_correction,
    minor_corrections,
    next_unseen,
)
from ._commands import DocumentCommands, WorkNotSavedError
from ._export import (
    AnonymizeText,
    DocxExport,
    ExportService,
    NothingToExport,
    WouldOverwriteInput,
)
from ._queries import DocumentQueries, WorkedOn
from ._queue import QueueEntry, StageState, source_id_of
from ._sent import SentKind, SentText, SentTexts, SentView, sent_view_of

# The API, in the eight parts the docstring names: the services, the values, the rules.
__all__ = [
    "MODEL_KINDS",
    "AnonymizeText",
    "CheckDocument",
    "CheckItem",
    "DocumentCommands",
    "DocumentQueries",
    "DocxExport",
    "ExportService",
    "ItemKind",
    "NothingToExport",
    "QueueEntry",
    "SentKind",
    "SentText",
    "SentTexts",
    "SentView",
    "StageState",
    "WorkNotSavedError",
    "WorkedOn",
    "WouldOverwriteInput",
    "countable_keys",
    "counts_for_looked_at",
    "first_unseen",
    "forget",
    "is_minor_correction",
    "mark_for_cursor",
    "mark_in_view",
    "minor_corrections",
    "next_unseen",
    "sent_view_of",
    "source_id_of",
]


def forget() -> None:
    """Empty the caches of this package: the aligned reviews, the offset maps, the logged drops.

    What *Delete stored results* calls, beside the domain's memos and the privacy service's
    caches: the school's texts are gone from memory as well as from the files.
    """
    _check.forget_texts()
    _merged.forget_texts()
