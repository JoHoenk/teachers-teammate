"""The memos of the domain's text functions, and the one call that empties them.

Parsed texts, diffs, offsets and aligned edits are pure functions keyed by value, so a memo is
never wrong after a settings change.  Every component fills them — a run proofreads, the Check view
diffs, the comparison reads through them — so no component owns them: the domain does, and
:func:`forget` is the one call that empties them all.
"""

from __future__ import annotations

from .proofreading import edit_agreement, word_diff
from .text import Text


def forget() -> None:
    """Empty every memo of the domain: the parsed texts, the diffs and the aligned edits.

    What *Delete stored results* calls, so the school's texts are gone from memory as well as from
    the files.  A component's own caches are its own to clear.
    """
    Text.parse.cache_clear()
    word_diff.forget_texts()
    edit_agreement.forget_texts()
