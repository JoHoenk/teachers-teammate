"""The review itself: what a change is called, and how a recommendation reads.

The categories of a change, the labels in front of a recommended version, and the sentence about
a passage the AI left alone.  What surrounds them — the Check tab, the results table, the speed
test — has its own module, next to the rest of that surface's wording.
"""

from __future__ import annotations

from ..domain.proofreading.review import CHANGE_CATEGORIES

# ── The categories of a change ────────────────────────────────────────────────

CHANGE_CATEGORY_LABELS: dict[str, str] = {
    "grammar": "Grammar",
    "spelling": "Spelling",
    "punctuation": "Punctuation",
    "word_choice": "Word choice",
    "word_order": "Word order",
    "other": "Other",
}

#: Fallback label for a category the catalog does not name.
OTHER_CATEGORY = CHANGE_CATEGORY_LABELS[CHANGE_CATEGORIES[-1]]

# ── A change, and a passage the AI left alone ─────────────────────────────────

YOUR_CHANGE = "your change"

WHY_PREFIX = "Why:"
RECOMMENDED_PREFIX = "Recommended:"
SUGGESTION_PREFIX = "Suggestion:"

#: The card and the mark tip of a stretch the answer did not proofread, which was put back.
#: Said here rather than stored with the result, so an older result never keeps older words.
NOT_PROOFREAD_WHY = (
    "The AI did not proofread this passage. It stands as the student wrote it: read it yourself."
)


def category_label(category: str) -> str:
    """Return the teacher-facing name of a change *category*."""
    return CHANGE_CATEGORY_LABELS.get(category, OTHER_CATEGORY)


def recommendation_caption(is_suggestion: bool) -> str:
    """Return the caption in front of a recommended version."""
    return SUGGESTION_PREFIX if is_suggestion else RECOMMENDED_PREFIX
