"""What a proofreading step says when its answer is not the one it was asked for.

A step that fails, answers around the text, or leaves part of it untouched keeps the original
text; the sentence a teacher reads about it is here, one for each way it can go wrong.  The keys
of :mod:`teachers_teammate.messages` name these, and :mod:`~teachers_teammate.texts.messages`
maps a key to its sentence.
"""

from __future__ import annotations

from ..messages import Message

#: What a content review warns with when the text does not fit a local model's window.
TOO_LONG_FOR_REVIEW_WARNING = "The text is too long for a content review with a local model."


# ── What the proofreading exchanges warn about ────────────────────────────────

#: A step ① that twice answered with a lead-in or a closing remark around the text.
FRAMING_WARNING = "The model answered with a remark around the text; keeping original text."
#: A step ① that twice answered with much less of the text than it was sent.
LOST_TEXT_WARNING = "The model dropped part of the text; keeping original text."
#: A step ① that twice answered with much more text than it was sent.
ADDED_TEXT_WARNING = "The model added text of its own; keeping original text."
#: A Markdown text whose answer could not be restored everywhere.
UNSTYLED_WARNING = "Part of the text lost its formatting."
#: A file whose step ② left edits unexplained, or only some pieces of a long text answered.
EXPLANATIONS_MISSING = "Explanations are missing for part of the text."


#: A file whose step ① gave no usable answer.
CORRECT_FAILED = "Proofreading failed; keeping original text."
#: A file whose step ③ did not answer.
UNCLEAR_FAILED = "Unclear wording could not be checked for this text."
#: An exchange that failed without saying why, and a request no answer came back for.
PROOFREADING_FAILED = "Proofreading failed; keeping the original text."
PROOFREADING_NO_ANSWER = "Proofreading failed; the model did not answer."
#: A chunked file whose one piece failed: no half-corrected text is ever stored.
CHUNK_FAILURE = "Proofreading part of the text failed; keeping the original text."


def correction_failed(reason: Message) -> str:
    """Return the warning of a proofreading request that failed in transport."""
    return f"Correction failed ({reason})."


def evaluation_failed(reason: Message) -> str:
    """Return the warning of a content review request that failed in transport."""
    return f"Evaluation failed ({reason})."


def left_out_warning(count: int, words: int) -> str:
    """Return the warning about *count* passages of *words* words the AI did not proofread."""
    return (
        f"The AI did not proofread {count} passages ({words} words); they stand as the student "
        "wrote them."
    )


def left_out_warning_one(words: int) -> str:
    """Return the same warning for one passage."""
    return f"The AI did not proofread a passage ({words} words); it stands as the student wrote it."


#: What a run says about a stored proofreading whose words are no longer at the offsets it points
#: at: the corrected text stays, its explanations do not.  Only that run says it — a later window
#: drops the review again without a sentence, because nothing of the earlier run is left to say it.
REVIEW_DOES_NOT_FIT = (
    "The stored proofreading no longer matches the text; its explanations were left out."
)

#: What a run says about a review of an anonymized text it could not carry over to the real names:
#: the corrected text stays, the explanations do not.
REVIEW_UNMATCHED = (
    "The explanations could not be matched to the names in the text and were left out."
)


def personal_info_still_hidden(shown: str, more: int) -> str:
    """Return the warning about stand-ins for personal data that are still in the text."""
    rest = f" and {more} more" if more else ""
    return (
        f"Personal info is still hidden in the text ({shown}{rest}). "
        "The AI changed those stand-ins; check them before you use the text."
    )
