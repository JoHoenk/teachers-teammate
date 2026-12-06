"""The prompt dialogs: the instructions the app sends, the teacher's notes and the task text.

The two dialogs ("Proofreading options", "Content review options") and the read-only block that
says what the AI is asked read their wording from here.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..domain.correction_prompts import NOTES_LIMIT

# ── What the teacher's instructions may not say ──

CONFLICT_HINT = (
    'Your instructions seem to set the answer format ("return only", "JSON", "[unclear]"). '
    "The app already sets the format; such a line may confuse the model."
)
CONFLICT_MARKERS = (
    "return only",
    "json",
    "[unclear]",
    "gib ausschließlich",
    "gib nur",
    "renvoie uniquement",
    "devuelve únicamente",
    "restituisci solo",
    "devolva apenas",
    "geef alleen",
)

PROMPT_DIALOG_FIXED_TEXT = (
    "Always added by the app (read-only): for Markdown texts, a note about the writing marks. "
    "This part cannot be edited."
)


# ── The dialog ──


YOUR_INSTRUCTIONS_HEADING = "Instructions"
BUILTIN_STATUS = "Built-in instructions. They follow the language of the document."
CUSTOM_STATUS = "Your own instructions. They are used for every language."
RESET_BUTTON = "Reset to default"
RESET_BUTTON_TOOLTIP = (
    "Put the built-in instructions of the document language back. Your changes in the box are lost."
)
FIXED_HEADING = "Always added by the app"

CORRECTION_PROMPT_DIALOG_TITLE = "Proofreading options"
EVALUATION_PROMPT_DIALOG_TITLE = "Content review options"

#: The proofreading dialog: what the teacher may add, and what the app sends regardless.
NOTES_HEADING = "Notes for the AI (optional)"
NOTES_PLACEHOLDER = (
    "For example: Year 9, second foreign language; ignore missing capital letters in headings."
)
NOTES_TOOLTIP = (
    "Anything the AI should know about this class or this text. Your notes are added to every "
    "request of the proofreading."
)
TASK_TEXT_HEADING = "Task text"
SKIP_TASK_TEXT = "Don't proofread the task text"
SKIP_TASK_TEXT_TOOLTIP = (
    "Leave out the printed text that repeats in most documents of a worksheet — the header, the "
    "tasks, the form labels. The student's own words are proofread as before. It is left out "
    "found only when a run works on at least three documents."
)

PROMPTS_HEADING = "What the AI is asked"
PROMPTS_TOOLTIP = (
    "The fixed instructions the app sends, one per step. They cannot be edited; your notes "
    "are added to each of them."
)


FORMATTED_TEXT_NOTE = (
    "If the text has formatting marks (bold, crossed out, ...), this is added as well:"
)


def formatted_text_note(hint: str) -> str:
    """Return the read-only note about formatted (Markdown) texts, or ``""`` without a *hint*."""
    return f"{FORMATTED_TEXT_NOTE}\n{hint}" if hint else ""


def notes_counter(length: int) -> str:
    """Return the character counter under the notes box."""
    return f"{length} / {NOTES_LIMIT}"


#: What each step of the proofreading exchange is called where a teacher reads it.
PROMPT_STEP_TITLES: dict[str, str] = {
    "correct": "Correct the text",
    "explain": "Explain the corrections",
    "unclear": "List unclear expressions",
}


def prompt_step_title(step: str) -> str:
    """Return the name of a proofreading step as a teacher knows it."""
    return PROMPT_STEP_TITLES.get(step, step)


def prompts_block(prompts: Sequence[tuple[str, str]], notes: str = "") -> str:
    """Return the read-only block of instructions: one heading per request, then the notes.

    *prompts* are ``(step, system prompt)`` as the exchange sends them; a content-review
    prompt has no step and so gets no heading.  *notes* are the teacher's own words, which
    every proofreading request carries.
    """
    parts = [
        f"{prompt_step_title(step)}\n\n{prompt}" if step else prompt for step, prompt in prompts
    ]
    if notes.strip():
        parts.append(notes.strip())
    return "\n\n".join(parts)
