"""The request the one-request baseline sends, and the instructions it carries.

The baseline proofreads in one request: the corrected text, or a structured review with the
corrections and their explanations.  :func:`request_messages` builds that request, so the
corrector of :mod:`.exchange`, the fingerprint of :mod:`~..protocol` and gate 1 all ask here and
cannot drift from what was measured.

Two output modes exist (:data:`~.correction_schema.OUTPUT_MODES`). ``review`` asks for the
structured answer of :mod:`.correction_schema`; ``text`` is the older behaviour and returns the
corrected text only.

The **instructions** (the *policy*, the presets of :mod:`.presets`) say what to correct; the
**answer format** (:mod:`.answer_format`) says how to fill in the reply.  The message that
carries the text names the text language and the explanation language, so neither instructions
nor answer format contain a language placeholder.

The app does not run this path: it proofreads through the exchange
(:class:`~teachers_teammate.application.engines.ExchangeCorrector`).  The baseline is what the
evaluation tools measure, so a saved run stays comparable.
"""

from __future__ import annotations

from teachers_teammate.domain.formatted_text import TextFormat

from .answer_format import resolve_format
from .correction_schema import DEFAULT_LEVEL, fill_placeholders
from .presets import ENGLISH_PROMPT, PROMPTS

_NOTATION_HINT = (
    "The text is written in Markdown. ~~text~~ marks words the writer crossed out; "
    "<sup>text</sup> marks words the writer inserted above the line; <sub>text</sub> marks "
    "words written below the line; <u>text</u> is underlined. "
    "Keep all of these marks and the Markdown structure unchanged. "
    "Do not correct crossed-out words; use them only as context."
)
"""What this measurement tells a model about Markdown; the app's exchange shields it instead."""


def _with_notation_hint(system: str, text_format: TextFormat) -> str:
    """Return *system* with the notation hint appended when *text_format* is Markdown."""
    return f"{system}\n\n{_NOTATION_HINT}" if text_format == "markdown" else system


_HUMAN_REVIEW = "Text language: {language}\nExplanation language: {explanation}\n\nText:\n\n{text}"
_HUMAN_TEXT = "Text language: {language}\n\nText:\n\n{text}"


def _human_template(mode: str) -> str:
    """Return the LangChain template of the message that carries the text."""
    return _HUMAN_REVIEW if mode == "review" else _HUMAN_TEXT


def _message_values(
    raw_text: str, language: str, explanation_language: str, mode: str
) -> dict[str, str]:
    """Return the template variables of :func:`_human_template`."""
    values = {"text": raw_text, "language": language}
    if mode == "review":
        values["explanation"] = explanation_language or language
    return values


def _human_message(raw_text: str, language: str, explanation_language: str, mode: str) -> str:
    """Return the message that carries the text, filled in (native Ollama: no template)."""
    values = _message_values(raw_text, language, explanation_language, mode)
    template = _human_template(mode)
    for name, value in values.items():
        template = template.replace("{" + name + "}", value)
    return template


# ── Policy presets ────────────────────────────────────────────────────────────
# The preset texts live in ``presets.py`` (imported above).


def _resolve_prompt(prompt: str, language: str = "") -> str:
    """Return the system prompt: named presets, auto-match by language, or custom string."""
    if prompt:
        return PROMPTS.get(prompt, prompt)
    # Auto-match to a language-specific preset when no custom prompt is set.
    return PROMPTS.get(language.lower(), ENGLISH_PROMPT)


# ── Request building ──────────────────────────────────────────────────────────


COMPACT_ANSWER_RULE = (
    "Write the JSON compactly on a single line: no indentation and no line breaks."
)
"""What a review request carries when the model's profile asks for it.

A pretty-printed review answer spent 29 % of its tokens on indentation and line breaks, and the
window then cut the answer off for texts of about 3,000 characters.  The rule sits in the fixed
part of the instructions, not in the editable :data:`~.answer_format.REVIEW_FORMAT`, so a
teacher's own format gets it too.

It is **not** sent to every model: the families react differently (some collapse to a single
sentence with it, others ignore it), so
:class:`~teachers_teammate.domain.request_profile.RequestProfile` decides per model.
"""


def instruction_parts(
    prompt: str,
    language: str,
    *,
    level: str,
    text_format: TextFormat,
    mode: str,
    answer_format: str = "",
    compact_json: bool = False,
) -> tuple[str, str]:
    """Return ``(policy, fixed)``: the teacher's instructions and the answer format.

    *policy* is the resolved preset or the custom prompt with ``{level}`` filled in.
    *fixed* is the answer format of *mode* (the teacher's *answer_format*, else the built-in
    one) plus the notation hint for Markdown texts and, in review mode with *compact_json*, the
    compact-JSON rule.  The dialog shows these parts; :func:`_instructions` sends their join.

    *compact_json* is the model's profile knob
    (:class:`~teachers_teammate.domain.request_profile.RequestProfile`), so the caller resolves it
    from the model tag: the corrector, the dialog and the cache key all ask
    :func:`~teachers_teammate.domain.request_profile.request_profile`.
    """
    policy = fill_placeholders(_resolve_prompt(prompt, language), level=level)
    fixed = _with_notation_hint(resolve_format(mode, answer_format), text_format)
    if mode == "review" and compact_json:
        fixed = f"{fixed}\n{COMPACT_ANSWER_RULE}"
    return policy, fixed


def _instructions(
    prompt: str,
    language: str,
    *,
    level: str,
    text_format: TextFormat,
    mode: str,
    answer_format: str = "",
    compact_json: bool = False,
) -> str:
    """Return the system instructions: policy + answer format + notation hint, unescaped.

    The caller escapes braces when the text becomes a LangChain template; the native Ollama
    path uses the string as it is.
    """
    policy, fixed = instruction_parts(
        prompt,
        language,
        level=level,
        text_format=text_format,
        mode=mode,
        answer_format=answer_format,
        compact_json=compact_json,
    )
    return f"{policy}\n\n{fixed}"


def request_messages(  # noqa: PLR0913  # a request is many independent facts, all keyword-only
    text: str,
    language: str,
    *,
    prompt: str = "",
    level: str = DEFAULT_LEVEL,
    text_format: TextFormat,
    mode: str = "review",
    answer_format: str = "",
    compact_json: bool = False,
    explanation_language: str = "",
) -> tuple[str, str]:
    """Return ``(system, user)``: the messages a corrector sends for *text*.

    The one public way to build a request, so a tool that measures the app's request (the
    evaluation tools) asks here and cannot drift from what the corrector sends.

    Args:
        text: The text the user message carries.
        language: The language *name* the text is in, as the corrector is asked for it.
        prompt: The teacher's instructions; empty takes the built-in ones for *language*.
        level: The CEFR level the instructions are filled in for.
        text_format: The notation of the text (Markdown adds a hint to the system message).
        mode: ``review`` or ``text``.
        answer_format: The teacher's own answer format for *mode*; empty takes the built-in one.
        compact_json: Whether the model's request profile adds the compact-JSON rule.
        explanation_language: The language of the explanations; empty takes *language*.
    """
    system = _instructions(
        prompt,
        language,
        level=level,
        text_format=text_format,
        mode=mode,
        answer_format=answer_format,
        compact_json=compact_json,
    )
    return system, _human_message(text, language, explanation_language, mode)
