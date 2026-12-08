"""What each step that leaves this computer receives, and which text of *What was read* shows it.

Answers the only question a teacher still has after the status box: "which text does the service
see?".  Pure rules plus the anonymizer and the requests the steps send, so a view can show it and
a test can prove it without spaCy or a model.  What is carried is data — the text, the
``(step, system prompt)`` pairs, the teacher's notes — never a finished sentence.

:func:`sent_view_of` is the one rule behind that text: a stored request beats what the text could
reconstruct, and the teacher's own masking decides what they read here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from ...domain.data_location import (
    DataFlow,
    DataFlowStage,
    PrivacyLevel,
    SentStatus,
)
from ...domain.formatted_text import Style, TextFormat
from ...domain.stages import Stage
from ...domain.text import Text
from ._check import CheckDocument

#: Returns ``(anonymized_text, placeholders)`` for a text: one spaCy pass per text.
Anonymize = Callable[[str], tuple[str, Mapping[str, str]]]


@dataclass(frozen=True)
class CorrectionInstructions:
    """What every proofreading request is told: the prompts of the steps, and the notes."""

    #: ``(step, system prompt)`` of each step that runs, in step order.
    prompts: tuple[tuple[str, str], ...] = ()
    #: The lines every proofreading request carries before the text: the languages and the level
    #: of the student, then the teacher's own notes.
    notes: str = ""


@dataclass(frozen=True)
class SentText:
    """One step that leaves this computer: what it receives and what it is told."""

    stage: DataFlowStage
    text: str
    #: The requests the step makes, as ``(step, system prompt)``: the view names each step.
    #: A content review makes one and has no step, so it gets no heading.
    instructions: tuple[tuple[str, str], ...] = ()
    #: The teacher's own notes, which every proofreading request carries.
    notes: str = ""
    #: The placeholder tokens inside :attr:`text`, so a view can highlight them.
    placeholders: tuple[str, ...] = ()

    @property
    def details(self) -> str:
        """The tooltip: where the data is processed, and where the vendor is at home."""
        return self.stage.location.details

    @property
    def names_hidden(self) -> bool:
        """Whether personal data is replaced before this step sees the text."""
        return self.stage.personal_info_hidden


@dataclass(frozen=True)
class SentTexts:
    """Everything that leaves this computer for one file, step by step."""

    sections: tuple[SentText, ...] = ()
    #: Outbound steps that send page images, not text (text recognition on another computer).
    #: They have no text to show, but they do leave this computer.
    page_stages: tuple[DataFlowStage, ...] = ()
    level: PrivacyLevel = PrivacyLevel.LOCAL
    #: The extracted text as written, for the original-vs-anonymized comparison.
    transcription: str = ""
    #: The extracted text with names replaced — the second view.  Empty when
    #: personal-info removal is off.
    anonymized_raw: str = ""
    #: The placeholder tokens of :attr:`anonymized_raw`.
    preview_placeholders: tuple[str, ...] = ()
    #: How each stored result of this file was sent, keyed by stage name (``correction``,
    #: ``evaluation``).  Empty when nothing is stored yet, or when the record predates it.
    stored: dict[str, SentStatus] = field(default_factory=dict)

    @property
    def leaves_computer(self) -> bool:
        """Whether any enabled step sends something out (text or page images)."""
        return bool(self.sections or self.page_stages)

    @property
    def has_preview(self) -> bool:
        """Whether the original-vs-anonymized comparison has something to show."""
        return bool(self.anonymized_raw)


def describe_sent_texts(
    flow: DataFlow,
    *,
    transcription: str,
    corrected: str = "",
    anonymize: Anonymize | None = None,
    preview_extracted: bool = False,
    correction: CorrectionInstructions | None = None,
    evaluation_prompt: str = "",
    stored: Mapping[str, SentStatus] | None = None,
) -> SentTexts:
    """Return what every outbound step of *flow* receives, exactly as it is sent.

    Proofreading receives the extracted text and content review the proofread text; each
    is anonymized first when the step says names are hidden.  *anonymize* must be given
    for such a step — without it the text is reported as written, because hiding it is
    impossible.  Every text is anonymized at most once, so a proofreader, a content review
    and the comparison view share one spaCy pass per text.

    *preview_extracted* asks for the anonymized extracted text even when no step needs it,
    for the original-vs-anonymized comparison.  *correction* is what the proofreading
    steps are told and *evaluation_prompt* what the content review is told; a view words them.
    *stored* says how the results that are already stored were sent; it is reported next to
    what the next run would send.
    """
    asked = correction or CorrectionInstructions()
    corpus = {Stage.CORRECTION: transcription, Stage.EVALUATION: corrected}
    prompts = {
        Stage.CORRECTION: asked.prompts,
        Stage.EVALUATION: (("", evaluation_prompt),) if evaluation_prompt else (),
    }
    notes = {Stage.CORRECTION: asked.notes, Stage.EVALUATION: ""}
    hidden_texts: dict[str, tuple[str, Mapping[str, str]]] = {}

    def hidden(text: str) -> tuple[str, Mapping[str, str]]:
        """Anonymize *text* once, and reuse the result for the rest of this report."""
        if text not in hidden_texts:
            hidden_texts[text] = anonymize(text) if anonymize is not None else (text, {})
        return hidden_texts[text]

    sections: list[SentText] = []
    page_stages: list[DataFlowStage] = []
    for stage in flow.outbound:
        if stage.stage not in corpus:
            page_stages.append(stage)  # page images to another computer: no text to show
            continue
        text = corpus[stage.stage]
        placeholders: tuple[str, ...] = ()
        if stage.personal_info_hidden:
            text, mapping = hidden(text)
            placeholders = tuple(mapping)
        sections.append(
            SentText(stage, text, prompts[stage.stage], notes[stage.stage], placeholders)
        )

    anonymized_raw, preview_placeholders = "", ()
    if preview_extracted and transcription:
        anonymized_raw, mapping = hidden(transcription)
        preview_placeholders = tuple(mapping)

    return SentTexts(
        sections=tuple(sections),
        page_stages=tuple(page_stages),
        level=flow.level,
        transcription=transcription,
        anonymized_raw=anonymized_raw,
        preview_placeholders=preview_placeholders,
        stored=dict(stored or {}),
    )


# ── What the box of *What was read* holds ─────────────────────────────────────


class SentKind(StrEnum):
    """Why the box of *What was read* holds the text it holds."""

    SENT = "sent"
    """The text of a stored proofreading went out like this."""
    WILL_BE_SENT = "will_be_sent"
    """Names are replaced here, and the proofreading has not run yet — this is what it gets."""
    WORKING = "working"
    """The names are being replaced; until they are, the box shows the text as read."""
    AS_WRITTEN = "as_written"
    """Names go out as written, so there is nothing to show but the transcription."""
    HIDDEN_HERE = "hidden_here"
    """A run sends names as written, but the teacher hides them on this screen."""
    SENT_HIDDEN_HERE = "sent_hidden_here"
    """A stored proofreading sent names as written, but the teacher hides them on this screen."""
    NAMES_SHOWN = "names_shown"
    """Names are hidden when sent, but the teacher reads them here: hiding is off."""
    UNAVAILABLE = "unavailable"
    """Names cannot be hidden at all: the Privacy add-on is missing."""


@dataclass(frozen=True)
class SentView:
    """What the box of *What was read* shows, and what its placeholders stand for."""

    text: str
    """The text to show, in the notation of the document."""
    placeholders: tuple[str, ...]
    """The placeholder tokens inside :attr:`text`, in map order."""
    names: Mapping[str, str]
    """Placeholder → the original text, for a tooltip and for reading a chip."""
    kind: SentKind
    struck: bool
    """Whether :attr:`text` holds words the student crossed out; they are not sent."""


def sent_view_of(
    doc: CheckDocument,
    *,
    available: bool,
    run_hides: bool,
    hiding: bool,
    preview: tuple[str, Mapping[str, str]] | None = None,
) -> SentView:
    """Return what the box of *What was read* shows for *doc*.

    The one rule behind the box, so a window cannot guess and a test needs no spaCy.  What a
    request is made from beats what the box could reconstruct: a proofreading that went out with
    names hidden is shown as it was stored, a name the model spelled differently included.

    *run_hides* says the next proofreading is made with the names hidden (the *Remove personal
    info* setting), *available* that names can be hidden at all, and *hiding* whether the texts
    are shown with placeholders.  *preview* is the anonymizer's ``(text, map)`` of the current
    transcription — ``None`` until it arrives, and after a failure, when the names stand in
    what would go out.  A stored proofreading is answered from its own record, so *run_hides*
    only matters without one.  When names go out, or went out, as written the box never claims
    to show them hidden there: it shows the names, or the placeholders the teacher asked for on
    this screen, and says which.
    """
    if doc.has_proofreading:
        return _stored_view(doc, hiding=available and hiding, preview=preview)
    if not run_hides:
        if not (available and hiding):
            return _shown(doc.transcription, doc, SentKind.AS_WRITTEN)
        return _anonymized_view(doc, preview, SentKind.HIDDEN_HERE)
    if not available:
        return _shown(doc.transcription, doc, SentKind.UNAVAILABLE)
    if not hiding:
        return _shown(doc.transcription, doc, SentKind.NAMES_SHOWN)
    return _anonymized_view(doc, preview, SentKind.WILL_BE_SENT)


def _stored_view(
    doc: CheckDocument, *, hiding: bool, preview: tuple[str, Mapping[str, str]] | None
) -> SentView:
    """Return the box for a stored proofreading: what its request carried, names hidden here."""
    if not _sent_hidden(doc):
        if not hiding:
            return _shown(doc.transcription, doc, SentKind.AS_WRITTEN)
        return _anonymized_view(doc, preview, SentKind.SENT_HIDDEN_HERE)
    if not hiding:
        return _shown(doc.transcription, doc, SentKind.NAMES_SHOWN)
    if not doc.sent_text:  # a result stored without it: hide the names of the transcription
        return _anonymized_view(doc, preview, SentKind.SENT)
    return _shown(doc.sent_text, doc, SentKind.SENT, doc.sent_map)


def _anonymized_view(
    doc: CheckDocument, preview: tuple[str, Mapping[str, str]] | None, kind: SentKind
) -> SentView:
    """Return the anonymizer's *preview* as *kind*, or the transcription while it is out."""
    if preview is None:
        return _shown(doc.transcription, doc, SentKind.WORKING)
    text, names = preview
    return _shown(text, doc, kind, names)


def _shown(
    text: str,
    doc: CheckDocument,
    kind: SentKind,
    names: Mapping[str, str] | None = None,
) -> SentView:
    """Return *text* as the box shows it, with the placeholders of *names* inside it."""
    found = {token: original for token, original in (names or {}).items() if token in text}
    return SentView(text, tuple(found), found, kind, _struck(text, doc.text_format))


def _sent_hidden(doc: CheckDocument) -> bool:
    """Whether the request behind the proofreading of *doc* carried placeholders.

    The stored record answers, and that answer does not change when the teacher changes the
    settings afterwards.  Without a record — an older store — nothing was found to hide, so the
    transcription went as written.
    """
    status = doc.sent.get(Stage.CORRECTION)
    return bool(status is not None and status.record.hiding_on)


def _struck(text: str, text_format: TextFormat) -> bool:
    """Whether *text* holds words the student crossed out, which never leave this computer."""
    if text_format != "markdown":
        return False
    for block in Text.parse(text, text_format).document.blocks:
        cells = [span for line in block.rows for cell in line for span in cell]
        if any(Style.STRIKE in span.style for span in (*block.spans, *cells)):
            return True
    return False
