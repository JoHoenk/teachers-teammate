"""What the app knows about each OCR engine: one table, in one place.

An engine reads a page of a scan into text.  The app offers only engines that do that on a
computer the teacher controls, because a page cannot be anonymised before it is read.  The facts
the rules need live here — where an engine reads, the model files it downloads first, whether it
knows where a line of the page sits — while the reader itself is an adapter in
``infrastructure/``: the composition root maps an id to it, and no module outside this one compares
an id with another.

The name a teacher reads for the engine choice is ``texts/``' (``OCR_ENGINE_LABELS``); :attr:`EngineInfo.name`
is the product's name, as a provider's is (:attr:`~.providers.ProviderInfo.display_name`), because the
recognition refusal and the privacy location name the engine and both are decided below
``texts``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from .local_models import AUTO_VERSION, READER_MODELS, LocalModel


class OcrEngine(StrEnum):
    """The engines that read pages on a computer the user controls.

    Reading a page needs the whole page (names, grades, handwriting), so personal information
    cannot be hidden first: online services are deliberately not offered here.
    """

    OLLAMA = "ollama"
    PPOCR = "ppocr"


ENGINE_OLLAMA = OcrEngine.OLLAMA
ENGINE_PPOCR = OcrEngine.PPOCR


class EnginePlace(StrEnum):
    """Where an engine reads a page, which is where its model does the work."""

    THIS_COMPUTER = "this_computer"
    """The app's own reader, over the model files it downloads: nothing leaves this computer."""

    OLLAMA_SERVER = "ollama_server"
    """A vision model on the Ollama server the teacher named: this computer, the school's network,
    or the internet — which the recognition rule refuses."""


@dataclass(frozen=True)
class EngineInfo:
    """What the app knows about one engine besides how to build its reader."""

    #: The engine's id: the value of the ``ocr_engine`` setting, and the key in :data:`ENGINES`.
    id: str
    #: The engine's name (``"Ollama"``, ``"Built-in reader"``), as a provider's ``display_name``.
    name: str
    #: Where the page is read.
    place: EnginePlace
    #: The model files it downloads before it reads a page; empty for an engine that reads with a
    #: model the server holds.
    models: tuple[LocalModel, ...] = ()
    #: Whether it reports where each line of the page sits, which the Check tab marks.  An engine
    #: that does not is read alongside by the built-in reader, when its models are there.
    line_places: bool = False
    #: What the automatic image preparation hands it: a ``"colour"`` or a ``"gray"`` page.
    page_output: str = "gray"
    #: The engine ids of older versions it takes over, for a settings file written by then.
    retired: tuple[str, ...] = ()

    @property
    def reads_with_model(self) -> bool:
        """Whether the teacher picks a vision model on the Ollama server to read the pages."""
        return self.place is EnginePlace.OLLAMA_SERVER

    @property
    def own_models(self) -> bool:
        """Whether the engine reads with the model files it brings, not a model on a server."""
        return bool(self.models)


#: Every engine, by id; the app offers and accepts exactly these.  Each is a *PageReader* adapter
#: in ``infrastructure/``, which the composition root maps to the id.
ENGINES: dict[str, EngineInfo] = {
    ENGINE_OLLAMA: EngineInfo(
        id=ENGINE_OLLAMA,
        name="Ollama",
        place=EnginePlace.OLLAMA_SERVER,
    ),
    ENGINE_PPOCR: EngineInfo(
        id=ENGINE_PPOCR,
        name="Built-in reader",
        place=EnginePlace.THIS_COMPUTER,
        models=READER_MODELS,
        # Its own lines are the page's: the Check tab marks them without a second reading.
        line_places=True,
        page_output="colour",
        retired=("tesseract", "paddleocr"),
    ),
}

#: The engines the app offers, in the order a list shows them.
LOCAL_OCR_ENGINES: tuple[str, ...] = tuple(ENGINES)

#: Retired engine id -> the engine that reads those pages now, read off the declarations.
RETIRED_OCR_ENGINES: dict[str, str] = {
    old: info.id for info in ENGINES.values() for old in info.retired
}

#: The engine a settings file without ``ocr_engine`` means.
DEFAULT_OCR_ENGINE = ENGINE_OLLAMA


def engine_info(engine: object) -> EngineInfo | None:
    """Return what *engine* declares, or ``None`` when the name is no engine."""
    return ENGINES.get(engine) if isinstance(engine, str) else None


def reads_with_model(engine: object) -> bool:
    """Return whether *engine* reads a page with a vision model on the Ollama server.

    The one question the rules ask about an engine's kind: whether the teacher picks the model,
    whether a run waits for that server, and whether the page leaves this computer.
    """
    info = engine_info(engine)
    return info is not None and info.reads_with_model


def replacement_of(engine: str) -> str:
    """Return the engine that reads *engine*'s pages now: its replacement, or the id itself."""
    return RETIRED_OCR_ENGINES.get(engine, engine)


def engine_name(engine: str) -> str:
    """Return the name a teacher reads for *engine*: what it declares, else its id."""
    info = engine_info(engine)
    return info.name if info is not None else engine


def page_output(engine: str) -> str:
    """Return what the automatic preparation hands *engine*: ``"colour"`` or ``"gray"``.

    An engine the app does not know gets a gray page: the preparation is built before the
    settings are refused.
    """
    info = engine_info(engine)
    return info.page_output if info is not None else "gray"


def auto_identity(engine: str, page_steps: Sequence[str]) -> tuple[str, ...]:
    """Return what decides the pixels of a prepared page: version, output, available steps.

    Changes when the steps change (:data:`~.local_models.AUTO_VERSION`), when the engine wants
    another colour, and when the page models are downloaded or removed (*page_steps*) — so every
    one of those reads the stored pages again.
    """
    return (
        f"v{AUTO_VERSION}",
        page_output(engine),
        *(f"+{name}" for name in page_steps),
    )
