"""The composition root of the tools: the app's engines, readers and server.

A tool asks a model the way a teacher's run asks it, so what it measures is what the teacher's run
sends: the engines are the app's own, built here instead of in ``composition.py``
because a measurement needs the text engines alone.  Importing the run's services would load the
document writers and the GUI parts a tool never touches; the readers are imported only where a tool
builds them (:func:`tool_page_ports`), so a tool that reads no page starts without them.

The client and the server service are built here too, so a tool asks a server through the service
the app asks it through and hears a request's figures as the domain's own value, instead of driving
an adapter itself.  The files a tool handles are ``tool_files``'s, which loads no engine.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import functools
from typing import TYPE_CHECKING, Any

from .application import ports
from .application.ai_resources import OllamaServerService
from .application.data_flow import llm_online
from .application.engines import (
    EngineSinks,
    ExchangeFactory,
    ExchangeParts,
    PagePorts,
    TextEngines,
    reading_refusal,
)
from .application.ports import (
    InstalledModelFiles,
    ModelPort,
    NotationReader,
    PagePreparer,
    PageReader,
)
from .domain.context_budget import BASE_NUM_CTX, RunWindows
from .domain.providers import OLLAMA_PROVIDER, provider_info
from .domain.request_figures import RequestFigures
from .infrastructure import llm_factory
from .infrastructure.model_connections import ModelConnections
from .infrastructure.ocr_formats import OcrOutputPostprocessor
from .infrastructure.ollama_client import WARMUP_ANSWER_TOKENS, WARMUP_PROMPT, OllamaClient
from .infrastructure.ollama_discovery import OllamaDiscovery
from .infrastructure.ollama_host import ollama_server
from .infrastructure.ollama_install import OllamaProgramOnDisk
from .infrastructure.ollama_request import ChatStats
from .infrastructure.ollama_server_client import OllamaServerClient

if TYPE_CHECKING:
    from pathlib import Path

    from .domain.engine_specs import ReadSpec
    from .domain.page_preparation import PreparationRecipe, PreparedPage
    from .infrastructure.ppocr.detect import DetectorSettings

WrapPort = Callable[[str, ModelPort], ModelPort]
"""``wrap(model, port) -> port``: what a tool puts around every connection of its run."""

PortFor = Callable[[str], ModelPort]
"""``(model) -> the connection to it``: how a check asks one model."""

Figures = Callable[[RequestFigures], None]
"""``(figures)``: what one answer of the model a tool measures cost, as the server reported it."""


def tool_connections(
    ollama_url: str, *, client: OllamaClient | None = None, timeout: float = 120.0
) -> ModelConnections:
    """Return the connections a tool opens its model ports with: the app's own adapter.

    Args:
        ollama_url: The server the tool measures.
        client: The tool's own client, when it records what it sends; ``None`` builds the app's.
        timeout: Seconds one request may take.
    """
    return ModelConnections(
        timeout=timeout,
        ollama_client=client or OllamaClient(ollama_url),
        # A tool holds no keys: an online model is built with none.
        build_llm=functools.partial(llm_factory.build_llm, api_key=""),
    )


def tool_reading_client(ollama_url: str) -> OllamaClient:
    """Return the client a tool reads pages with: the app's own, so a tool imports no adapter.

    A page is read through the app's client, not a model port; what an answer cost reaches the
    tool as the engines' figures (:func:`tool_engines`), never through a sink of the client's.
    Opening a client contacts no server.
    """
    return OllamaClient(ollama_url)


def tool_servers() -> OllamaServerService:
    """Return the app's server service: what a server has, what a model can do, its pulls.

    A tool asks a server what it holds and what a model can do through the service the app asks
    it through, over the app's own adapter, so both get the same answers.
    """
    return OllamaServerService(
        server=OllamaServerClient(OllamaClient),
        program=OllamaProgramOnDisk(),
        discovery=OllamaDiscovery(),
        locate=ollama_server,
    )


@dataclass(frozen=True)
class ToolRequests:
    """One request a tool sends of its own, and what the server reported of it.

    A measurement asks what a run never asks — a warm-up with the tool's own options, or one short
    text whose figures are a model's speed — so the app's client sends it and the tool hears the
    domain's ``RequestFigures``, never the adapter's own statistics.
    """

    url: str
    """The server the tool measures."""

    def __call__(
        self,
        model: str,
        prompt: str,
        *,
        options: Mapping[str, float | int] | None = None,
        think: bool | str | None = False,
        timeout: float,
    ) -> RequestFigures:
        """Send *prompt* to *model* and return what its answer cost, waiting *timeout* seconds.

        A cut-off answer is returned, not raised: its figures are what tells a measurement that
        the model ran out of room.
        """
        _text, stats = OllamaClient(self.url).chat_with_stats(
            model,
            prompt,
            options=dict(options or {}),
            think=think,
            timeout=timeout,
        )
        return stats.figures(model=model)

    def warm_up(
        self,
        model: str,
        *,
        options: Mapping[str, float | int] | None = None,
        timeout: float,
    ) -> None:
        """Load *model* with the app's one-token request, so a measurement carries no load.

        *options* are the tool's own, added to the app's; a processor-only measurement keeps the
        model off the card with them.
        """
        self(
            model,
            WARMUP_PROMPT,
            options={"num_predict": WARMUP_ANSWER_TOKENS, **(options or {})},
            timeout=timeout,
        )


def tool_requests(ollama_url: str) -> ToolRequests:
    """Return how a tool sends a request of its own and hears what it cost."""
    return ToolRequests(ollama_url)


@dataclass(frozen=True)
class SentChat:
    """One request as the app's client was asked to send it."""

    system: str
    prompt: str
    format: dict | str | None
    think: bool | str | None
    options: Mapping[str, float | int]


AnswerChat = Callable[[SentChat], str]
"""``(sent) -> text``: how a capture answers a request; it raises what the client raises."""


def tool_capture_engines(
    answer: AnswerChat,
    *,
    exchanges: Mapping[str, ExchangeFactory],
    window: int,
    timeout: float,
) -> TextEngines:
    """Return the app's engines over a client that sends nothing: *answer* gets every request.

    The connections and ports are the app's own, so what is captured is what a measured run sends.

    Args:
        answer: ``(sent) -> text``: what answers every captured request.
        exchanges: The exchanges the engines may build
            (:data:`~tools.evaluation.run.app_corrector.ENGINE_EXCHANGES` for a measuring tool).
        window: The context window a local model is asked for, in tokens.
        timeout: Seconds one request may wait for its first token.
    """
    return tool_engines(
        _UNSENT_URL,
        client=_UnsentClient(answer),
        exchanges=exchanges,
        timeout=timeout,
        window=window,
    )


def tool_page_ports(
    ollama_url: str,
    *,
    client: OllamaClient,
    store: InstalledModelFiles,
    settings: DetectorSettings | None = None,
    options: Mapping[str, float | int] | None = None,
    page_reader: PageReader | None = None,
) -> PagePorts:
    """Return how a tool reads a page: the app's readers, met through the app's privacy rule.

    A measured run knows its pages' preparation itself (``ocr_eval``'s presets prepare a page
    before it is read), so its specs name no recipe; a spec that names one is refused rather
    than prepared twice.

    Args:
        ollama_url: The server the tool measures, for the privacy rule.
        client: The client the vision model is read through.
        store: Where the built-in reader's model files are.
        settings: The built-in reader's detector, for a tool that measures other numbers than
            the app's; ``None`` reads with the app's own.
        options: The options a page's request carries besides the app's; ``None`` sends what a
            run sends.
        page_reader: Stands in for every engine's reader (a test's); ``None`` builds the app's.
    """
    return PagePorts(
        preparer=_prepared_by_the_tool(),
        readers=_app_readers(
            client=client,
            store=store,
            settings=settings,
            options=options,
            page_reader=page_reader,
        ),
        refusal=lambda spec: reading_refusal(
            spec.engine,
            spec.model,
            locate=ollama_server,
            ollama_url=ollama_url,
            recognition=True,
        ),
    )


def tool_providers() -> ports.ProviderPlugins:
    """Return the online services as the app asks them for their models: its own plug-ins."""
    return llm_factory.LlmFactoryProviders()


def _app_readers(
    *,
    client: OllamaClient,
    store: InstalledModelFiles,
    settings: DetectorSettings | None,
    options: Mapping[str, float | int] | None,
    page_reader: PageReader | None,
) -> dict[str, Callable[[ReadSpec], PageReader]]:
    """Return the app's reader of each engine, over the tool's setup."""
    # The recogniser's OpenCV and the document writer's python-docx take seconds to load.
    from .composition import page_readers  # noqa: PLC0415

    return page_readers(
        client=client, store=store, settings=settings, options=options, page_reader=page_reader
    )


def tool_notation() -> NotationReader:
    """Return the notation reader a run reads a model's answer with."""
    return OcrOutputPostprocessor()


def tool_engines(
    ollama_url: str,
    *,
    exchanges: Mapping[str, ExchangeFactory],
    client: OllamaClient | None = None,
    timeout: float = 120.0,
    window: int = BASE_NUM_CTX,
    wrap: WrapPort | None = None,
    pages: PagePorts | None = None,
    figures: Figures | None = None,
) -> TextEngines:
    """Return the text engines an evaluation tool measures with.

    The window is one number: a tool measures one setup at a time, and a window picked from this
    computer's hardware would make two measurements incomparable.  The engines read no pages.

    Args:
        ollama_url: The server the tool measures.
        exchanges: The exchanges the engines may build
            (:data:`~tools.evaluation.run.app_corrector.ENGINE_EXCHANGES` for a measuring tool,
            :data:`~teachers_teammate.application.engines.APP_EXCHANGES` for one that runs the
            app's own).
        client: The tool's own client, when it records what it sends; ``None`` builds the app's.
        timeout: Seconds one request may wait for its first token.
        window: The context window a local model is asked for, in tokens.
        wrap: ``wrap(model, port) -> port``; every connection a run opens goes through it, which is
            how a tool keeps what its requests cost without a second way to send one.
        pages: How a tool reads a page (:func:`tool_page_ports`); ``None`` for engines that read
            no pages, whose :meth:`~.application.engines.TextEngines.reader` refuses.
        figures: What every page read cost, for a tool that measures a reading; ``None`` drops
            the figures.
    """
    return engines_over(
        _wrapped(tool_connections(ollama_url, client=client, timeout=timeout), wrap),
        exchanges=exchanges,
        pages=pages,
        figures=figures,
        online=functools.partial(
            llm_online,
            ollama_url=ollama_url,
            provider_info=provider_info,
            locate=ollama_server,
        ),
        window=window,
    )


def tool_ports(engines: TextEngines, *, window: int) -> PortFor:
    """Return how a tool asks one model: the engines' connection to it, opened by its tag.

    A check of one model sends the app's own exchange over this, so the connection, its window and
    its timeouts are the ones a run uses.
    """

    def port_for(model: str) -> ModelPort:
        return engines.connection(provider=OLLAMA_PROVIDER, model=model, window=window)

    return port_for


def _wrapped(connections: ports.ModelConnections, wrap: WrapPort | None) -> ports.ModelConnections:
    """Return *connections* with *wrap* around every port it opens, or *connections* itself."""
    if wrap is None:
        return connections
    return _WrappedConnections(connections, wrap)


@dataclass(frozen=True)
class _WrappedConnections:
    """One run's connections, with the tool's wrapper around each port they open."""

    inner: ports.ModelConnections
    wrap: WrapPort

    def open(self, provider: str, model: str, *, window: int, temperature: float) -> ModelPort:
        """Return the connection to *model*, wrapped."""
        return self.wrap(
            model, self.inner.open(provider, model, window=window, temperature=temperature)
        )


_UNSENT_URL = "http://capture.invalid"
"""The address of a client that sends nothing; building a client contacts no server."""


class _UnsentClient(OllamaClient):
    """Answers every chat request at once, from the tool, without a server."""

    def __init__(self, answer: AnswerChat) -> None:
        super().__init__(_UNSENT_URL)
        self._answer = answer

    def chat_with_stats(self, model: str, prompt: str, **request: Any) -> tuple[str, ChatStats]:
        """Hand the request to the tool and return its answer."""
        del model  # one answer for every model
        sent = SentChat(
            system=request["system"],
            prompt=prompt,
            format=request["format"],
            think=request["think"],
            options=dict(request["options"] or {}),
        )
        return self._answer(sent), ChatStats()


class _PreparedByTheTool:
    """The tools' own preparation: a page arrives here already prepared, or as the app gives it."""

    def prepare(self, image: Path, recipe: PreparationRecipe) -> PreparedPage:  # noqa: ARG002  # the shape of the port
        """Refuse a spec that names a preparation: a measured run prepares its pages itself.

        Raises:
            RuntimeError: always; the tools read the image their presets prepared.
        """
        raise RuntimeError("an evaluation tool prepares its own pages before it reads one")


def _prepared_by_the_tool() -> PagePreparer:
    """Return the preparer of a tool's page ports: the tools prepare their pages themselves."""
    return _PreparedByTheTool()


def engines_over(
    connections: ports.ModelConnections,
    *,
    exchanges: Mapping[str, ExchangeFactory],
    online: Callable[[str, str], bool],
    window: int,
    pages: PagePorts | None = None,
    figures: Figures | None = None,
) -> TextEngines:
    """Return the tools' text engines over *connections*: the ones a capture hands in, too.

    The protocol fingerprint opens its recording port through here, so what it captures is built
    exactly as a measured run builds it.
    """
    return TextEngines(
        connections=connections,
        online=online,
        exchange_parts=ExchangeParts(exchanges=exchanges, notation=tool_notation()),
        windows=RunWindows(proofreading=window, evaluation=window),
        sinks=EngineSinks(figures=figures),
        pages=pages,
    )
