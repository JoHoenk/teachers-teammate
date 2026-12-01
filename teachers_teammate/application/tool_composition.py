"""What a tool asks through: the text engines it measures with, and the online services.

A tool asks a model the way a teacher's run asks it, so what it measures is what the teacher's run
sends: the engines are the app's own, built here instead of in ``composition.py`` because a
measurement needs the text engines alone.  Importing the run's services would load the readers, the
document writers and the GUI parts a tool never touches.
"""

from __future__ import annotations

from collections.abc import Callable
import functools

from ..domain.context_budget import BASE_NUM_CTX, RunWindows
from ..domain.providers import provider_info
from ..infrastructure import llm_factory
from ..infrastructure.model_connections import ModelConnections
from ..infrastructure.ocr_formats import OcrOutputPostprocessor
from ..infrastructure.ollama_client import OllamaClient
from ..infrastructure.ollama_host import ollama_server
from . import ports
from .data_flow import llm_online
from .engines import EngineSinks, TextEngines
from .ports import NotationReader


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


def tool_providers() -> ports.ProviderPlugins:
    """Return the online services as the app asks them for their models: its own plug-ins."""
    return llm_factory.LlmFactoryProviders()


def tool_notation() -> NotationReader:
    """Return the notation reader a run reads a model's answer with."""
    return OcrOutputPostprocessor()


def tool_engines(
    ollama_url: str,
    *,
    client: OllamaClient | None = None,
    timeout: float = 120.0,
    window: int = BASE_NUM_CTX,
) -> TextEngines:
    """Return the text engines an evaluation tool measures with.

    The window is one number: a tool measures one setup at a time, and a window picked from this
    computer's hardware would make two measurements incomparable.  The engines read no pages.

    Args:
        ollama_url: The server the tool measures.
        client: The tool's own client, when it records what it sends; ``None`` builds the app's.
        timeout: Seconds one request may take.
        window: The context window a local model is asked for, in tokens.
    """
    return engines_over(
        tool_connections(ollama_url, client=client, timeout=timeout),
        online=functools.partial(
            llm_online,
            ollama_url=ollama_url,
            provider_info=provider_info,
            locate=ollama_server,
        ),
        window=window,
    )


def engines_over(
    connections: ports.ModelConnections, *, online: Callable[[str, str], bool], window: int
) -> TextEngines:
    """Return the tools' text engines over *connections*: the ones a capture hands in, too.

    The protocol fingerprint opens its recording port through here, so what it captures is built
    exactly as a measured run builds it.
    """
    return TextEngines(
        connections=connections,
        online=online,
        notation=tool_notation(),
        windows=RunWindows(proofreading=window, evaluation=window),
        sinks=EngineSinks(reporter=_SilentReporter()),
        pages=None,
    )


class _SilentReporter:
    """A reporter that says nothing: a tool prints its own progress."""

    def status(self, line: str) -> None:
        """Drop a progress line."""

    def warn(self, line: str) -> None:
        """Drop a warning line."""

    def error(self, line: str) -> None:
        """Drop an error line."""
