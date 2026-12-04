"""The connections to a model: the ports the text engines send their requests over.

A proofreading and a content review reach a model through a
:class:`~teachers_teammate.application.ports.ModelPort`.  Which port a provider gets is decided
here, once, so both are sent the same way: the server's own API
(:class:`~.proofreading.ollama_port.OllamaPort`), or LangChain
(:class:`~.proofreading.langchain_port.LangChainPort`) for an online provider.

The adapter carries what every connection of one run shares — the run's Ollama client, the timeout
of a request and the chat models' builder — so a step asks for its own connection instead of
building one.  Opening a connection contacts no server.  Whether a request leaves this computer is
Privacy's question, not this adapter's.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..domain.providers import is_self_hosted, provider_info
from .proofreading.langchain_port import LangChainPort
from .proofreading.ollama_port import OllamaPort

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

    from ..application.ports import ModelPort
    from .ollama_client import OllamaClient

#: Builds the chat model of an online provider, with the key the app holds for it.
LlmBuilder = Callable[..., "BaseChatModel"]


@dataclass(frozen=True)
class ModelConnections:
    """The connections of one run or one comparison: it opens the port each stage asks for."""

    timeout: float
    """How long one request may wait for the server, in seconds."""
    ollama_client: OllamaClient
    """The run's client, so every stage sends through the one the run can stop."""
    build_llm: LlmBuilder
    """Builds the chat model of an online provider, with the key the app holds for it."""

    def open(self, provider: str, model: str, *, window: int, temperature: float) -> ModelPort:
        """Return the connection to *model* on *provider*.

        *window* is the context window a local model is asked for; a LangChain provider brings
        its own and ignores it.  *temperature* is the one this stage's requests use: a provider
        builds its model with it, so a stage with its own temperature gets its own connection.
        """
        if is_self_hosted(provider):
            return OllamaPort(self.ollama_client, model, timeout=self.timeout, num_ctx=window)
        return LangChainPort(
            self.build_llm(provider=provider, model=model, temperature=temperature),
            strict=self.strict_schema(provider),
        )

    def strict_schema(self, provider: str) -> bool:
        """Return whether *provider* answers the review schema only in its strict mode."""
        info = provider_info(provider)
        return info is not None and info.strict_json_schema
