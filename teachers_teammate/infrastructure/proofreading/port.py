"""The connection to a model, behind one port.

An exchange asks for a step; a port sends it.  The two vary independently: the same exchange
runs on a local Ollama server and on an online provider, and the same connection serves every
step of every exchange.  A port returns what the model said and how the request ended — never a
domain result — so the exchange alone decides what an answer means.

Two adapters stand behind it: :class:`~.ollama_port.OllamaPort` for a local or school server, and
:class:`~.langchain_port.LangChainPort` for an online provider.  The Ollama port is the one that
knows the context window (:meth:`ModelPort.window`); a LangChain provider manages its own, so it
returns ``None`` and the runner skips the window checks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from ...domain.context_budget import ContextBudget
from ...domain.proofreading.result import FailureKind, StepName
from ...texts.review import correction_failed

if TYPE_CHECKING:
    from pydantic import BaseModel


@dataclass(frozen=True)
class StepRequest:
    """One request of one step: the messages, the answer shape, and how to send it."""

    step: StepName
    system: str
    user: str
    schema: type[BaseModel] | None = None
    """The answer shape of a structured step; ``None`` asks for plain text."""
    temperature: float = 0.0
    think: bool | str = False
    options: tuple[tuple[str, float], ...] = ()
    """Sampling values besides the temperature (the step's profile); empty: the tag decides."""
    answer_factor: float = 1.0
    """How long the answer is compared with the request: the window check and the timeout."""
    answer_tokens: int | None = None
    """How many tokens the answer may take; ``None`` — as many as the request, which is the
    proofreading shape.  A content review passes a short fixed allowance."""
    repairable: bool = True
    """Whether an answer that does not match the schema is worth one repair request."""
    failed: Callable[[BaseException], str] = correction_failed
    """Words the warning of a request that failed in transport; a content review words its own."""


@dataclass(frozen=True)
class PortAnswer:
    """What one request returned: the answer, how it ended, and what it cost."""

    raw: str = ""
    """The answer text, as the model wrote it (empty when it wrote nothing usable)."""
    failure: FailureKind = ""
    error: str = ""
    """For ``transport``, the complete warning to show; otherwise the reason, for the model."""
    parsed: object | None = None
    """The answer the provider already validated, when it did; the runner uses it as it is."""
    prompt_tokens: int | None = None
    answer_tokens: int | None = None
    seconds: float = 0.0


class ModelPort(Protocol):
    """One connection to a model, as the steps of an exchange see it."""

    def ask_text(self, req: StepRequest) -> PortAnswer:
        """Send *req* and return the plain-text answer."""
        ...

    def ask_structured(self, req: StepRequest) -> PortAnswer:
        """Send *req* and return the answer to its schema."""
        ...

    def window(self) -> ContextBudget | None:
        """Return the context window this port enforces, or ``None`` when the provider does."""
        ...
