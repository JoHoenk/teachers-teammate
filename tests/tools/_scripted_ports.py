"""The app's own connections over a scripted client: what a check sends through in a test.

A check no longer has a chat seam of its own: it asks the app's engines for a connection to a
model, and the engines ask the client.  A test hands in a scripted client where the app's client
would be (:func:`teachers_teammate.tool_composition.tool_engines`), so the request a
check builds, its window and its timeouts are the app's while nothing leaves the machine.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from teachers_teammate.domain.context_budget import BASE_NUM_CTX
from teachers_teammate.tool_composition import PortFor, tool_engines, tool_ports
from tools.evaluation.run.app_corrector import ENGINE_EXCHANGES

if TYPE_CHECKING:
    from teachers_teammate.infrastructure.ollama_client import OllamaClient

_SCRIPTED_URL = "http://scripted.invalid"
"""The server of a test: the scripted client answers, and nothing is ever sent there."""


def ports_over(client: object, *, window: int = BASE_NUM_CTX, timeout: float = 120.0) -> PortFor:
    """Return how a check asks one model: the app's connection over *client*, the scripted one."""
    engines = tool_engines(
        _SCRIPTED_URL,
        exchanges=ENGINE_EXCHANGES,
        client=cast("OllamaClient", client),
        timeout=timeout,
        window=window,
    )
    return tool_ports(engines, window=window)


__all__ = ["ports_over"]
