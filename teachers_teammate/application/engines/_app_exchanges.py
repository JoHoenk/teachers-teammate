"""The exchanges this app ships, by the id a profile or a spec names its exchange by.

A tool that measures an exchange of its own hands its table beside this one
(``{**APP_EXCHANGES, **TOOL_EXCHANGES}``), so which exchanges a caller can run is what that caller
passes and never what happens to be imported.  The table is read-only: no caller can drop the
exchange a profile points at.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from ...domain.proofreading.result import ExchangeKind
from ._exchanges import ExchangeFactory
from ._text_first import TextFirstExchange

APP_EXCHANGES: Mapping[str, ExchangeFactory] = MappingProxyType(
    {ExchangeKind.TEXT_FIRST.value: TextFirstExchange}
)
"""The app's own exchanges: the three-step text-first exchange, by its id."""
