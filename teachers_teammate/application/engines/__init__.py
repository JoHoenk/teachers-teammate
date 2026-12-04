"""The text engines: one place that reads pages, proofreads a text and reviews what came of it.

Run, Comparison, the speed test and the evaluation tools ask this package, so the same work sends
the same requests.  What it offers: :class:`TextEngines` — the proofreader, the reviewer and the
reader of one run, each by spec — the preview of a page's preparation, the ports and sinks it is built with, the exchange registry a
plug-in registers at, the step runner an exchange sends its requests with, the places of a scan's
lines, and the exchange's part of a cache key.

The insides are private modules.  What a caller names is here, so the parts can move inside the
package without a caller following.  Some names are exported only because the run's modules in the
infrastructure and the tools still build these parts themselves;
``tests/architecture/test_component_apis.py`` lists them (``TRANSITIONAL``) so the list only
shrinks.
"""

from __future__ import annotations

from ...domain.proofreading.result import ExchangeKind
from ._additions import NOTHING_ADDED, JobAdditions
from ._chunking import ChunkingCorrector
from ._corrector import (
    ExchangeCorrector,
    exchange_cost,
    exchange_identity,
    exchange_prompts,
)
from ._engines import EngineSinks, PagePorts, TextEngines
from ._exchanges import (
    EXCHANGES,
    Exchange,
    ExchangeFactory,
    ExchangeResult,
    ProofreadContext,
    build_exchange,
    register_exchange,
)
from ._page_preview import PagePreview
from ._page_reading import DocumentRead, PageReadingService, reading_refusal
from ._proofread_text import (
    ProofreadOutcome,
    ProofreadText,
    SpeedSampler,
    hide_personal_info,
    names_left_hidden,
    restore_personal_info,
)
from ._runner import StepAnswer, StepRunner
from ._scan_places import PendingPlaces, ScanPlaces, opcodes
from ._text_first import TextFirstExchange

register_exchange(ExchangeKind.TEXT_FIRST.value, TextFirstExchange)

__all__ = [
    "EXCHANGES",
    "NOTHING_ADDED",
    "ChunkingCorrector",
    "DocumentRead",
    "EngineSinks",
    "Exchange",
    "ExchangeCorrector",
    "ExchangeFactory",
    "ExchangeResult",
    "JobAdditions",
    "PagePorts",
    "PagePreview",
    "PageReadingService",
    "PendingPlaces",
    "ProofreadContext",
    "ProofreadOutcome",
    "ProofreadText",
    "ScanPlaces",
    "SpeedSampler",
    "StepAnswer",
    "StepRunner",
    "TextEngines",
    "TextFirstExchange",
    "build_exchange",
    "exchange_cost",
    "exchange_identity",
    "exchange_prompts",
    "hide_personal_info",
    "names_left_hidden",
    "opcodes",
    "reading_refusal",
    "register_exchange",
    "restore_personal_info",
]
