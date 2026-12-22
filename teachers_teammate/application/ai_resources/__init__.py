"""The AI resources: the servers, their models and downloads, the advice and the setup plan.

One package answers what the app does to get, keep and choose AI resources, in seven parts:

* :mod:`._servers` — the Ollama server's memory and what it holds, :class:`OllamaServerService`
  and :class:`OllamaStatus`.
* :mod:`._providers` — the LLM providers, :class:`ProviderService`, and the models each offers,
  :class:`ProviderModels`.
* :mod:`._offers` — the list of AI services a picker shows, grouped by where each runs,
  :class:`ServiceOffers`.
* :mod:`._downloads` — the model downloads, :class:`AddonService`, and the engines of text
  recognition, :class:`ReaderService`.
* :mod:`._advice` — what this computer makes of a model, :class:`ModelRecommendationService`, and
  the context choice it answers.
* :mod:`._speed` — the measured speed of a model, :class:`SpeedEstimateService`, and the speed
  test it measures with.
* :mod:`._setup` — the first-start plan, :class:`SetupService` and what it plans with.

The insides are private modules.  What a caller names is here, so the parts can move inside the
package without a caller following.  A part only the composition root assembles is exported too —
the speed test and what it is built from, the setup service, the conditions a measurement is taken
under — and no window, command or tool names one.  What this package needs from the rest of the
application — Privacy, the correction options — it takes by the constructor, so no private module
reaches into another component's files.
"""

from __future__ import annotations

from ._advice import ModelRecommendationService
from ._downloads import AddonService, ReaderService
from ._models import ProviderModels
from ._offers import ServiceOffer, ServiceOffers, ServicePlace
from ._providers import ProviderService
from ._servers import OllamaServerService, OllamaStatus
from ._setup import (
    DownloadKind,
    HandIn,
    LocalModelChoices,
    ModelChoice,
    PlannedDownload,
    PlannedStep,
    PrivacyCase,
    ProofreadingPlace,
    SetupAnswers,
    SetupPlan,
    SetupService,
    ThisComputer,
)
from ._speed import (
    CLASS_SET_FILES,
    MeasuringConditions,
    SpeedChoices,
    SpeedEstimateService,
    SpeedSummary,
    StepEstimate,
    UnmeasuredStep,
)
from ._speed_test import SpeedTest, SpeedTestParts, windows_of

# The API, in the six parts the docstring names: the constants, the classes, the functions.
__all__ = [
    "CLASS_SET_FILES",
    "AddonService",
    "DownloadKind",
    "HandIn",
    "LocalModelChoices",
    "MeasuringConditions",
    "ModelChoice",
    "ModelRecommendationService",
    "OllamaServerService",
    "OllamaStatus",
    "PlannedDownload",
    "PlannedStep",
    "PrivacyCase",
    "ProofreadingPlace",
    "ProviderModels",
    "ProviderService",
    "ReaderService",
    "ServiceOffer",
    "ServiceOffers",
    "ServicePlace",
    "SetupAnswers",
    "SetupPlan",
    "SetupService",
    "SpeedChoices",
    "SpeedEstimateService",
    "SpeedSummary",
    "SpeedTest",
    "SpeedTestParts",
    "StepEstimate",
    "ThisComputer",
    "UnmeasuredStep",
    "windows_of",
]
