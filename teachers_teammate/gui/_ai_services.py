"""The services an AI-service list asks: which services there are, and what each one costs.

The section that picks a service and a model for one step, and the hint line under an Ollama
model combo, ask the same few services; this group is what both are handed.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..application.ai_resources import (
    ModelRecommendationService,
    ProviderModels,
    ProviderService,
    ServiceOffers,
    SpeedEstimateService,
)
from ..application.api_keys import ApiKeys
from ..application.data_flow import DataFlowService


@dataclass(frozen=True)
class AiServices:
    """Every AI service, with its key and where it runs, and what a model is rated for."""

    providers: ProviderService
    """The LLM providers: what each is, and what it needs."""
    models: ProviderModels
    """The models each provider offers, and the list kept for an online one."""
    offers: ServiceOffers
    """The same providers as a picker lists them: each one's place, and what it still needs."""
    keys: ApiKeys
    """The API keys of the online AI services, as the rows beside a service hold them."""
    data_flow: DataFlowService
    """Where each service processes the text, and what every step would use."""
    recommendations: ModelRecommendationService
    """Hardware detection, model classification and the ratings a picker sorts by."""
    speeds: SpeedEstimateService
    """The speed test and the estimates a hint line shows under a model."""
