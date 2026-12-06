"""Ask for this computer's card before the cache keys of a queued file are worked out."""

from __future__ import annotations

from collections.abc import Callable

from ..application.ai_resources import ModelRecommendationService
from ..config import Config
from ._background import LatestTask


def ensure_hardware_known(
    recommendations: ModelRecommendationService,
    config: Config,
    task: LatestTask,
    when_detected: Callable[[], None],
) -> None:
    """Probe this computer in the background when the cache keys need to know the card.

    With "My computer" on a local server, the context window a run uses — and so the cache key of
    its results — depends on the card.  Until this computer has been probed the keys are worked
    out for the base window; once it has, *when_detected* shows the queue again with the real
    ones.  The probe never runs on the GUI thread.
    """
    if (
        recommendations.cached_hardware_profile(config.hardware_profile, config.ollama_url)
        is not None
    ):
        return

    def detect() -> object:
        return recommendations.detect_hardware(config.ollama_url)

    def done(_result: object, error: BaseException | None) -> None:
        # A failed probe keeps the base window; asking again would only fail again.
        if error is None:
            when_detected()

    task.submit(detect, done)
