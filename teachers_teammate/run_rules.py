"""Rules a whole run follows, read off the settings and the computer.

The context windows a run gives the models it talks to, and which of them live on an Ollama
server.  A rule here takes the ``Config`` and returns a value: no I/O, no sentence, so every
caller — the run, the cache keys, the banner — reads the same answer.
"""

from __future__ import annotations

from .config import Config
from .domain.context_budget import BASE_NUM_CTX, RunWindows, stage_windows
from .domain.hardware_profile import HardwareDetection
from .domain.ocr_engines import reads_with_model
from .domain.providers import is_self_hosted


def resolve_run_windows(config: Config, hardware: HardwareDetection | None) -> RunWindows:
    """Return the context windows of a run, resolved once from the settings and the computer.

    The window is a property of the computer and the models, not of the file, so it is
    resolved once and passed down: a window that changed per file would make Ollama reload the
    model for every file.  Each stage is sized from its own provider and model; an online
    provider brings its own window, which the app does not set.  *hardware* is ``None`` when
    the computer is not known, which keeps the base window.  The rules live in
    :func:`~teachers_teammate.domain.context_budget.stage_windows`.
    """
    return stage_windows(
        config.proofreading.context,
        proofreading_model=config.proofreading.effective_model,
        evaluation_model=config.review.effective_model,
        proofreading_local=is_self_hosted(config.proofreading.provider),
        evaluation_local=is_self_hosted(config.review.provider),
        evaluation_runs=config.review_runs,
        card_gb=hardware.card_gb if hardware is not None else None,
    )


def window_of_model(config: Config, windows: RunWindows, tag: str) -> int:
    """Return the largest window a run gives the Ollama model *tag*.

    A model that only reads scans keeps the base window: OCR requests do not set one.
    """
    sizes = [BASE_NUM_CTX]
    if (
        config.proofreading.enabled
        and is_self_hosted(config.proofreading.provider)
        and config.proofreading.effective_model == tag
    ):
        sizes.append(windows.proofreading)
    if (
        config.review_runs
        and is_self_hosted(config.review.provider)
        and config.review.effective_model == tag
    ):
        sizes.append(windows.evaluation)
    return max(sizes)


def proofreads_on_server(config: Config) -> bool:
    """Return whether the proofreading runs on an Ollama server.

    Such a run waits for that server, and starts the clock of its first step at the model's first
    token rather than at the request.
    """
    return config.proofreading.enabled and is_self_hosted(config.proofreading.provider)


def uses_ollama(config: Config) -> bool:
    """Return whether any enabled stage of *config* talks to an Ollama server."""
    return (
        (config.recognition_enabled and reads_with_model(config.ocr.engine))
        or (config.proofreading.enabled and is_self_hosted(config.proofreading.provider))
        or (config.review_runs and is_self_hosted(config.review.provider))
    )


def ollama_models(config: Config) -> tuple[str, ...]:
    """Return the Ollama models the enabled stages of *config* read and write with."""
    models: list[str] = []
    if config.recognition_enabled and reads_with_model(config.ocr.engine) and config.ocr.model:
        models.append(config.ocr.model)
    if proofreads_on_server(config):
        model = config.proofreading.effective_model or ""
        if model and model not in models:
            models.append(model)
    if config.review_runs and is_self_hosted(config.review.provider):
        model = config.review.effective_model or ""
        if model and model not in models:
            models.append(model)
    return tuple(models)
