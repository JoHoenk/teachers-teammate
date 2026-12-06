"""One spec per job, built from the settings a run, a comparison or a tool holds.

The settings are the teacher's; the spec is what the engines are asked.  Building one contacts no
server and reads no file, so a caller can compare two specs, or ask what a job would send, without
a model being there.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...domain.correction_policy import CorrectionOutput
from ...domain.engine_specs import ProofreadSpec, ReadSpec, ReviewSpec, steps_of

if TYPE_CHECKING:
    from ...config import Config
    from ...domain.context_budget import RunWindows


def proofread_spec(config: Config, windows: RunWindows, *, online: bool) -> ProofreadSpec:
    """Return the proofreading spec of *config*, over the context windows of *windows*.

    *online* says whether the requests leave this computer; the caller works it out from the
    provider, the model and the server's address (:func:`~teachers_teammate.domain.data_location.
    llm_stage_location`), so the retries and the privacy badge agree.
    """
    profile = config.proofreading.profile
    return ProofreadSpec(
        provider=config.proofreading.provider,
        model=config.proofreading.effective_model,
        profile=profile,
        steps=steps_of(
            review=config.proofreading.output_mode != CorrectionOutput.TEXT,
            unclear=profile.unclear_check,
        ),
        level=config.proofreading.level,
        explanation_language=config.proofreading.explanation_language,
        teacher_notes=config.proofreading.notes,
        language=config.language,
        window=windows.proofreading,
        online=online,
    )


def review_spec(config: Config, windows: RunWindows) -> ReviewSpec:
    """Return the content-review spec of *config*, over the context windows of *windows*."""
    return ReviewSpec(
        provider=config.review.provider,
        model=config.review.effective_model,
        prompt=config.review.prompt,
        temperature=config.review.temperature,
        think=config.review.think,
        window=windows.evaluation,
    )


def read_spec(config: Config) -> ReadSpec:
    """Return the reading spec of *config*: the engine, the model files, and the preparation."""
    ocr = config.ocr
    return ReadSpec(
        engine=ocr.engine,
        model=ocr.model,
        recipe=ocr.recipe,
        language=config.language,
        timeout=config.ocr_timeout,
        temperature=ocr.temperature,
    )
