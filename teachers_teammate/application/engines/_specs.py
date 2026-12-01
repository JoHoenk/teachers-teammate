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
    profile = config.correction_profile
    return ProofreadSpec(
        provider=config.correction_provider,
        model=config.effective_correction_model,
        profile=profile,
        steps=steps_of(
            review=config.correction_output != CorrectionOutput.TEXT,
            unclear=profile.unclear_check,
        ),
        level=config.correction_level,
        explanation_language=config.explanation_language,
        teacher_notes=config.correction_notes,
        language=config.language,
        window=windows.proofreading,
        online=online,
    )


def review_spec(config: Config, windows: RunWindows) -> ReviewSpec:
    """Return the content-review spec of *config*, over the context windows of *windows*."""
    return ReviewSpec(
        provider=config.evaluate_provider,
        model=config.effective_evaluate_model,
        prompt=config.evaluate_prompt,
        temperature=config.evaluate_temperature,
        think=config.evaluate_think,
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
