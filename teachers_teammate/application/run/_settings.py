"""The settings a run announces: the facts of its opening block, as the run met them.

The words are ``texts/report.py``'s; here a run resolves its config into the values an event
carries, so nothing but facts crosses the layers.
"""

from __future__ import annotations

from ...config import Config
from ...domain.run_events import RunSettings
from ...run_rules import uses_ollama


def settings_of(config: Config) -> RunSettings:
    """Return what *config* asks of this run, as its opening event states it."""
    proofreading = config.correction_enabled
    review = config.evaluation_enabled
    return RunSettings(
        recognition=config.recognition_enabled,
        engine=config.ocr.engine,
        model=config.ocr.model,
        preprocess=str(config.ocr.preprocess_method),
        language=config.language,
        ollama_url=config.ollama_url if uses_ollama(config) else None,
        input_dir=config.input_dir.resolve(),
        output_dir=config.output_dir.resolve(),
        recursive=config.recursive,
        debug=config.debug,
        correction=(
            (config.correction_provider, config.effective_correction_model)
            if proofreading
            else None
        ),
        anonymization=config.anonymization_enabled,
        evaluation=(
            (config.evaluate_provider, config.effective_evaluate_model) if review else None
        ),
        docx_format=config.docx_format if config.docx_enabled else None,
        text_files=(config.text_enabled, config.text_anonymized_enabled),
    )
