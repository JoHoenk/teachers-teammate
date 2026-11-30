"""Default LLM model names per provider and pipeline task.

This module is intentionally free of infrastructure dependencies so that
:mod:`teachers_teammate.config` can resolve model defaults without importing
from the infrastructure layer.  The Ollama defaults come from the domain model
catalog (``DEFAULT_WRITING_MODEL``) so there is a single source of truth for the model
name.  There is no OCR task: text recognition runs only on engines the user controls.
"""

from __future__ import annotations

from .domain.data_location import PROVIDER_OLLAMA
from .domain.model_catalog import DEFAULT_WRITING_MODEL
from .domain.stages import Stage

#: The tasks that send text to a model.  Proofreading and the content review ask the same
#: provider for the same kind of answer, so they share one table of defaults.
_TEXT_TASKS: tuple[Stage, ...] = (Stage.CORRECTION, Stage.EVALUATION)

#: The online defaults must answer the review JSON schema, so each of them supports
#: structured output.
_DEFAULT_MODELS: dict[str, str] = {
    PROVIDER_OLLAMA: DEFAULT_WRITING_MODEL,
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
    "google": "gemini-2.0-flash",
    "mistral": "mistral-small-latest",
    "mistral_eu": "mistral-small-latest",
    "cohere": "command-r-plus",
}


def default_model_for_task(provider: str, task: Stage | str) -> str:
    """Return the default model name for *provider* and pipeline *task*.

    Raises:
        ValueError: For a task no provider serves (text recognition) or a name no provider
            declares.  A fallback here would answer for a typo with another service's model.
    """
    if task not in _TEXT_TASKS:
        raise ValueError(f"no default model for task {task!r}")
    if provider not in _DEFAULT_MODELS:
        raise ValueError(f"no default model for provider {provider!r} at {task}")
    return _DEFAULT_MODELS[provider]
