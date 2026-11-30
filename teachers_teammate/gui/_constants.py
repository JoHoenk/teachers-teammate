"""Shared constants and small pure helpers for the GUI.

What a colour means lives in ``_theme``; this module keeps the choices a picker offers.
"""

from __future__ import annotations

from ..domain.name_models import FALLBACK_SPACY_MODEL, SPACY_MODELS
from ..texts.setup import name_model_choice, name_model_multilingual

# spaCy NER models offered for download, as (label, package name) pairs.
# Shared by the addon installer and downloads dialogs.  Built from the one table in
# `domain/name_models.py`, so a language that leaves it leaves this list too.
_SPACY_MODEL_CHOICES: list[tuple[str, str]] = [
    (name_model_choice(language, model), model) for language, model in SPACY_MODELS.items()
] + [(name_model_multilingual(FALLBACK_SPACY_MODEL), FALLBACK_SPACY_MODEL)]
