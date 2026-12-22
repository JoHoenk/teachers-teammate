"""The name-detection models spaCy loads, and where they are: model files, not packages.

The table of which model belongs to which language is :mod:`teachers_teammate.domain.name_models`;
this module adds what needs the model folder and the import system: which of them are there, and
loading one from the folder the model store keeps it in.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..domain.name_models import NAME_MODELS
from ..exceptions import ModelMissingError
from ..messages import name_model_missing

if TYPE_CHECKING:
    from ..application.ports import InstalledModelFiles, NameHider
    from ..domain.anonymization import AnonymizerConfig


def load_pipelines(
    store: InstalledModelFiles, primary_model: str, secondary_model: str | None
) -> tuple[Any, Any | None]:
    """Import spaCy, switch it to the GPU and load the two name detection models.

    The one place spaCy is imported and a model is loaded.  A model is a folder
    (``spacy.load(path)``), because that is how it ships and how the store downloads it.

    Raises:
        ModelMissingError: a model the settings name is not there.
    """
    import spacy  # noqa: PLC0415  # loading it takes a second, and not every run hides names

    spacy.prefer_gpu()
    primary = spacy.load(_folder_of(store, primary_model))
    if secondary_model is None:
        return primary, None
    return primary, spacy.load(_folder_of(store, secondary_model))


def _folder_of(store: InstalledModelFiles, model: str) -> Path:
    """Return the folder spaCy loads *model* from.

    Raises:
        ModelMissingError: the model is not one the app pins, or its files are not there.
    """
    pinned = NAME_MODELS.get(model)
    if pinned is None or not store.is_installed(pinned):
        raise ModelMissingError(name_model_missing(model))
    return store.folder_of(pinned)


class SpacyModels:
    """The name-detection models name detection loads, and where they come from.

    Each method looks its function up by name when it is called, so a test that patches one of
    them changes what this object answers, and a model downloaded while the app runs is seen
    without a restart (the store reads the folder it was unpacked into).
    """

    def __init__(self, store: InstalledModelFiles) -> None:
        self._store = store

    def installed(self) -> list[str]:
        """Return the sorted names of the name-detection models the store holds."""
        return sorted(
            name for name, model in NAME_MODELS.items() if self._store.is_installed(model)
        )

    def load(self, primary_model: str, secondary_model: str | None) -> tuple[Any, Any | None]:
        """Return the two pipelines, loaded by :func:`load_pipelines`."""
        return load_pipelines(self._store, primary_model, secondary_model)

    def anonymizer(self, language: str, config: AnonymizerConfig | None = None) -> NameHider:
        """Return an anonymizer for *language*, loaded from the models *config* names.

        Raises:
            ModelMissingError: a model the settings name is not there.
        """
        from .anonymizer import SpacyAnonymizer  # noqa: PLC0415  # spaCy costs a second to load

        return SpacyAnonymizer(language, config, models=self)
