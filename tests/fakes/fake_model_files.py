"""The model files of one test computer: what is there, and nothing else.

A run asks ``ModelFiles.missing`` before it keeps the places of a scan's lines (and before it reads
a page with the built-in reader), so a test says which files this computer has without a folder.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from teachers_teammate.domain.local_models import LocalModel


class FakeModelFiles:
    """:class:`~teachers_teammate.application.ports.ModelFiles` holding *installed*'s models.

    It downloads nothing and carries nothing: a test that reads no model asks only whether the
    files are there.
    """

    def __init__(self, installed: Iterable[LocalModel] = ()) -> None:
        #: The model files this computer has.
        self.installed = tuple(installed)
        #: Every list of models asked about, in the order asked.
        self.asked: list[tuple[LocalModel, ...]] = []

    def root(self) -> Path:
        """Return a folder no test writes to: these files are never read."""
        return Path("no-model-folder")

    def missing(self, models: Iterable[LocalModel]) -> list[LocalModel]:
        """Return the models of *models* this computer does not hold."""
        asked = tuple(models)
        self.asked.append(asked)
        return [model for model in asked if model not in self.installed]

    def is_installed(self, model: LocalModel) -> bool:
        """Return whether *model* is one of the files this computer has."""
        return model in self.installed

    def folder_of(self, model: LocalModel) -> Path:
        """Return the folder a model of these tests is read from: no test opens it."""
        return self.root() / model.repo / model.revision

    def file(self, model: LocalModel, name: str) -> Path:
        """Return one file of a model: no test opens it."""
        return self.folder_of(model) / name

    def is_bundled(self, models: Iterable[LocalModel]) -> bool:
        """Return whether the app carries every model of *models* itself: it carries none."""
        _ = models
        return False

    def download(
        self,
        models: Iterable[LocalModel],
        *,
        on_progress: object = None,
        cancel: object = None,
    ) -> None:
        """Download nothing: a run of these tests never downloads."""
        _ = (models, on_progress, cancel)
