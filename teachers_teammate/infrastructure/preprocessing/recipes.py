"""The list of steps the settings ask for, and the preparer that runs them on a page.

Two methods, nothing else:

* ``auto`` (the default) — the automatic preparation (:mod:`.auto`): the steps look at each
  page and act only where it needs them.
* ``none`` — "Original page": no step.  The file goes to the reader as it is, except that a
  photo's rotation tag is applied (see :class:`~.steps.StepPipeline`).

:class:`RecipePreparer` is the *PagePreparer* of a run: it holds the store and answers one page
per recipe, keeping one pipeline per recipe so the page models are loaded once, not per page.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ...domain.page_preparation import PreparationRecipe, PreparedPage
from ...domain.setting_values import PreprocessMethod
from ..onnx.store import ModelStore
from .auto import auto_steps
from .steps import Step, StepPipeline

if TYPE_CHECKING:
    from ...application.ports import InstalledModelFiles


def steps_for(recipe: PreparationRecipe, store: InstalledModelFiles) -> list[Step]:
    """Return the steps of *recipe*, in the order they run.

    *store* is where the page models are; the model steps of ``auto`` leave a page alone when
    their files are not there.
    """
    if recipe.method == PreprocessMethod.NONE:
        return []
    return auto_steps(recipe.engine, store)


@dataclass
class RecipePreparer:
    """The preparation a page gets before it is read: one recipe, one page, one store."""

    store: ModelStore
    tmp_dir: Path | None = None
    save_steps: bool = False
    _pipelines: dict[PreparationRecipe, StepPipeline] = field(default_factory=dict, init=False)

    def prepare(self, image: Path, recipe: PreparationRecipe) -> PreparedPage:
        """Return the page to read and the steps that were applied to it.

        Raises:
            PipelineInputError: the file cannot be read.
        """
        pipeline = self._pipelines.get(recipe)
        if pipeline is None:
            pipeline = StepPipeline(
                steps_for(recipe, self.store), tmp_dir=self.tmp_dir, save_steps=self.save_steps
            )
            self._pipelines[recipe] = pipeline
        path, steps = pipeline.preprocess(image)
        return PreparedPage(path=path, steps=tuple(steps))
