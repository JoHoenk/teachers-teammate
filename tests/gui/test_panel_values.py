"""The panel's values answer without a widget."""

from __future__ import annotations

from pathlib import Path

import pytest

from teachers_teammate.config import Config
from teachers_teammate.gui._panel_values import PanelValues


def _values(input_dir: str) -> PanelValues:
    return PanelValues.defaults(lambda: input_dir)


def test_without_documents_only_the_lookup_config_can_be_had() -> None:
    """
    Given  values with no documents chosen
    When   a config is asked for
    Then   a run's config is refused, and the lookup config answers in its place
    """
    values = _values("")
    complete: list[Config] = []

    with pytest.raises(ValueError, match=r"\S"):
        values.to_config()

    assert values.folders_problem() is not None
    assert values.config_or_lookup(when_complete=complete.append) == values.lookup_config()
    assert complete == []


def test_complete_values_give_the_config_a_run_takes(tmp_path: Path) -> None:
    """
    Given  values with a documents folder and a results folder
    When   a config is asked for
    Then   it is the run's config, and the caller is told it is complete
    """
    values = _values(str(tmp_path))
    values["output"] = str(tmp_path / "out")
    complete: list[Config] = []

    config = values.config_or_lookup(when_complete=complete.append)

    assert config == values.to_config()
    assert complete == [config]


def test_the_review_does_not_run_without_proofreading(tmp_path: Path) -> None:
    """
    Given  values with the content review ticked and proofreading off
    When   the config is built
    Then   the review is off in the config and the tick stays in the values
    """
    values = _values(str(tmp_path))
    values["evaluation_enabled"] = True
    values["correction_enabled"] = False

    assert not values.lookup_config().review.enabled
    assert values["evaluation_enabled"] is True
