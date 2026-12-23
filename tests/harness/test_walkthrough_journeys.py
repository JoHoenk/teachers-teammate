"""The journeys of the walk: what each one names, and how ``--journey`` chooses it.

A journey is the unit ``--journey`` takes and the result names: its own settings, documents, steps,
criteria and needs (``tests/e2e/_walk.py:Journey``).  Checked here is the shape of every journey of
the registry — nothing here opens a window; that is what the ``walkthrough`` tests do.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from teachers_teammate.domain.data_location import is_ollama_cloud_model
from tests._repo import repo_root
from tests.e2e import _journey_privacy, walkthrough
from tests.e2e._stand_in import STAND_IN_MODELS
from tests.e2e._walk import NEEDS, Walk


def test_every_journey_names_the_walk_that_runs_it() -> None:
    """
    Given  the journeys --journey takes
    When   each is looked up in the registry
    Then   it is there under its own name, and it is a walk that names that journey
    """
    assert sorted(walkthrough.JOURNEYS) == [
        "keys",
        "maintenance",
        "names",
        "privacy",
        "setup",
        "teacher",
        "upgrade",
        "worksheets",
    ]

    for name, walk in walkthrough.JOURNEYS.items():
        assert issubclass(walk, Walk)
        assert walk.JOURNEY.name == name


def test_every_step_of_a_journey_is_a_method_of_its_walk() -> None:
    """
    Given  the steps every journey names
    When   each name is looked up on the walk that runs it
    Then   every one is a method there and every name is used once, so a rename fails here
    """
    for name, walk in walkthrough.JOURNEYS.items():
        methods = [method for _step, method in walk.JOURNEY.steps]
        assert len(set(methods)) == len(methods), name
        for method in methods:
            assert callable(getattr(walk, method)), f"{name}: {method}"


def test_a_journey_needs_only_what_the_walk_knows() -> None:
    """
    Given  the needs every journey declares
    When   they are held against the needs a walk can offer
    Then   every one is known, and no journey needs nothing at all
    """
    for name, walk in walkthrough.JOURNEYS.items():
        assert walk.JOURNEY.needs, name
        assert walk.JOURNEY.needs <= set(NEEDS), name


def test_every_journey_that_proofreads_has_models_on_the_stand_in() -> None:
    """
    Given  the journeys that need a proofreading
    When   each is looked up among the stand-in's models
    Then   it is there, so a bundle walk can start the stand-in with its --journey
    """
    proofreading = {
        name for name, walk in walkthrough.JOURNEYS.items() if "proofreading" in walk.JOURNEY.needs
    }

    assert proofreading <= set(STAND_IN_MODELS), proofreading - set(STAND_IN_MODELS)


def test_a_journey_about_a_text_leaving_is_served_a_cloud_tag() -> None:
    """
    Given  the journeys of the walk and the models the stand-in serves each of them
    When   a journey's steps ask what was sent — the walk of a text that leaves the computer
    Then   its models carry the cloud tag, the one thing that makes its proofreading an online
           step, so the journey meets the question it is about
    """
    for name, walk in walkthrough.JOURNEYS.items():
        steps = [step for step, _method in walk.JOURNEY.steps]
        if "what-is-sent" not in steps:
            continue
        model, compare = STAND_IN_MODELS[name]
        assert is_ollama_cloud_model(model), name
        assert is_ollama_cloud_model(compare), name


def test_an_unknown_journey_is_not_a_choice(tmp_path: Path) -> None:
    """
    Given  a --journey name no journey has
    When   the walk's entry runs
    Then   argparse stops the run, so a typo cannot walk the teacher's journey instead
    """
    with pytest.raises(SystemExit):
        walkthrough.main([str(tmp_path / "result.json"), "--journey", "nowhere"])

    assert not (tmp_path / "result.json").exists()


def test_a_journey_beside_an_old_folder_is_refused(tmp_path: Path) -> None:
    """
    Given  --after-upgrade and a journey of its own, which name two walks
    When   the walk's entry runs
    Then   it writes why it walked nothing and ends with 1, instead of picking one of them
    """
    out = tmp_path / "result.json"
    old = tmp_path / "old"
    old.mkdir()

    code = walkthrough.main([str(out), "--after-upgrade", str(old), "--journey", "teacher"])

    result = json.loads(out.read_text(encoding="utf-8"))
    assert code == 1
    assert "after-upgrade walks upgrade" in result["failed"][0]


def test_every_name_model_is_an_http_file_at_its_pinned_wheel() -> None:
    """
    Given  the name-detection models ``domain/name_models.py`` pins
    When   each is held to the ``http_file`` of the same name in ``MODULE.bazel``
    Then   the digest and the file are the ones the domain pins, so a bump in one is a bump in
           the other, and a test that hands the wheel in gets the wheel the app would download
    """
    from teachers_teammate.domain.name_models import BUNDLED_NAME_MODELS, NAME_MODELS  # noqa: PLC0415

    module = (repo_root() / "MODULE.bazel").read_text(encoding="utf-8")
    for name in sorted(BUNDLED_NAME_MODELS):
        model = NAME_MODELS[name]
        (file,) = model.files
        block = re.search(
            rf'name = "spacy_{re.escape(name)}",\s*sha256 = "([0-9a-f]{{64}})",'
            r'\s*urls = \["([^"]+)"\]',
            module,
            re.DOTALL,
        )

        assert block is not None, f"MODULE.bazel has no http_file for {name}"
        assert block.group(1) == file.sha256
        assert block.group(2) == model.url(file)


def test_the_name_model_is_the_wheel_the_gate_pins() -> None:
    """
    Given  the digest the privacy journey checks its name model against
    When   it is held to the one ``MODULE.bazel`` pins for that wheel
    Then   they are the same, so the check and the gate's download cannot drift apart
    """
    module = (repo_root() / "MODULE.bazel").read_text(encoding="utf-8")
    pinned = re.search(
        r'name = "spacy_xx_ent_wiki_sm",\s*sha256 = "([0-9a-f]{64})"', module, re.DOTALL
    )

    assert pinned is not None
    assert pinned.group(1) == _journey_privacy.MODEL_SHA256


def test_a_name_model_that_is_not_the_pinned_wheel_is_refused(tmp_path: Path, monkeypatch) -> None:
    """
    Given  a file the model variable names whose bytes are not the pinned wheel
    When   the privacy journey asks for the wheel
    Then   it fails naming the digest, so nothing of that file is unpacked onto the path
    """
    planted = tmp_path / "xx_ent_wiki_sm.whl"
    planted.write_bytes(b"not the wheel")
    monkeypatch.setenv(_journey_privacy.MODEL_VARIABLE, str(planted))
    monkeypatch.delenv("TEST_SRCDIR", raising=False)

    with pytest.raises(_journey_privacy._Failed, match="not the pinned wheel"):
        _journey_privacy._model_wheel()
