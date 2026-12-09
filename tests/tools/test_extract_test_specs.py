"""The page of test specifications, as far as it is built from criteria."""

from __future__ import annotations

from pathlib import Path

from tools.extract_test_specs import (
    Criterion,
    TestSpec as Spec,
    UseCase,
    journey_steps,
    parse_criteria,
    parse_journeys,
    render_rst,
)

_USE_CASE = UseCase(name="Stop_A_Run", section="Functional Requirements", description="Stop it.")


def _criterion(name: str) -> Criterion:
    return Criterion(name=name, use_case=_USE_CASE.name, description=f"What {name} promises.")


def test_a_brace_inside_a_description_does_not_end_the_block(tmp_path: Path) -> None:
    """
    Given  a criterion whose description holds braces
    When   the requirements file is parsed
    Then   the whole description and the use case are read
    """
    path = tmp_path / "a.trlc"
    path.write_text(
        'Criterion Stop_A_Run_Braces {\n    description = "The {name} stays."\n'
        "    use_case = Stop_A_Run\n}\n",
        encoding="utf-8",
    )

    found = parse_criteria([path])["Stop_A_Run_Braces"]

    assert (found.use_case, found.description) == ("Stop_A_Run", "The {name} stays.")


def test_each_criterion_is_listed_with_what_verifies_it_or_as_open() -> None:
    """
    Given  a use case with a tested criterion, one a walkthrough step checks and one with neither
    When   the page is rendered
    Then   each stands with its sentence and its proof, and the last one reads open
    """
    tested, walked, bare = (
        _criterion(f"Stop_A_Run_{word}") for word in ("Tested", "Walked", "Bare")
    )
    spec = Spec(
        function="test_it_stops",
        given="a run",
        when="stopped",
        then="it ends",
        path="tests/services/test_run.py",
    )

    page = render_rst(
        {},
        {_USE_CASE.name: _USE_CASE},
        criteria={each.name: each for each in (tested, walked, bare)},
        criterion_specs={tested.name: [spec]},
        steps={walked.name: ["teacher/stop-now"]},
    )

    blocks = {
        each.name: page.split(f"``{each.name}``")[1].split("``Stop_A_Run_")[0]
        for each in (tested, walked, bare)
    }
    assert tested.description in blocks[tested.name]
    assert "``services`` · **test_it_stops** — Then it ends" in blocks[tested.name]
    assert "journey step ``teacher/stop-now``" in blocks[walked.name]
    assert "**open**" in blocks[bare.name]
    assert page.count("**open**") == 1


def _journey(folder: Path, name: str, step: str, criterion: str) -> Path:
    """Write a journey module of *name* with one step, which verifies *criterion*."""
    path = folder / f"_journey_{name}.py"
    path.write_text(
        f'STEPS = (("{step}", "_step"),)\nCRITERIA = {{"{step}": ["{criterion}"]}}\n',
        encoding="utf-8",
    )
    return path


def test_two_journeys_with_a_step_of_one_name_keep_their_criteria_apart(tmp_path: Path) -> None:
    """
    Given  two journey modules that each have a step called ``restart``, naming different criteria
    When   their steps and criteria are read together
    Then   each step is known by its journey, and neither takes the other's criteria
    """
    paths = [
        _journey(tmp_path, "teacher", "restart", "Stop_A_Run_One"),
        _journey(tmp_path, "maintenance", "restart", "Stop_A_Run_Two"),
    ]

    assert journey_steps(paths) == {"teacher/restart", "maintenance/restart"}
    assert parse_journeys(paths) == {
        "teacher/restart": ["Stop_A_Run_One"],
        "maintenance/restart": ["Stop_A_Run_Two"],
    }
