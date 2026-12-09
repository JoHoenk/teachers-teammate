"""Every requirement a test names is one the requirements hold.

A ``@pytest.mark.criterion("C")``, ``@pytest.mark.use_case("U")`` or ``@pytest.mark.rule("R")``
puts a test on the page of test specifications under that name.  A name the requirements do not
hold — renamed there, or invented at the tag — drops that test off the page without a word, so
this test holds every tag to the requirements of ``docs/requirements``.  The walkthrough's
``CRITERIA`` mapping is read the same way: a step it does not have, or a criterion no TRLC file
holds, would be counted for nothing.

The app's use cases are tagged by their criteria; ``use_case`` names the evaluation tools' ones.
"""

from __future__ import annotations

from pathlib import Path

from tools.extract_test_specs import (
    journey_steps,
    parse_criteria,
    parse_rules,
    parse_use_cases,
    parse_journeys,
    tagged,
)
from tests._repo import repo_root, requirements_files, suite_test_files


def _journeys() -> list[Path]:
    """Return the journey modules of the walk, one per journey."""
    return sorted((repo_root() / "tests" / "e2e").glob("_journey_*.py"))


def _steps() -> set[str]:
    """Return every step of every journey, as ``journey/step``."""
    return journey_steps(_journeys())


def _criteria() -> dict[str, list[str]]:
    """Return ``{journey/step: the criteria it names}``, as every journey module declares them."""
    return parse_journeys(_journeys())


def _unknown(marker: str, known: set[str]) -> list[str]:
    """Return where a *marker* tag of the suite names something outside *known*."""
    root = repo_root()
    return [
        f"  {Path(path).relative_to(root)}:{line}  {name}"
        for path, line, name in tagged(suite_test_files(), marker)
        if name not in known
    ]


def test_every_criterion_tag_names_a_criterion() -> None:
    """
    Given  every @pytest.mark.criterion of the test suite
    When   its name is looked for among the criteria of docs/requirements
    Then   every tag names one, so no test drops off the page of test specifications
    """
    unknown = _unknown("criterion", set(parse_criteria(requirements_files())))

    assert not unknown, "Give each of these tags a Criterion, or drop the tag:\n" + "\n".join(
        unknown
    )


def test_every_use_case_tag_names_an_evaluation_use_case() -> None:
    """
    Given  every @pytest.mark.use_case of the test suite
    When   its name is looked for among the use cases of the evaluation tools
    Then   every tag names one; a test of the app names the criterion it verifies instead
    """
    unknown = _unknown(
        "use_case", set(parse_use_cases(requirements_files("evaluation_tools.trlc")))
    )

    assert not unknown, (
        "Tag a test of the app with criterion, and give an evaluation test a UseCase of "
        "evaluation_tools.trlc:\n" + "\n".join(unknown)
    )


def test_every_rule_tag_names_a_rule() -> None:
    """
    Given  every @pytest.mark.rule of the test suite
    When   its name is looked for among the Rules of docs/requirements/rules.trlc
    Then   every tag names one, so no test drops off the page of test specifications
    """
    unknown = _unknown("rule", set(parse_rules(requirements_files())))

    assert not unknown, (
        "Give each of these tags a Rule of docs/requirements/rules.trlc, or drop the tag:\n"
        + "\n".join(unknown)
    )


def test_every_criterion_is_named_after_its_use_case() -> None:
    """
    Given  the criteria of docs/requirements
    When   each name is held against the use case the criterion belongs to
    Then   it starts with that use case's name, so a tag reads on its own
    """
    use_cases = parse_use_cases(requirements_files())
    misnamed = sorted(
        name
        for name, criterion in parse_criteria(requirements_files()).items()
        if criterion.use_case not in use_cases or not name.startswith(f"{criterion.use_case}_")
    )

    assert misnamed == []


def test_the_walkthrough_names_its_own_steps_and_known_criteria() -> None:
    """
    Given  every name of every journey's CRITERIA mapping
    When   they are held against the steps the journeys run and the criteria of the TRLC
    Then   every step is one a journey has and every criterion is one the requirements hold
    """
    mapping = _criteria()

    assert sorted(set(mapping) - _steps()) == []
    assert (
        sorted(
            {name for names in mapping.values() for name in names}
            - set(parse_criteria(requirements_files()))
        )
        == []
    )
