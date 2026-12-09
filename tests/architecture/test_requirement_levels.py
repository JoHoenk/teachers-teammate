"""Every criterion, evaluation use case and product rule is verified above the adapter layer.

A requirement verified only in the domain or in an adapter says nothing about what a teacher gets:
what it promises has to reach a test that runs a service, the pipeline, a window or the
walkthrough.  This test holds the tagged tests to that, and the walkthrough's ``CRITERIA`` mapping
counts like a test of the GUI, because it plays the teacher in the real window.

Every use case of the app has criteria; the evaluation tools' use cases are verified by name.

The allowlists below name what is not there yet and only shrink: a requirement that gains such a
test fails here until its name is taken out.
"""

from __future__ import annotations

from pathlib import Path

from tools.extract_test_specs import (
    Criterion,
    Rule,
    UseCase,
    parse_criteria,
    parse_rules,
    parse_use_cases,
    parse_journeys,
    tagged,
)
from tests._repo import repo_root, requirements_files, suite_test_files
from ._test_targets import calls

#: The layers above the adapter: a test of these runs the app, not one piece of it.
ABOVE_ADAPTER = frozenset({"application", "documents", "cli", "gui"})

#: The folders whose tests run the app or a tool whole, whatever layer they list.
END_TO_END = frozenset({"integration", "tools"})

#: The criteria no such test verifies yet.
CRITERIA_WITHOUT_TEST: frozenset[str] = frozenset()

#: The app's use cases that state no criterion yet.
USE_CASES_WITHOUT_CRITERIA: frozenset[str] = frozenset()

#: The evaluation use cases and rules no such test verifies yet.
ALLOWED_WITHOUT: frozenset[str] = frozenset()


def _app_use_cases() -> dict[str, UseCase]:
    """Return every UseCase of the app."""
    return parse_use_cases(requirements_files("use_cases.trlc"))


def _tool_use_cases() -> dict[str, UseCase]:
    """Return every UseCase of the evaluation tools."""
    return parse_use_cases(requirements_files("evaluation_tools.trlc"))


def _criteria() -> dict[str, Criterion]:
    """Return every Criterion of ``docs/requirements``."""
    return parse_criteria(requirements_files())


def _rules() -> dict[str, Rule]:
    """Return every Rule of ``docs/requirements``."""
    return parse_rules(requirements_files())


def _walked() -> dict[str, list[str]]:
    """Return ``{journey/step: the criteria it names}`` of every journey of the app."""
    return parse_journeys(sorted((repo_root() / "tests" / "e2e").glob("_journey_*.py")))


def _covered(marker: str) -> set[str]:
    """Return the names *marker* gives a test above the adapter layer, or a walkthrough step."""
    targets = calls()
    covered: set[str] = set()
    for path, _line, name in tagged(suite_test_files(), marker):
        target = targets.get(Path(path).stem)
        if target is None:
            continue
        if target.level in ABOVE_ADAPTER or Path(path).parent.name in END_TO_END:
            covered.add(name)
    if marker == "criterion":
        covered |= {name for names in _walked().values() for name in names}
    return covered


def test_every_criterion_has_a_test_above_the_adapter_layer() -> None:
    """
    Given  the criteria of docs/requirements and the tests tagged with each
    When   only the tests of the application, the CLI, the GUI and the walkthrough are counted
    Then   every criterion has one, or its name is on the allowlist of the ones that lack it
    """
    missing = set(_criteria()) - _covered("criterion")

    assert missing == set(CRITERIA_WITHOUT_TEST), (
        "Give each of these criteria a test above the adapter layer, or add its name to "
        "CRITERIA_WITHOUT_TEST; take out the names that have one:\n"
        + "\n".join(f"  {name}" for name in sorted(missing ^ set(CRITERIA_WITHOUT_TEST)))
    )


def test_every_app_use_case_has_criteria() -> None:
    """
    Given  the use cases of the app in docs/requirements/use_cases.trlc
    When   the criteria that name each of them are counted
    Then   every use case has one, or its name is on the allowlist of the ones without
    """
    stated = {criterion.use_case for criterion in _criteria().values()}
    missing = set(_app_use_cases()) - stated

    assert missing == set(USE_CASES_WITHOUT_CRITERIA), (
        "Write criteria for each of these use cases, or add its name to "
        "USE_CASES_WITHOUT_CRITERIA; take out the names that have some:\n"
        + "\n".join(f"  {name}" for name in sorted(missing ^ set(USE_CASES_WITHOUT_CRITERIA)))
    )


def test_every_evaluation_use_case_has_a_test_above_the_adapter_layer() -> None:
    """
    Given  the use cases of the evaluation tools and the tests tagged with each
    When   only the tests above the adapter layer are counted
    Then   every use case has one, or its name is on the allowlist of the ones that lack it
    """
    missing = set(_tool_use_cases()) - _covered("use_case")

    assert missing == set(ALLOWED_WITHOUT) & set(_tool_use_cases()), (
        "Give each of these use cases a test above the adapter layer, or add its name to "
        "ALLOWED_WITHOUT:\n" + "\n".join(f"  {name}" for name in sorted(missing))
    )


def test_every_rule_has_a_test_above_the_adapter_layer() -> None:
    """
    Given  the product rules of docs/requirements/rules.trlc and the tests tagged with each
    When   only the tests above the adapter layer are counted
    Then   every rule has one, or its name is on the allowlist of the ones that lack it
    """
    missing = set(_rules()) - _covered("rule")

    assert missing == set(ALLOWED_WITHOUT) & set(_rules()), (
        "Give each of these rules a test above the adapter layer, or add its name to "
        "ALLOWED_WITHOUT:\n" + "\n".join(f"  {name}" for name in sorted(missing))
    )


def test_the_allowlist_names_only_requirements_that_lack_a_test() -> None:
    """
    Given  the allowlists of what lacks a test above the adapter layer
    When   each name is looked for among the requirements and the tests
    Then   every one is a requirement and none has a test, so the lists shrink as they gain theirs
    """
    known = set(_tool_use_cases()) | set(_rules())
    covered = _covered("use_case") | _covered("rule")

    assert set(ALLOWED_WITHOUT) <= known, "these allowlisted names are no requirement any more"
    assert set(CRITERIA_WITHOUT_TEST) <= set(_criteria()), "these are no criterion any more"
    assert set(USE_CASES_WITHOUT_CRITERIA) <= set(_app_use_cases()), "these are no use case"
    assert not set(ALLOWED_WITHOUT) & covered, "these requirements have a test now: drop them"
