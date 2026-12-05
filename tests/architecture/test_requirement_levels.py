"""Every use case and every product rule is verified above the adapter layer.

A use case verified only in the domain or in an adapter says nothing about what a teacher gets: the
value it names has to reach a test that runs a service, the pipeline, a window or the walkthrough.
This test holds the tagged tests to that, and the walkthrough's ``USE_CASES`` mapping counts like a
test of the GUI, because it plays the teacher in the real window.

The allowlist below names the requirements that are not there yet and only shrinks: a requirement
that gains such a test fails here until its name is taken out.
"""

from __future__ import annotations

from pathlib import Path

from tools.extract_test_specs import (
    Rule,
    UseCase,
    parse_rules,
    parse_use_cases,
    parse_walkthrough,
    tagged,
)
from tests._repo import repo_root, suite_test_files
from ._test_targets import calls

#: The layers above the adapter: a test of these runs the app, not one piece of it.
ABOVE_ADAPTER = frozenset({"application", "documents", "cli", "gui"})

#: The folders whose tests run the app or a tool whole, whatever layer they list.
END_TO_END = frozenset({"integration", "tools"})

#: The requirements no such test verifies yet.
ALLOWED_WITHOUT: frozenset[str] = frozenset()


def _use_cases() -> dict[str, UseCase]:
    """Return every UseCase of ``docs/requirements``."""
    found: dict[str, UseCase] = {}
    for path in sorted((repo_root() / "docs" / "requirements").glob("*.trlc")):
        found |= parse_use_cases([path])
    return found


def _rules() -> dict[str, Rule]:
    """Return every Rule of ``docs/requirements``."""
    found: dict[str, Rule] = {}
    for path in sorted((repo_root() / "docs" / "requirements").glob("*.trlc")):
        found |= parse_rules([path])
    return found


def _covered(marker: str) -> set[str]:
    """Return the requirements a test above the adapter layer, or a walkthrough step, verifies."""
    targets = calls()
    covered: set[str] = set()
    for path, _line, name in tagged(suite_test_files(), marker):
        target = targets.get(Path(path).stem)
        if target is None:
            continue
        if target.level in ABOVE_ADAPTER or Path(path).parent.name in END_TO_END:
            covered.add(name)
    walk = parse_walkthrough(repo_root() / "tests" / "e2e" / "walkthrough.py")
    return covered | {name for names in walk.values() for name in names}


def test_every_use_case_has_a_test_above_the_adapter_layer() -> None:
    """
    Given  the UseCases of docs/requirements and the tests tagged with each
    When   only the tests of the application, the CLI, the GUI and the walkthrough are counted
    Then   every use case has one, or its name is on the allowlist of the ones that lack it
    """
    missing = set(_use_cases()) - _covered("use_case")

    assert missing == set(ALLOWED_WITHOUT) & set(_use_cases()), (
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
    Given  the allowlist of the requirements without a test above the adapter layer
    When   each of them is looked for among the tests and the walkthrough steps
    Then   none of them has one, so the list shrinks as they gain theirs
    """
    known = set(_use_cases()) | set(_rules())
    covered = _covered("use_case") | _covered("rule")

    assert set(ALLOWED_WITHOUT) <= known, "these allowlisted names are no requirement any more"
    assert not set(ALLOWED_WITHOUT) & covered, "these requirements have a test now: drop them"
