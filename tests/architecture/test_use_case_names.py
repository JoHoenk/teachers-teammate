"""Every requirement a test names is one the requirements hold.

A ``@pytest.mark.use_case("X")`` puts a test on the page of test specifications under ``X``, and a
``@pytest.mark.rule("R")`` puts it under ``R``. A name the requirements do not hold — renamed
there, or invented at the tag — drops that test off the page without a word, so this test holds
every tag to a UseCase or a Rule of ``docs/requirements``. The walkthrough's ``USE_CASES`` mapping
is read the same way: a step it does not have, or a use case no TRLC file holds, would be counted
for nothing.
"""

from __future__ import annotations

from pathlib import Path

from tools.extract_test_specs import (
    parse_rules,
    parse_use_cases,
    parse_walkthrough,
    tagged_rules,
    tagged_use_cases,
    walkthrough_steps,
)
from tests._repo import repo_root, suite_test_files


def _requirements() -> list[Path]:
    """Return every requirements file of ``docs/requirements``."""
    return sorted((repo_root() / "docs" / "requirements").glob("*.trlc"))


def _walkthrough() -> Path:
    """Return the walkthrough script."""
    return repo_root() / "tests" / "e2e" / "walkthrough.py"


def test_every_use_case_tag_names_a_use_case() -> None:
    """
    Given  every @pytest.mark.use_case of the test suite
    When   its name is looked for among the UseCases of docs/requirements
    Then   every tag names one, so no test drops off the page of test specifications
    """
    known = set(parse_use_cases(_requirements()))
    root = repo_root()
    unknown = [
        (Path(path).relative_to(root), line, name)
        for path, line, name in tagged_use_cases(suite_test_files())
        if name not in known
    ]

    assert not unknown, (
        "Give each of these tags a UseCase of docs/requirements, or drop the tag:\n"
        + "\n".join(f"  {path}:{line}  {name}" for path, line, name in unknown)
    )


def test_every_rule_tag_names_a_rule() -> None:
    """
    Given  every @pytest.mark.rule of the test suite
    When   its name is looked for among the Rules of docs/requirements/rules.trlc
    Then   every tag names one, so no test drops off the page of test specifications
    """
    known = set(parse_rules(_requirements()))
    root = repo_root()
    unknown = [
        (Path(path).relative_to(root), line, name)
        for path, line, name in tagged_rules(suite_test_files())
        if name not in known
    ]

    assert not unknown, (
        "Give each of these tags a Rule of docs/requirements/rules.trlc, or drop the tag:\n"
        + "\n".join(f"  {path}:{line}  {name}" for path, line, name in unknown)
    )


def test_the_walkthrough_names_its_own_steps_and_known_use_cases() -> None:
    """
    Given  every name of the walkthrough's USE_CASES mapping
    When   they are held against the steps the walkthrough runs and the UseCases of the TRLC
    Then   every step is one the walkthrough has and every use case is one the requirements hold
    """
    mapping = parse_walkthrough(_walkthrough())

    assert sorted(set(mapping) - walkthrough_steps(_walkthrough())) == []
    assert (
        sorted(
            {name for names in mapping.values() for name in names}
            - set(parse_use_cases(_requirements()))
        )
        == []
    )
