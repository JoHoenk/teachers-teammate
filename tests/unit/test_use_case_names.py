"""Every use case a test names is one the requirements hold.

A ``@pytest.mark.use_case("X")`` puts a test on the page of test specifications under ``X``. A
name the requirements do not hold — renamed there, or invented at the tag — drops that test off
the page without a word, so this test holds every tag to a ``UseCase`` of ``docs/requirements``.
"""

from __future__ import annotations

from pathlib import Path

from tools.extract_test_specs import parse_use_cases, tagged_use_cases
from tests._repo import repo_root, suite_test_files


def _requirements() -> list[Path]:
    """Return every requirements file of ``docs/requirements``."""
    return sorted((repo_root() / "docs" / "requirements").glob("*.trlc"))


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
