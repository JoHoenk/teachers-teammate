"""The one home of the paths that make a pull request build the bundles.

``tools/ci/changed_paths.py`` answers whether a diff has to see the bundles built on a system; the
gate's `changes` job asks it, and `docs/deployment.md` points at it rather than keeping a second
list. A path that is added here is a path the docs and the gate know nothing else about, so this
test holds the list to what the bundles are made from and to the two places that name it.
"""

from __future__ import annotations

from pathlib import Path

from tests._repo import repo_root
from tools.ci import changed_paths


def _read(relative: str) -> str:
    """Return the text of a file of the repository."""
    return (repo_root() / relative).read_text(encoding="utf-8")


def test_a_change_to_the_app_builds_the_bundles() -> None:
    """
    Given  the diffs a bundle is made from: the app, the walk, the packaging and build tooling,
    and the files its virtual environment is resolved from
    When   each is asked about on its own
    Then   every one of them builds the bundles
    """
    diffs = [
        ["teachers_teammate/gui/main_window.py"],
        ["tests/e2e/walkthrough.py"],
        ["tools/packaging/test_deb_install.sh"],
        ["tools/build/run_scripts.py"],
        ["tools/release/stamp_versions.py"],
        ["tools/licenses/inventory.py"],
        ["tools/ci/changed_paths.py"],
        ["tests/fakes/serve_stand_in.py"],
        ["tests/fakes/fake_ollama.py"],
        [".github/workflows/pull_request_checks.yml"],
        ["pyproject.toml"],
        ["requirements_lock.txt"],
        ["MODULE.bazel.lock"],
        [".python-version"],
        [".github/actions/build-venv/action.yml"],
        [".github/workflows/build_artifacts.yml"],
    ]

    for paths in diffs:
        assert changed_paths.builds_bundles(paths), paths


def test_a_change_to_the_docs_alone_builds_nothing() -> None:
    """
    Given  a pull request that touches the pages, a test, or a requirement's text
    When   the diff is asked about
    Then   no bundle is built, and the gate skips that job
    """
    diffs = [
        ["README.md"],
        ["docs/testing.md"],
        ["docs/requirements/use_cases.trlc"],
        ["tests/domain/test_text.py"],
        ["tests/fakes/fake_page_reader.py"],
        [".github/workflows/tests.yml"],
    ]

    for paths in diffs:
        assert not changed_paths.builds_bundles(paths), paths


def test_a_root_file_is_not_a_file_of_a_subfolder() -> None:
    """
    Given  a pattern of the root that the build resolves its environment from
    When   a file of that name below another folder is asked about
    Then   only the root's own file matches, so `tools/requirements.txt` builds nothing
    """
    assert changed_paths.covers("requirements*.txt", "requirements_lock.txt")
    assert not changed_paths.covers("requirements*.txt", "tools/ci/requirements.txt")
    assert changed_paths.covers("MODULE.bazel*", "MODULE.bazel")
    assert not changed_paths.covers("pyproject.toml", "docs/pyproject.toml")


def test_the_docs_point_at_the_one_list() -> None:
    """
    Given  the deployment page's row for the manual bundle build
    When   it is read
    Then   it says that a pull request's build is decided by `tools/ci/changed_paths.py`, and keeps
    no path list of its own
    """
    page = _read("docs/deployment.md")
    rows = [line for line in page.splitlines() if line.startswith("| `build_bundles.yml` |")]

    assert len(rows) == 1
    assert "`tools/ci/changed_paths.py`" in rows[0]
    assert "teachers_teammate/" not in rows[0]
    assert "tests/e2e/" not in rows[0]


def test_the_gate_asks_the_list_and_a_manual_build_does_not() -> None:
    """
    Given  the two workflows that build the bundles
    When   their triggers and their path lists are read
    Then   the gate asks the script and hands over `macos_advisory`, and the manual build runs on
    a dispatch only — no list of its own stays behind
    """
    gate = _read(".github/workflows/pull_request_checks.yml")
    manual = _read(".github/workflows/build_bundles.yml")

    assert "python3 tools/ci/changed_paths.py --bundles" in gate
    assert "uses: ./.github/workflows/build_artifacts.yml" in gate
    assert "macos_advisory: true" in gate
    assert "workflow_dispatch:" in manual
    assert "pull_request:" not in manual
    assert "teachers_teammate/**" not in manual
