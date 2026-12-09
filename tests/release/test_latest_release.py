"""The newest-release helper: which tag is "what a teacher has today", and its assets."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from tools.packaging import latest_release


class _Gh:
    """A stand-in for ``gh``: records the calls and answers with canned output."""

    def __init__(self, stdout: str = "", returncode: int = 0, stderr: str = "") -> None:
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = stderr
        self.calls: list[list[str]] = []

    def __call__(self, command, **kwargs):
        self.calls.append(list(command))
        return subprocess.CompletedProcess(command, self.returncode, self.stdout, self.stderr)


def test_latest_tag_reads_the_newest_published_release(monkeypatch) -> None:
    """
    Given  gh answering with a tag
    When   the newest release is asked for
    Then   the tag is returned and gh was asked for the latest release, not for a named one
    """
    gh = _Gh(json.dumps({"tagName": "v0.6.0"}))
    monkeypatch.setattr(latest_release.subprocess, "run", gh)

    assert latest_release.latest_tag() == "v0.6.0"
    assert gh.calls == [["gh", "release", "view", "--json", "tagName"]]


def test_latest_tag_fails_loudly_when_gh_fails(monkeypatch) -> None:
    """
    Given  gh exiting non-zero, as it does when nothing is published
    When   the newest release is asked for
    Then   the run stops with gh's own message instead of returning an empty tag
    """
    monkeypatch.setattr(
        latest_release.subprocess, "run", _Gh(returncode=1, stderr="release not found")
    )

    with pytest.raises(SystemExit, match="release not found"):
        latest_release.latest_tag()


def test_latest_tag_fails_loudly_when_gh_names_no_tag(monkeypatch) -> None:
    """
    Given  gh answering with an empty tag
    When   the newest release is asked for
    Then   the run stops, so a broken answer cannot turn the update test into a no-op
    """
    monkeypatch.setattr(latest_release.subprocess, "run", _Gh(json.dumps({"tagName": ""})))

    with pytest.raises(SystemExit, match="named no release"):
        latest_release.latest_tag()


def test_download_returns_the_one_asset_that_matches(tmp_path: Path, monkeypatch) -> None:
    """
    Given  gh writing the setup into the folder it was given
    When   the asset is downloaded by pattern
    Then   its path is returned and gh was asked for that tag and pattern
    """
    asset = tmp_path / "teachers-teammate-0.6.0-w64-setup.exe"

    def fake(command, **kwargs):
        asset.write_bytes(b"MZ")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(latest_release.subprocess, "run", fake)

    assert latest_release.download("v0.6.0", "*-w64-setup.exe", tmp_path) == asset


def test_download_fails_when_the_pattern_matches_nothing(tmp_path: Path, monkeypatch) -> None:
    """
    Given  gh succeeding but writing no file, as a renamed asset would
    When   the asset is downloaded by pattern
    Then   the run stops instead of handing the test an empty path
    """
    monkeypatch.setattr(
        latest_release.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, "", ""),
    )

    with pytest.raises(SystemExit, match="expected one"):
        latest_release.download("v0.6.0", "*-w64-setup.exe", tmp_path)


def test_main_prints_the_tag(capsys, monkeypatch) -> None:
    """
    Given  gh answering with a tag
    When   the tag subcommand runs
    Then   the tag is the only thing on stdout, so a shell can capture it
    """
    monkeypatch.setattr(latest_release.subprocess, "run", _Gh(json.dumps({"tagName": "v0.6.0"})))

    assert latest_release.main(["tag"]) == 0
    assert capsys.readouterr().out == "v0.6.0\n"


class _Git:
    """A stand-in for ``git`` in a checkout that holds a tag's *files*, or has to fetch it."""

    def __init__(self, files: dict[str, bytes], *, local: bool = False, shallow: bool = True):
        self.files = files
        self.local = local
        self.shallow = shallow
        self.calls: list[list[str]] = []

    def __call__(self, command, **kwargs):
        arguments = list(command[3:])  # after ``git -C <root>``
        self.calls.append(arguments)
        out = b""
        if arguments[0] == "tag" and self.local:
            out = b"v0.6.0\n"
        elif arguments[0] == "rev-parse":
            out = b"true\n" if self.shallow else b"false\n"
        elif arguments[0] == "ls-tree":
            out = "".join(f"tests/e2e/{name}\n" for name in self.files).encode()
        elif arguments[0] == "cat-file":
            out = self.files[arguments[-1].rsplit("/", 1)[-1]]
        return subprocess.CompletedProcess(command, 0, out, b"")


@pytest.mark.parametrize(("shallow", "depth"), [(True, ["--depth=1"]), (False, [])])
def test_walkthrough_fetches_a_missing_tag(
    tmp_path: Path, monkeypatch, shallow: bool, depth: list[str]
) -> None:
    """
    Given  a shallow or a full checkout without the tag
    When   the tag's walkthrough is written
    Then   the tag is fetched, with a depth only where the checkout is shallow already, and the
           script and the modules it imports from beside itself are written through the
           checkout's filters
    """
    git = _Git(
        {"walkthrough.py": b"walk\r\n", "_drivers.py": b"drive\r\n", "_walk.py": b"steps\r\n"},
        shallow=shallow,
    )
    monkeypatch.setattr(latest_release.subprocess, "run", git)

    script = latest_release.walkthrough("v0.6.0", tmp_path / "old")

    assert script == tmp_path / "old" / "walkthrough.py"
    assert script.read_bytes() == b"walk\r\n"
    assert (tmp_path / "old" / "_drivers.py").read_bytes() == b"drive\r\n"
    assert (tmp_path / "old" / "_walk.py").read_bytes() == b"steps\r\n"
    fetch = ["fetch", "--no-tags", *depth, "origin", "refs/tags/v0.6.0:refs/tags/v0.6.0"]
    assert fetch in git.calls
    assert ["cat-file", "--filters", "refs/tags/v0.6.0:tests/e2e/walkthrough.py"] in git.calls


def test_walkthrough_of_a_tag_without_a_driver(tmp_path: Path, monkeypatch, capsys) -> None:
    """
    Given  a tag the checkout has, whose walkthrough is one file
    When   the walkthrough subcommand runs
    Then   nothing is fetched, only that file is written and its path is printed
    """
    git = _Git({"walkthrough.py": b"walk"}, local=True)
    monkeypatch.setattr(latest_release.subprocess, "run", git)

    code = latest_release.main(["walkthrough", "--tag", "v0.6.0", "--dir", str(tmp_path)])

    assert code == 0
    assert capsys.readouterr().out == f"{tmp_path / 'walkthrough.py'}\n"
    assert [path.name for path in tmp_path.iterdir()] == ["walkthrough.py"]
    assert not any(call[0] == "fetch" for call in git.calls)


def test_walkthrough_fails_when_the_tag_holds_none(tmp_path: Path, monkeypatch) -> None:
    """
    Given  a tag without a walkthrough
    When   its walkthrough is asked for
    Then   the run stops, so the old version's walk is never silently left out
    """
    monkeypatch.setattr(latest_release.subprocess, "run", _Git({}, local=True))

    with pytest.raises(SystemExit, match="holds no walkthrough"):
        latest_release.walkthrough("v0.5.6", tmp_path)
