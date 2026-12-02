"""The add-on adapter: each question and install of the port reaches its function."""

from __future__ import annotations

from pathlib import Path

import pytest

from teachers_teammate.infrastructure import pip_addons


def _replace(monkeypatch: pytest.MonkeyPatch, name: str, answer: object = None) -> list[tuple]:
    """Replace the function *name* the adapter imported; return the arguments of its calls."""
    calls: list[tuple] = []

    def _record(*arguments: object) -> object:
        calls.append(arguments)
        return answer

    monkeypatch.setattr(pip_addons, name, _record)
    return calls


def _log(_line: str) -> None:
    """Take a line of an install's log."""


@pytest.mark.parametrize(
    ("method", "function", "arguments"),
    [
        ("outdated", "addons_outdated", ()),
        ("in_folder", "addon_in_folder", ("spacy",)),
        ("restart_needed", "addons_restart_needed", ()),
        ("pending", "pending_addon_packages", ()),
        ("waits_for_restart", "addon_waits_for_restart", ("spacy",)),
        ("importable", "importable", (("spacy",),)),
        ("license", "addon_license", ("spacy",)),
        ("clear_stale", "clear_stale_modules", ("privacy",)),
    ],
)
def test_a_question_about_an_add_on_is_answered_by_its_function(
    monkeypatch: pytest.MonkeyPatch, method: str, function: str, arguments: tuple
) -> None:
    """
    Given  the add-on adapter
    When   one of the port's questions is asked
    Then   the function behind it gets the same arguments
    """
    calls = _replace(monkeypatch, function)

    getattr(pip_addons.PipAddons(), method)(*arguments)

    assert calls == [arguments]


@pytest.mark.parametrize(
    ("method", "function", "what"),
    [
        ("install", "install_addon_subprocess", "llm_core"),
        ("install_packages", "install_packages_subprocess", ["spacy"]),
    ],
)
def test_an_install_goes_into_the_packages_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, method: str, function: str, what: object
) -> None:
    """
    Given  the add-on adapter over a packages folder
    When   an add-on or plain packages are installed
    Then   the pip function installs them into that folder, with the caller's log
    """
    _replace(monkeypatch, "get_packages_dir", tmp_path)
    calls = _replace(monkeypatch, function)

    getattr(pip_addons.PipAddons(), method)(what, _log)

    assert calls == [(what, tmp_path, _log)]


def test_an_update_hands_the_log_to_pip(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Given  the add-on adapter
    When   the add-ons are updated
    Then   the update function gets the caller's log
    """
    calls = _replace(monkeypatch, "update_installed_addons")

    pip_addons.PipAddons().update(_log)

    assert calls == [(_log,)]
