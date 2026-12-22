"""GUI tests for the runtime addon installer dialogs."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from ._service_stubs import services_of

from teachers_teammate.composition import FileParts, build_app_services
from teachers_teammate.domain.local_models import PRIVACY_ADDON_ID
from teachers_teammate.domain.name_models import BUNDLED_NAME_MODELS, NAME_MODELS
from teachers_teammate.gui import _addon_installer_dialog as mod, _download_jobs
from teachers_teammate.gui._addon_installer_dialog import (
    AddonInstallerDialog,
    SpacyModelDownloadDialog,
)
from teachers_teammate.infrastructure.model_files import ModelStore
from teachers_teammate.messages import detail
from tests.conftest import fake_bundle

from ._gui_harness import real_service


class _FakeThread:
    """Stand-in for the install/download QThread that records start() and never runs."""

    def __init__(self, *_args, **_kwargs) -> None:
        self.log_line = MagicMock()
        self.finished_ok = MagicMock()
        self.finished_err = MagicMock()
        self.started = False
        self._running = False

    def start(self) -> None:
        self.started = True

    def isRunning(self) -> bool:  # Qt naming: mirrors QThread.isRunning
        return self._running


@pytest.mark.gui
def test_addon_installer_is_available_false_when_not_frozen() -> None:
    """Given a non-frozen build / When is_available is checked / Then it returns False."""
    with patch.object(mod.sys, "frozen", False, create=True):
        assert AddonInstallerDialog.is_available() is False


@pytest.mark.gui
def test_addon_installer_is_available_true_when_frozen_with_pip() -> None:
    """Given a frozen build with pip importable / When is_available is checked / Then True."""
    with patch.object(mod.sys, "frozen", True, create=True):
        # pip is importable in the dev env; no need to fake the import.
        assert AddonInstallerDialog.is_available() is True


# ── SpacyModelDownloadDialog.is_available ─────────────────────────────────────


@pytest.mark.gui
def test_spacy_download_available_in_dev_when_spacy_installed() -> None:
    """
    Given  a non-frozen environment with spaCy importable
    When   SpacyModelDownloadDialog.is_available() is checked
    Then   it returns True
    """
    import sys as _sys  # noqa: PLC0415

    with (
        patch.object(mod.sys, "frozen", False, create=True),
        patch.dict(_sys.modules, {"spacy": MagicMock()}),
    ):
        assert SpacyModelDownloadDialog.is_available() is True


@pytest.mark.gui
def test_spacy_download_not_available_when_spacy_missing() -> None:
    """
    Given  a non-frozen environment without spaCy installed
    When   SpacyModelDownloadDialog.is_available() is checked
    Then   it returns False
    """
    import sys as _sys  # noqa: PLC0415

    with (
        patch.object(mod.sys, "frozen", False, create=True),
        patch.dict(_sys.modules, {"spacy": None}),
    ):
        assert SpacyModelDownloadDialog.is_available() is False


# ── SpacyModelDownloadDialog ─────────────────────────────────────────────────


@pytest.mark.gui
def test_spacy_dialog_preselects_default_model(qtbot, tmp_path: Path) -> None:
    """
    Given  a SpacyModelDownloadDialog created with a default model
    When   the dialog is built
    Then   the combo box offers the models the app does not carry, and pre-selects that model
    """
    bundle = fake_bundle(tmp_path / "bundle", [NAME_MODELS[m] for m in BUNDLED_NAME_MODELS])
    services = build_app_services(
        files=FileParts(models=ModelStore(tmp_path / "models", bundled_root=bundle))
    )
    dlg = SpacyModelDownloadDialog(
        default_model="fr_core_news_sm",
        anonymization=services.anonymization,
        addons=services.addons,
    )
    qtbot.addWidget(dlg)

    assert dlg._model_combo.currentData() == "fr_core_news_sm"
    offered = [dlg._model_combo.itemData(i) for i in range(dlg._model_combo.count())]
    assert offered == ["fr_core_news_sm"]


@pytest.mark.gui
@pytest.mark.criterion("Language_Model_Download_Downloads_For_My_Language")
def test_spacy_dialog_on_ok_emits_model_downloaded(qtbot) -> None:
    """
    Given  a SpacyModelDownloadDialog
    When   _on_download_ok fires
    Then   model_downloaded is emitted with the selected package name
    """
    services = real_service()
    dlg = SpacyModelDownloadDialog(
        default_model="fr_core_news_sm",
        anonymization=services.anonymization,
        addons=services.addons,
    )
    qtbot.addWidget(dlg)
    received: list[str] = []
    dlg.model_downloaded.connect(received.append)

    with patch.object(services.addons, "make_importable"):
        dlg._on_download_ok()

    assert received == ["fr_core_news_sm"]
    assert dlg._download_btn.text() == "Downloaded ✓"


@pytest.mark.gui
def test_spacy_dialog_on_err_reenables_controls(qtbot) -> None:
    """
    Given  a SpacyModelDownloadDialog
    When   _on_download_err fires
    Then   the download button and model combo are re-enabled
    """
    services = real_service()
    dlg = SpacyModelDownloadDialog(anonymization=services.anonymization, addons=services.addons)
    qtbot.addWidget(dlg)
    dlg._download_btn.setEnabled(False)
    dlg._model_combo.setEnabled(False)

    dlg._on_download_err(detail("boom"))

    assert "boom" in dlg._log.toPlainText()
    assert dlg._download_btn.isEnabled() is True
    assert dlg._model_combo.isEnabled() is True


# ── worker threads + pip-missing ────────────────────────────


def _all_label_texts(dlg) -> list[str]:
    from PySide6.QtWidgets import QLabel  # noqa: PLC0415

    return [lbl.text() for lbl in dlg.findChildren(QLabel)]


@pytest.mark.gui
def test_install_thread_run_emits_finished_ok() -> None:
    """Given a successful install / When _InstallThread.run executes / Then finished_ok is emitted."""
    service = MagicMock()
    thread = mod._InstallThread(services_of(service).addons, PRIVACY_ADDON_ID)
    ok = MagicMock()
    thread.finished_ok.connect(ok)

    thread.run()

    ok.assert_called_once()
    service.install_addon.assert_called_once()


@pytest.mark.gui
def test_install_thread_run_emits_finished_err_on_failure() -> None:
    """Given install raises / When _InstallThread.run executes / Then finished_err carries the message."""
    service = MagicMock()
    service.install_addon.side_effect = RuntimeError("pip failed")
    thread = mod._InstallThread(services_of(service).addons, PRIVACY_ADDON_ID)
    err: list[Any] = []
    thread.finished_err.connect(err.append)

    thread.run()

    assert err == [detail("pip failed")]


@pytest.mark.gui
def test_model_download_thread_run_emits_finished_ok() -> None:
    """Given a successful download / When ModelDownloadThread.run executes / Then finished_ok is emitted."""
    service = MagicMock()
    thread = _download_jobs.ModelDownloadThread(services_of(service).addons, ["fr_core_news_sm"])
    ok = MagicMock()
    thread.finished_ok.connect(ok)

    thread.run()

    ok.assert_called_once()
    service.download_name_models.assert_called_once()


@pytest.mark.gui
def test_addon_installer_is_available_false_when_pip_missing() -> None:
    """Given a frozen build without pip / When is_available is checked / Then it returns False."""
    import sys as _sys  # noqa: PLC0415

    with (
        patch.object(mod.sys, "frozen", True, create=True),
        patch.dict(_sys.modules, {"pip": None}),
    ):
        assert AddonInstallerDialog.is_available() is False
