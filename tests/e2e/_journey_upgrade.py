"""The upgrade journey: the folder an earlier version left, opened by this one.

``--after-upgrade <root>`` walks the data root of a previous release instead of playing teacher: it
reads the settings file that version wrote and fails on a notice this version gives about it,
builds the real window on the folder and fails if the app copies the file aside as broken, queues
the documents the old run listed, and runs them.  It fails when none of those documents has a
stored result, when a stored text or a teacher's correction is gone, when the log holds an ``ERROR``
line or a traceback, or when the settings file lost a value it held.

That is what an update has to survive, and the installer tests run it right after the update
(``docs/testing.md`` → "In CI").  The add-on folder is the one the old version filled: an outdated
one shows in readiness, and the walk clicks *Update add-ons*, which needs the network.
"""

from __future__ import annotations

try:  # Bazel and a checkout hold the driver as a module of this package
    from tests.e2e._drivers import DriverError, MainWindowDriver, wait_for
except (
    ModuleNotFoundError
):  # a bundle mounts the driver beside the script, and no folder joins sys.path
    from _drivers import DriverError, MainWindowDriver, wait_for  # ty: ignore[unresolved-import]

from collections.abc import Callable, Iterator, Sequence
import json
import logging
from pathlib import Path
import tomllib
import traceback
from typing import Any, cast
from PySide6.QtCore import (
    QCoreApplication,
    QEvent,
    QObject,
    Qt,
    QtMsgType,
    QTimer,
    qInstallMessageHandler,
    qVersion,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMenu,
    QPushButton,
    QTableWidget,
    QTabWidget,
    QTextEdit,
    QWidget,
)
from teachers_teammate import __version__
from teachers_teammate.domain.local_models import PRIVACY_ADDON_ID
from teachers_teammate.domain.releases import version_tuple
from teachers_teammate.infrastructure.settings_store import TomlSettingsFile
from teachers_teammate.domain.requirements import IssueKind
from teachers_teammate.domain.run_summary import FileStatus, RunStatus, RunSummary
from teachers_teammate.gui import _handles
from teachers_teammate.gui._background import background_activity, wait_for_background_tasks
from teachers_teammate.gui._dialogs import Asked, answering
from teachers_teammate.gui._qsettings import app_settings
from teachers_teammate.gui._settings_file import APP_VERSION_KEY
from teachers_teammate.gui.composition import build_main_window
from teachers_teammate.gui.settings import SettingsPage, SettingsWindow
from teachers_teammate.settings_schema import SETTINGS
from teachers_teammate.texts import dialogs as dlg

try:  # Bazel and a checkout hold this folder's modules as the package tests.e2e
    from tests.e2e._walk import (
        ADDON_UPDATE_S,
        BACKGROUND_MS,
        Journey,
        UI_S,
        UPGRADE_WALK_S,
        Walk,
        _Failed,
        _same_setting,
        _state_store,
    )
except ModuleNotFoundError:  # a bundle mounts them beside the script, and no folder joins sys.path
    from _walk import (  # ty: ignore[unresolved-import]
        ADDON_UPDATE_S,
        BACKGROUND_MS,
        Journey,
        UI_S,
        UPGRADE_WALK_S,
        Walk,
        _Failed,
        _same_setting,
        _state_store,
    )
try:  # Bazel and a checkout hold this folder's modules as the package tests.e2e
    from tests.e2e._journey_teacher import LEFT_CORRECTIONS, write_inputs
except ModuleNotFoundError:  # a bundle mounts them beside the script, and no folder joins sys.path
    from _journey_teacher import LEFT_CORRECTIONS, write_inputs  # ty: ignore[unresolved-import]


UPGRADE_STEPS: tuple[tuple[str, str], ...] = (
    ("old-data", "_upgrade_data"),
    ("window", "_upgrade_start"),
    ("documents", "_upgrade_queue"),
    ("results", "_upgrade_run"),
    ("add-ons", "_upgrade_addons"),
    ("settings", "_upgrade_settings"),
    ("log", "_upgrade_log"),
)

#: The criteria of ``docs/requirements`` each step of this journey verifies, by step name.  The
#: ``log`` step checks none of its own: it holds the whole walk to the rule that no line of the log
#: carries a document's text.
CRITERIA: dict[str, list[str]] = {
    "old-data": ["Open_The_Data_Of_An_Earlier_Version_Settings_Keep_Their_Values"],
    "window": ["Recommended_Models_On_First_Start_Assistant_Opens_By_Itself"],
    "documents": ["Open_The_Data_Of_An_Earlier_Version_Documents_Are_Listed"],
    "results": ["Open_The_Data_Of_An_Earlier_Version_Texts_And_Reviews_Come_Back"],
    "add-ons": [
        "Open_The_Data_Of_An_Earlier_Version_Add_Ons_Are_Updated",
        "Runtime_Addon_Installation_Outdated_Add_On_Is_Named",
    ],
    "settings": ["Open_The_Data_Of_An_Earlier_Version_Settings_Keep_Their_Values"],
}


#: The upgrade journey: it brings no settings of its own — the folder an earlier version left is
#: what it checks — and its documents are the ones that version's run listed.
UPGRADE = Journey(
    name="upgrade",
    settings=None,
    inputs=write_inputs,
    steps=UPGRADE_STEPS,
    criteria=CRITERIA,
    needs=frozenset({"reader_models", "network"}),
)


class UpgradeWalk(Walk):
    """The walk over the data an earlier version left: what an update has to survive."""

    JOURNEY = UPGRADE

    #: The upgrade walk starts on the data of an earlier version, runs it through the reader
    #: once more, and installs the add-ons again from the network when the folder is outdated.
    TIMEOUT_S = UPGRADE_WALK_S

    # ── the steps over the data an earlier version left ────────────────────

    def _upgrade_data(self) -> None:
        """Read what the earlier version left, before anything of this app touches it.

        A settings file this version would have to replace is what an upgrade must never do
        quietly: a refused value is a teacher's setting reset, and an unreadable file is copied
        aside.  The update check is switched off in the file the walk opens — the banner has a
        check of its own (``update_banner.py``), and this walk asks GitHub nothing.
        """
        path = self._root / "ocr.toml"
        if not path.is_file():
            raise _Failed(f"the old folder holds no {path.name}, so there is no setup to keep")
        self._old_settings = dict(tomllib.loads(path.read_text(encoding="utf-8")))
        notices = TomlSettingsFile().load(path).notices
        if notices:
            raise _Failed(
                f"this version refuses {len(notices)} of the old settings: {[repr(n) for n in notices]}"
            )
        if self._old_settings.get("check_for_updates") is not False:
            TomlSettingsFile().save(path, {**self._old_settings, "check_for_updates": False})
            self._changed_settings.add("check_for_updates")
            self._readings["update_check"] = "switched off by the walk"
        self._readings["old_settings"] = f"{len(self._old_settings)} values"

    def _upgrade_start(self) -> None:
        """Build the real window on the old folder: it offers the Setup Assistant once, keeps the data."""
        # An update offers the Setup Assistant once.  A second walk on the same folder is no update,
        # and neither is a CI test build, which is older than the release whose folder it opens.
        stored = app_settings().value(APP_VERSION_KEY)
        update = stored is None or version_tuple(__version__) > version_tuple(str(stored))
        self._window = build_main_window(
            app_service=self._service, worker_factory=self._recorder.build
        )
        offered: list[bool] = []

        def show() -> None:
            self._window.show()
            self._settle(
                lambda: self._window.isVisible() and (bool(offered) or not update),
                "the window to be shown and the Setup Assistant offered",
                UI_S,
            )

        def decline_offer(modal: Any) -> None:
            # Counted first: a wrong window ends the wait, and the failure below is what is raised.
            offered.append(True)
            if type(modal).__name__ != "SetupAssistant":
                raise _Failed(f"the window offered after the update is a {type(modal).__name__}")
            modal.reject()

        if update:
            # Cancel changes nothing of the old setup.
            self._in_modal(show, decline_offer)
            self._readings["setup_offer"] = "offered once after the update"
        else:
            show()
        broken = sorted(path.name for path in self._root.glob("ocr.toml.broken*"))
        if broken:
            raise _Failed(f"the app could not read the old settings and copied {broken} aside")
        screen = QApplication.primaryScreen()
        self.platform = QApplication.platformName()
        self.screen = "" if screen is None else f"{screen.size().width()}x{screen.size().height()}"
        self.versions = {"app": __version__, "qt": qVersion()}
        self._screenshot("upgraded-window")

    def _upgrade_queue(self) -> None:
        """The old run's documents are in the queue, and the store still holds what it had."""
        old_input = str(self._old_settings.get("input", "") or "")
        expected = self._documents_under(Path(old_input)) if old_input else []
        if expected:
            self._expect_queue(Path(old_input), expected, "the documents of the old run")
        else:
            self._write_inputs()
            if old_input != str(self._inputs()):
                self._changed_settings.add("input")
            self._choose_folder(
                _handles.INPUT_FOLDER_BUTTON,
                _handles.INPUT_PATH,
                self._inputs(),
                title=dlg.select_input_folder().title,
            )
            self._expect_queue(
                self._inputs(),
                self._documents_under(self._inputs()),
                "the documents the walk wrote",
            )
        config = self._config()
        store = _state_store(config)
        queued = self._queue().queued_source_ids()
        for source_id in queued:
            name = Path(source_id).name
            state = store.load(Path(source_id))
            self._had_review[source_id] = bool(state is not None and state.answer_review)
            document = self._service.documents.check_document(config, Path(source_id))
            if document is None:
                # The earlier version never ran this document: there is nothing to keep of it.
                continue
            self._stored_before[source_id] = document
            if self._had_review[source_id] and document.review is None and not self._dropped(name):
                raise _Failed(f"the stored review of {name} is gone and the app did not say so")
        # The earlier version ran the documents it lists: none found means its results are lost.
        if expected and not self._stored_before:
            raise _Failed(f"no stored result for any of {self._names(queued)}")
        self._assert_left_corrections("on opening")
        reviewed = [Path(source).name for source, had in self._had_review.items() if had]
        self._readings["stored"] = (
            f"{len(self._stored_before)} of {len(queued)} documents had a stored result, "
            f"reviews on {reviewed or 'none'}"
        )

    def _upgrade_run(self) -> None:
        """Run the queue: the old results come back, and a document is re-read only by the rules.

        ``READER_VERSION`` and ``AUTO_VERSION`` decide that, not the walk: what it checks is that
        nothing fails, that no document loses its text, and that what was not read again is the
        same text, the same review and the same teacher's work as before.
        """
        table = self._table()
        queued = self._queue().queued_source_ids()
        if not queued:
            raise _Failed("the queue holds no document to run")
        table.selectAll()
        self._recorder.begin()
        self._click_run()
        summary = self._wait_run("the run over the old documents")
        if summary.status is not RunStatus.DONE:
            raise _Failed(
                f"the run ended {summary.status}: {summary.error or list(summary.failed)}"
            )
        if summary.failed or summary.stopped:
            raise _Failed(f"failed {list(summary.failed)}, stopped {list(summary.stopped)}")
        if summary.skipped:
            self._readings["skipped"] = ", ".join(self._names(summary.skipped))
        self._readings["results"] = self._compare_stored(queued)
        self._assert_left_corrections("after the run")
        self._screenshot("upgraded-results")

    def _compare_stored(self, queued: Sequence[str]) -> str:
        """Compare every document with what the store held before the run, and say what changed."""
        config = self._config()
        kept = 0
        read_again: list[str] = []
        for source_id, before in self._stored_before.items():
            name = Path(source_id).name
            now = self._service.documents.check_document(config, Path(source_id))
            if now is None or not now.transcription.strip():
                raise _Failed(f"the upgrade left no text for {name}")
            if now.transcription != before.transcription:
                # The version rules asked for a new reading: the teacher's work on the old text
                # cannot be compared with a new one.
                read_again.append(name)
                continue
            if now.corrected != before.corrected:
                raise _Failed(f"the proofreading of {name} changed although nothing was read again")
            if now.review != before.review:
                raise _Failed(f"the review of {name} changed although nothing was read again")
            if now.work != before.work:
                raise _Failed(f"the teacher's work on {name} changed: {before.work} → {now.work}")
            kept += 1
        fresh = len(queued) - len(self._stored_before)
        return (
            f"{kept} kept their stored text, {fresh} had none, "
            f"read again: {sorted(read_again) or 'none'}"
        )

    def _upgrade_addons(self) -> None:
        """What readiness says about the add-ons, and the update a teacher clicks when it says so."""
        outdated = self._service.addons.addons_outdated()
        kinds = self._requirement_kinds()
        if not outdated:
            if IssueKind.ADDONS_OUTDATED in kinds:
                raise _Failed("readiness asks for an add-on update the folder does not need")
            self._readings["add-ons"] = "current"
        else:
            if IssueKind.ADDONS_OUTDATED not in kinds:
                raise _Failed("the add-on folder is outdated and readiness does not say so")
            self._update_addons()
            if self._service.addons.addons_outdated():
                raise _Failed("the folder is still outdated after Update add-ons")
            kinds = self._requirement_kinds()
            if IssueKind.ADDONS_OUTDATED in kinds:
                raise _Failed(f"readiness still asks for the update: {sorted(kinds)}")
            self._readings["add-ons"] = "outdated, updated by the walk"
        self._assert_name_detection(kinds)

    def _update_addons(self) -> None:
        """Click *Update add-ons* on the Settings window's Add-ons page, as a teacher does."""

        def in_addons(modal: QDialog) -> None:
            if not isinstance(modal, SettingsWindow):
                raise _Failed(f"All settings opened a {type(modal).__name__}")
            modal.show_page(SettingsPage.ADDONS)
            page = modal.page(SettingsPage.ADDONS)
            banner = (
                None if page is None else page.findChild(QWidget, _handles.ADDONS_UPDATE_BANNER)
            )
            if banner is None:
                raise _Failed(f"the Add-ons page has no {_handles.ADDONS_UPDATE_BANNER}")
            if not banner.isVisible():
                raise _Failed("the Add-ons page hides the update banner")
            button = banner.findChild(QAbstractButton, _handles.ADDONS_UPDATE_BUTTON)
            if button is None:
                raise _Failed(f"the banner has no {_handles.ADDONS_UPDATE_BUTTON}")
            self._save_picture(modal.grab(), "addons-outdated")
            button.click()
            self._settle(lambda: not button.isEnabled(), "the update round to start", UI_S)
            self._settle(
                lambda: button.isEnabled(), "the add-ons to be installed again", ADDON_UPDATE_S
            )
            self._settle(lambda: not banner.isVisible(), "the banner to go away", UI_S)

        self._in_modal(self._action(_handles.ALL_SETTINGS).trigger, in_addons)

    def _requirement_kinds(self) -> set[IssueKind]:
        """Return what readiness says name detection still needs, as kinds."""
        issues = self._service.run_checks.check_stage_requirements(self._config(), "anonymizer")
        return {issue.kind for issue in issues}

    def _assert_name_detection(self, kinds: set[IssueKind]) -> None:
        """Name detection works after the update, or readiness names the add-on that is missing."""
        if self._service.addons.is_addon_available(PRIVACY_ADDON_ID):
            if IssueKind.PRIVACY_ADDON_MISSING in kinds:
                raise _Failed(f"spaCy imports and readiness says it is missing: {sorted(kinds)}")
            models = "the language model is there"
            if IssueKind.NAME_DETECTION_MISSING in kinds:
                models = "the language model is missing, as readiness says"
            self._readings["name detection"] = f"spaCy imports, {models}"
            return
        named = {
            IssueKind.PRIVACY_ADDON_MISSING,
            IssueKind.NAME_DETECTION_MISSING,
            IssueKind.ADDON_RESTART_NEEDED,
        }
        if not named & kinds:
            raise _Failed(f"spaCy is missing and readiness does not name it: {sorted(kinds)}")
        self._readings["name detection"] = f"spaCy is missing: readiness names {sorted(kinds)}"

    def _upgrade_settings(self) -> None:
        """Close the window and read the settings file the app wrote again."""
        self._window.close()
        self._settle(lambda: not self._window.isVisible(), "the window to close", UI_S)
        if not wait_for_background_tasks(BACKGROUND_MS):
            raise _Failed("a background task is still running after the window closed")
        path = self._root / "ocr.toml"
        if not path.is_file():
            raise _Failed(f"the window left no {path.name}")
        now = tomllib.loads(path.read_text(encoding="utf-8"))
        known = {setting.key for setting in SETTINGS}
        lost: list[str] = []
        for key, before in self._old_settings.items():
            if key in self._changed_settings or key not in known:
                continue
            if key not in now:
                lost.append(f"{key} is gone")
            elif not _same_setting(key, before, now[key]):
                lost.append(f"{key} is {now[key]!r}, was {before!r}")
        if lost:
            raise _Failed("; ".join(lost))
        dropped = sorted(set(self._old_settings) - known)
        kept = len(
            [
                key
                for key in self._old_settings
                if key in known and key not in self._changed_settings
            ]
        )
        self._readings["settings"] = f"{kept} values kept" + (
            f", {len(dropped)} key(s) this version does not know: {dropped}" if dropped else ""
        )

    def _upgrade_log(self) -> None:
        """The app logged no error and no traceback while it took the old data in.

        A script run has no log file (``frozen_modes.run_script`` dispatches before logging is
        started), so the walk reads what the app logged through its handler instead.
        """
        bad = [
            line
            for line in self._warnings
            if line.startswith(("ERROR ", "CRITICAL "))
            or "Traceback (most recent call last)" in line
        ]
        if bad:
            raise _Failed("the app logged " + "; ".join(bad[:3]))
        self._readings["log"] = f"{len(self._warnings)} lines at WARNING or above, no error"

    # ── what the upgrade steps read off the app ────────────────────────────

    def _documents_under(self, folder: Path) -> list[Path]:
        """Return the documents the app lists for *folder*, asked of the app's own reader."""
        if not folder.is_dir():
            return []
        return list(self._service.run.collect_input_files_from_dir(folder, recursive=True))

    def _expect_queue(self, folder: Path, expected: Sequence[Path], what: str) -> None:
        """Wait for the queue to hold exactly *expected*, and fail naming what it holds."""
        if not expected:
            raise _Failed(f"{folder} holds no document the app reads")
        wanted = sorted(str(path) for path in expected)
        self._settle(
            lambda: len(self._queue().queued_source_ids()) == len(wanted),
            f"{what} in the queue",
            UI_S * 3,
        )
        listed = sorted(self._queue().queued_source_ids())
        if listed != wanted:
            raise _Failed(
                f"the queue lists {self._names(listed)}, the folder holds {self._names(wanted)}"
            )
        self._readings["queue"] = f"{len(wanted)} documents from {folder}"

    def _assert_left_corrections(self, when: str) -> None:
        """The corrections the earlier walk wrote down are in the texts the app has.

        Asked of the file and not of the store before the run: a correction this version cannot
        read would be missing from both sides of that comparison.
        """
        path = self._root / LEFT_CORRECTIONS
        if not path.is_file():
            self._readings["corrections"] = "the earlier walk left none"
            return
        left: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
        queued = {Path(source).name: source for source in self._queue().queued_source_ids()}
        for name, word in left.items():
            document = None if name not in queued else self._stored(queued[name])
            if document is None or word not in f"{document.transcription}\n{document.corrected}":
                raise _Failed(f"the correction of {name} is gone {when}")
        self._readings["corrections"] = f"kept on {sorted(left)}"

    def _dropped(self, name: str) -> bool:
        """Whether the app said it dropped the stored review of *name*."""
        return any("Dropped the review" in line and name in line for line in self._warnings)
