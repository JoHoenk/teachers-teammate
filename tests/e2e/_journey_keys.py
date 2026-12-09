"""The keys journey: a key typed into Settings, found again after a start, and removed.

The teacher saves the key of an online service on Settings → Online services, presses OK, and finds
it there when the app starts again; *Remove* takes it away wherever it is kept.  Which of the two
places that is, the system's own store or a file of the app's own, decides the walk's two checks:
the note the page shows says it, and the store is asked for the key it just wrote.

The walk runs in a folder of its own (``TEACHERS_TEAMMATE_TMPDIR``), where the app has no keychain
at all: the file is what the first three steps prove, on every system.  The last step asks the
*machine's* store instead — the folder override is lifted for as long as the step lasts — so the
Windows Credential Manager, the macOS login keychain or the Secret Service answers there, and the
key it writes is a dummy of its own that it removes again whatever happens.
"""

from __future__ import annotations

try:  # Bazel and a checkout hold the walk's guards as a module of this package
    from tests.e2e._walk import (
        UI_S,
        Journey,
        Walk,
        _Failed,
        write_text_settings,
    )
except ModuleNotFoundError:  # a bundle mounts them beside the script, and no folder joins sys.path
    from _walk import (  # ty: ignore[unresolved-import]
        UI_S,
        Journey,
        Walk,
        _Failed,
        write_text_settings,
    )

from pathlib import Path
import os
import sys
import time
from typing import Any

from PySide6.QtWidgets import QComboBox, QGroupBox, QLabel, QLineEdit, QPushButton

from teachers_teammate.domain.credentials import KeyLocation
from teachers_teammate.domain.providers import PROVIDERS
from teachers_teammate.gui import _handles
from teachers_teammate.gui.settings import SettingsPage
from teachers_teammate.infrastructure.credential_store import CredentialStore, key_file
from teachers_teammate.texts import credentials as keys_text


#: The one document the walk's folder holds: no step queues it, and a journey writes its inputs.
NOTE_NAME = "Elternbrief.txt"
NOTE_TEXT = "Liebe Eltern, der Ausflug beginnt um acht Uhr."

#: The key the walk types: a value no service accepts, so a request made with it would fail loudly.
KEY = "walkthrough-key-not-a-real-one"

#: What the last step writes into the machine's own store, and removes again.
ACCOUNT = f"TEACHERS_TEAMMATE_WALK_{os.getpid()}_{time.monotonic_ns()}"

_VARIABLE = "TEACHERS_TEAMMATE_TMPDIR"

#: Where the machine's own store keeps a key, by system.  Windows and macOS have one, and a store
#: that refuses (a locked login keychain, no backend in the frozen app) is the failure this step is
#: for: the app then falls back to its file, which would pass a check that accepts both.  A Linux
#: machine has a Secret Service or has not (a container), and either is right.
STORES: dict[str, frozenset[KeyLocation]] = {
    "win32": frozenset({KeyLocation.KEYCHAIN}),
    "darwin": frozenset({KeyLocation.KEYCHAIN}),
    "linux": frozenset({KeyLocation.KEYCHAIN, KeyLocation.KEY_FILE}),
}


def expected_locations(platform: str = sys.platform) -> frozenset[KeyLocation]:
    """Return the places a key written to *platform*'s own store may end up in."""
    return STORES["linux" if platform.startswith("linux") else platform]


def env_key() -> str:
    """Return the key of the first service whose key this machine does not hold in its environment.

    A variable the environment holds is used instead of a saved one (``ApiKeys.key``), so the walk
    picks one it can save: on a machine where a teacher exported a key, no step could tell a saved
    key from the environment's.

    Raises:
        _Failed: every service's key is exported here, so there is nothing to save.
    """
    for name in sorted(PROVIDERS):
        info = PROVIDERS[name]
        if info.needs_api_key and info.env_key and not os.environ.get(info.env_key):
            return info.env_key
    raise _Failed("every online service's key is set in the environment, so none can be saved")


def write_inputs(folder: Path) -> None:
    """Draw the one document the walk's folder holds."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / NOTE_NAME).write_text(NOTE_TEXT, encoding="utf-8")


def _settings(root: Path, _server: Any) -> None:
    """Write the settings the walk runs with: no reading, no proofreading, no run at all."""
    write_text_settings(root, None, language="English")


#: The steps of the walk of a key: where it goes, and taking it away again.
STEPS: tuple[tuple[str, str], ...] = (
    ("start", "_step_start"),
    ("save", "_step_save"),
    ("where", "_step_where"),
    ("remove", "_step_remove"),
    ("system-store", "_step_system_store"),
)

#: The criteria of ``docs/requirements`` each step of this journey verifies, by step name.
CRITERIA: dict[str, list[str]] = {
    "where": ["Keep_Api_Keys_Keychain_Or_Own_File"],
    "remove": ["Keep_Api_Keys_Remove"],
    "system-store": ["Keep_Api_Keys_Keychain_Or_Own_File"],
}

#: The keys journey: one key saved, found again after a start, and removed.  It is the install
#: jobs' walk: it asks the machine's own secret store, which a build sandbox does not have.
KEYS = Journey(
    name="keys",
    settings=_settings,
    inputs=write_inputs,
    steps=STEPS,
    criteria=CRITERIA,
    needs=frozenset({"secret_store"}),
)


class KeysWalk(Walk):
    """A teacher saving the key of an online service, and removing it again."""

    JOURNEY = KEYS

    def _shut_down(self) -> None:
        """Close the window, and take the walk's key out of the store it was kept in."""
        try:
            super()._shut_down()
        finally:
            try:
                CredentialStore().remove(env_key())
            except OSError:  # the walk ends either way, and the key was a dummy
                pass

    # ── the steps ─────────────────────────────────────────────────────────

    def _step_start(self) -> None:
        """Build the real window and show it; no key is saved yet."""
        self._open_window()

    def _step_save(self) -> None:
        """Pick the service, type the key, press OK; the app keeps it and asks nobody."""

        def save(page: Any) -> None:
            key = env_key()
            box = self._of(page, QComboBox, _handles.KEY_ADD_BOX)
            choice = box.findData(key)
            if choice < 0:
                raise _Failed(f"the page offers no row for {key}")
            box.setCurrentIndex(choice)
            self._of(page, QPushButton, _handles.KEY_ADD_BUTTON).click()
            self._typed(page, key).setText(KEY)

        self._in_settings(SettingsPage.ONLINE_SERVICES, save)
        if self._service.keys.key(env_key()) != KEY:
            raise _Failed(f"the app does not hold the key it just saved for {env_key()}")
        asked = [one for one in self._answers.record if one["step"] == "save"]
        if asked:
            raise _Failed(f"saving a key asked the teacher something: {asked}")

    def _step_where(self) -> None:
        """Start the app again: the row shows the key, and the store says where it is kept."""
        self._reopen_window()
        where = self._service.keys.location()
        if where is not KeyLocation.KEY_FILE:
            raise _Failed(f"the walk keeps its folder, so a key here goes to a file, not {where}")

        def look(page: Any) -> None:
            shown = self._of(page, QLabel, _handles.KEY_GROUP_NOTE).text()
            if shown != keys_text.GROUP_NOTE_FILE:
                raise _Failed(f"the page says {shown!r}, not {keys_text.GROUP_NOTE_FILE!r}")
            self._holding(page, KEY)

        self._in_settings(SettingsPage.ONLINE_SERVICES, look)
        if CredentialStore().get(env_key()) != KEY:
            raise _Failed(f"the key file {key_file()} does not hold the saved key")
        if sys.platform != "win32":
            mode = key_file().stat().st_mode & 0o777
            if mode != 0o600:
                raise _Failed(f"the key file is readable as {mode:o}, not 600")
        self._readings["where"] = f"{where}: {key_file().name}"

    def _step_remove(self) -> None:
        """Remove the key in the window; it is gone from the store once OK is pressed."""

        def remove(page: Any) -> None:
            field = self._holding(page, KEY)
            button = field.parent().findChild(QPushButton, _handles.KEY_REMOVE)
            if button is None:
                raise _Failed("the row of the saved key offers no Remove")
            if not button.isEnabled():
                raise _Failed("Remove is disabled for a key the row shows")
            button.click()
            self._settle(
                lambda: not [one for one in self._fields(page) if one.text() == KEY],
                "the row of the key to go",
                UI_S,
            )

        self._in_settings(SettingsPage.ONLINE_SERVICES, remove)
        if CredentialStore().get(env_key()):
            raise _Failed(f"the removed key is still in the store: {key_file()}")
        if self._service.keys.key(env_key()):
            raise _Failed(f"the app still uses the removed key of {env_key()}")
        self._readings["remove"] = f"{key_file().name} holds no key"

    def _step_system_store(self) -> None:
        """Write one dummy key through the machine's own store, and take it away again."""
        previous = os.environ.pop(_VARIABLE, None)
        store = CredentialStore()
        try:
            where = store.set(ACCOUNT, KEY)
            if where not in expected_locations():
                raise _Failed(f"the key went to {where}, not to {sorted(expected_locations())}")
            if store.get(ACCOUNT) != KEY:
                raise _Failed(f"the store at {where} did not give the key back")
            if where is KeyLocation.KEY_FILE and sys.platform != "win32":
                mode = key_file().stat().st_mode & 0o777
                if mode != 0o600:
                    raise _Failed(f"the key file is readable as {mode:o}, not 600")
            store.remove(ACCOUNT)
            if store.get(ACCOUNT):
                raise _Failed("the key the step wrote is still in the store")
        finally:
            try:
                store.remove(ACCOUNT)
            except OSError:  # the step ends either way, and the key was a dummy
                pass
            finally:
                if previous is not None:
                    os.environ[_VARIABLE] = previous
        self._readings["system-store"] = str(where)

    # ── what the steps read on the page ───────────────────────────────────

    def _fields(self, page: Any) -> list[QLineEdit]:
        """Return the key fields of the saved keys, one per key.

        Only the group's own: the AI models page has a key field of its own, built from the same
        row, and a search of the whole window would count it too.
        """
        group = self._of(page, QGroupBox, _handles.KEY_GROUP)
        return list(group.findChildren(QLineEdit, _handles.KEY_FIELD))

    def _typed(self, page: Any, key: str) -> QLineEdit:
        """Return the one key field a service added a moment ago brings, and fail while it is not.

        A row the page loaded shows the key the app holds; *key* is one this machine's environment
        does not set, so the row is new and its field is the only empty one.
        """
        empty = [field for field in self._fields(page) if not field.text()]
        if len(empty) != 1:
            raise _Failed(f"adding {key} brought {len(empty)} empty key fields, not one")
        return empty[0]

    def _holding(self, page: Any, value: str) -> QLineEdit:
        """Return the one key field showing *value*, and fail while the page shows none or two."""
        holding = [field for field in self._fields(page) if field.text() == value]
        if len(holding) != 1:
            raise _Failed(f"{len(holding)} key fields show the saved key, not one")
        return holding[0]
