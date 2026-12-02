"""The GUI's own settings store: window geometry, the last page of a window, the preview's eye.

Pipeline settings live in ``ocr.toml`` (see
:class:`~teachers_teammate.infrastructure.settings_store.TomlSettingsFile`); this is the little
store Qt keeps for the windows.  One module, so the store a window writes to is decided in one
place: the location comes from ``gui_store_location()``, and a run of the app walkthrough or a test
sets ``TEACHERS_TEAMMATE_TMPDIR`` and its GUI state lands in that folder as an INI file instead of
the developer's own settings.

The main window hands this store to the key store once at start, to move a key an earlier version
kept there into the keychain or the key file.  The command line, which may not import the GUI, opens
the same store for that one purpose in ``cli_composition.py``.
"""

from __future__ import annotations

import os

from PySide6.QtCore import QSettings

from ..config import StoreLocation, override_folder


def gui_store_location() -> StoreLocation:
    """Return where the GUI keeps its settings: an INI file in the override folder, else native."""
    return StoreLocation.at(override_folder(os.environ))


def app_settings() -> QSettings:
    """Return the GUI's settings: an INI file in the override folder, else the native store."""
    location = gui_store_location()
    if location.ini_file is not None:
        return QSettings(str(location.ini_file), QSettings.Format.IniFormat)
    return QSettings(location.organization, location.application)
