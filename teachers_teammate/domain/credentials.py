"""Where an API key is kept: the system's secret store, or the app's own key file."""

from __future__ import annotations

from enum import StrEnum


class KeyLocation(StrEnum):
    """Where new keys are kept."""

    KEYCHAIN = "keychain"
    KEY_FILE = "key_file"
    """The file of its own in the config root, readable by the user only."""
