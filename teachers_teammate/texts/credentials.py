"""The access keys (API keys) of the online AI services: their list, rows and notes."""

from __future__ import annotations

from .settings import PAGE_AI_MODELS

SHOW_KEY = "Show"
HIDE_KEY = "Hide"
KEY_PLACEHOLDER = "Paste your API key here"
REMOVE_KEY = "Remove"
ADD_KEY = "Add key"
GROUP_TITLE = "Access keys (API keys)"
#: Opens both notes: the key list shows the keys that are also entered under the service.
_GROUP_NOTE_SAME_KEYS = (
    "A key is what an online service gives you to use its AI. You can also enter it under "
    f"the service on {PAGE_AI_MODELS}; here you see all of them, can remove one, or add "
    "one for another service. "
)
GROUP_NOTE_KEYCHAIN = (
    _GROUP_NOTE_SAME_KEYS + "Keys are kept in your system's secret store (keychain) and loaded "
    "automatically when the app starts. A key set in the environment before launching takes "
    "priority. A key you enter is used right away and saved when you press OK."
)
GROUP_NOTE_FILE = (
    _GROUP_NOTE_SAME_KEYS + "No system keychain was found, so keys are kept in a file of their "
    "own on this computer that only your user account can read (they are not encrypted), and "
    "loaded automatically when the app starts. A key set in the environment before launching "
    "takes priority. A key you enter is used right away and saved when you press OK."
)
KEY_LINE_OUTSIDE = (
    "Set outside the app (environment variable). It is used instead of a key saved here."
)
KEY_LINE_KEYCHAIN = "Kept in your system's keychain."
KEY_LINE_FILE = "Kept in a file only your user account can read, not encrypted (no keychain)."
KEY_LINE_GET_KEY = "Get a key at {link}."


def key_line_get_key(link: str) -> str:
    """Return the sentence that says where to get a key; *link* is already markup."""
    return KEY_LINE_GET_KEY.format(link=link)


# ── Whether the key works ─────────────────────────────────────────────────────

KEY_CHECKING = "Checking the key with {service}…"
KEY_WORKS = "✓ {service} accepted the key."
KEY_FAILED = "✗ {reason}."
KEY_UNCHECKED = "{service} cannot be asked about the key ahead of time; the first run uses it."
CHECK_KEY_AGAIN = "Check again"
CHECK_KEY = "Check the key with {service}"


def key_checking(service: str) -> str:
    """Return the line shown while *service* is asked whether it takes the key."""
    return KEY_CHECKING.format(service=service)


def check_key(service: str) -> str:
    """Return the link that asks *service* whether it takes the key shown."""
    return CHECK_KEY.format(service=service)


def key_works(service: str) -> str:
    """Return the line shown when *service* answered with the key."""
    return KEY_WORKS.format(service=service)


def key_failed(reason: str) -> str:
    """Return the line shown when the service could not be asked with the key, *reason* why."""
    return KEY_FAILED.format(reason=reason[:1].upper() + reason[1:])


def key_unchecked(service: str) -> str:
    """Return the line shown for a service that has nothing to ask about a key."""
    return KEY_UNCHECKED.format(service=service)


# ── Why a key or an answer was not kept (``Message`` keys) ──────────────────────

CONFIG_FILE_NOT_WRITTEN = "The file {file} in the app's settings folder could not be written"
KEYCHAIN_REFUSED = "the system's keychain did not accept the key"


def config_file_not_written(file: str) -> str:
    """Return why a file of the app's own in the settings folder was not changed."""
    return CONFIG_FILE_NOT_WRITTEN.format(file=file)
