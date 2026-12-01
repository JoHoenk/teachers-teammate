"""Where the API keys of the online AI services are kept.

A key goes to the system's own secret store when there is one -- the macOS Keychain, the
Windows Credential Manager, or the Secret Service on Linux (GNOME Keyring, KWallet,
KeePassXC) -- through the ``keyring`` package.  Where there is none (a Linux session without
a desktop keyring, a minimal install, ``keyring`` missing), the key is kept in a file of its
own in the config root, readable by its user only (mode ``0600`` on POSIX, set before the key is
in it; on Windows the profile's access control list already keeps every file there to its
owner).  :meth:`CredentialStore.location` says which of the two is in use, so the Settings window
never claims more than is true.

An earlier version kept that fallback in the window store (``QSettings``, an INI file under
``~/.config`` on Linux and the registry on Windows), which is where the app remembers its window
layout.  A key still there moves out when the window starts or the key is first read: into the
secret store when there is one, else into the key file, and the old copy is then deleted
(:meth:`CredentialStore.migrate`).  The window store is never written to.

The keys reach :class:`~..application.api_keys.ApiKeys`, never the environment: a key set in the
environment before the app started always wins, and the app writes none.

Under ``TEACHERS_TEAMMATE_TMPDIR`` (a test, the smoke test, the app walkthrough) there is no
secret store: the folder holds everything of the run, and the teacher's own keys stay out of it.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import ModuleType
from typing import Protocol

from ..atomic_file import write_text_atomic
from ..config import override_root
from ..domain.credentials import KeyLocation
from ..exceptions import KeychainRefusedError
from ..messages import keychain_refused, kind_of, log_failure
from .storage_root import config_file_written, resolve_config_root

LOG = logging.getLogger(__name__)

#: The service name the keys are filed under in the secret store.
KEYRING_SERVICE = "TeachersTeammate"

#: The file a key is kept in when there is no keychain: one file of its own in the config root,
#: so it is not mistaken for the settings and so *restore defaults* cannot reach it.
KEY_FILE_NAME = "keys.json"

#: Where a key file that is no JSON object is moved before a new one is written: the keys in it
#: may still be read by hand, and nothing of it is ever read as a key.
DAMAGED_KEY_FILE_NAME = "keys.json.damaged"

#: Read and write for its user, nothing for anyone else.
_OWNER_ONLY = 0o600

_LEGACY_GROUP = "credentials"
"""The group an earlier version kept the keys under in the window store."""


class _WindowStore(Protocol):
    """The window store an earlier version kept a plain-text key in (``LegacyKeyStore``)."""

    def value(self, key: str, /) -> object:
        """Return what is stored under *key*, or ``None`` when nothing is."""
        ...

    def remove(self, key: str, /) -> None:
        """Forget what is stored under *key*."""
        ...


def key_file() -> Path:
    """Return the file a key is kept in without a keychain: ``keys.json`` in the config root."""
    return resolve_config_root() / KEY_FILE_NAME


def _keyring() -> ModuleType | None:
    """Return the ``keyring`` module if it is installed and has a usable backend, else ``None``.

    ``keyring`` picks its backend from what the system offers; with none it falls back to a
    "fail" backend whose priority is 0, which must not count as a store.  An override folder
    means no store at all.
    """
    if override_root() is not None:
        return None
    try:
        import keyring  # noqa: PLC0415
    except ImportError:
        return None
    try:
        backend = keyring.get_keyring()
        return keyring if getattr(backend, "priority", 0) > 0 else None
    except Exception as exc:  # noqa: BLE001  # a broken backend is "no keychain", whatever it raised
        LOG.debug("keyring backend could not be loaded: %s", kind_of(exc))
        return None


def _log_keychain_refusal(what: str, error: Exception) -> None:
    """Write down that the keychain refused a key: expected (locked, prompt cancelled), no bug."""
    refusal = KeychainRefusedError(keychain_refused())
    refusal.__cause__ = error
    log_failure(LOG, what, refusal)


class CredentialStore:
    """Read, write and remove API keys; the secret store first, the key file as fallback."""

    # ── where ─────────────────────────────────────────────────────────────────

    @staticmethod
    def location() -> KeyLocation:
        """Return where a key saved now would be kept."""
        return KeyLocation.KEYCHAIN if _keyring() is not None else KeyLocation.KEY_FILE

    # ── single keys ───────────────────────────────────────────────────────────

    def get(self, env_key: str) -> str:
        """Return the stored key for *env_key* (``""`` when there is none).

        A copy in the key file wins over the keychain: it only exists because a keychain
        write failed, so it is the newer key.
        """
        plain = self._file_values().get(env_key, "")
        if plain:
            return plain
        keyring = _keyring()
        if keyring is not None:
            try:
                value = keyring.get_password(KEYRING_SERVICE, env_key)
            except Exception as exc:  # noqa: BLE001  # locked or cancelled keyring: use the file copy
                LOG.debug("keyring read failed for %s: %s", env_key, kind_of(exc))
                value = None
            if value:
                return str(value)
        return ""

    def set(self, env_key: str, value: str) -> KeyLocation:
        """Store *value* for *env_key* and return where it ended up.

        If the secret store refuses (locked, prompt cancelled), the key is kept in the key file
        instead, so typing it never loses it.

        Raises:
            ConfigFileNotWrittenError: the key file cannot be written (an ``OSError``), and the
                key would be lost or shadowed by an older copy in it.
        """
        keyring = _keyring()
        if keyring is not None:
            try:
                keyring.set_password(KEYRING_SERVICE, env_key, value)
            except Exception as exc:  # noqa: BLE001  # locked or cancelled keyring: the file keeps it
                _log_keychain_refusal(f"{env_key} is kept in the key file", exc)
                # An older key still in the keychain would otherwise be read first and
                # shadow the new one.  If that delete fails too, ``get`` and :meth:`migrate`
                # still prefer the file copy (see :meth:`get`).
                self._delete_keyring_value(keyring, env_key)
            else:
                self._drop_file_value(env_key)
                return KeyLocation.KEYCHAIN
        self._store_file_value(env_key, value)
        return KeyLocation.KEY_FILE

    def remove(self, env_key: str) -> None:
        """Forget the key for *env_key* wherever it is kept.

        Raises:
            ConfigFileNotWrittenError: the key file holds the key and cannot be written.
        """
        keyring = _keyring()
        if keyring is not None:
            self._delete_keyring_value(keyring, env_key)
        self._drop_file_value(env_key)

    @staticmethod
    def _delete_keyring_value(keyring: ModuleType, env_key: str) -> None:
        try:
            keyring.delete_password(KEYRING_SERVICE, env_key)
        except Exception as exc:  # noqa: BLE001  # nothing stored (PasswordDeleteError) or locked
            LOG.debug("keyring delete failed for %s: %s", env_key, kind_of(exc))

    # ── an old plain-text key ─────────────────────────────────────────────────

    def migrate(self, env_key: str, legacy: _WindowStore | None = None) -> None:
        """Bring a key left outside the keychain where it belongs now.

        A key *legacy* (the window store an earlier version kept it in) still holds moves into
        the keychain, or into the key file when there is none.  A copy in the key file is newer
        than one in the window store, so it wins where both exist.  A keychain that refuses the
        key -- locked, the prompt cancelled -- leaves it in the key file, where it is read from;
        it never goes back to the window store.  A plain copy in the key file, written when the
        keychain refused the key, moves into the keychain now, which may accept it.  Every plain
        copy the key no longer needs is deleted; one that could not be written anywhere stays,
        and the next start tries again.
        """
        old = self._legacy_value(legacy, env_key)
        in_file = self._file_values().get(env_key, "")
        plain = in_file or old
        if not plain:
            return
        keyring = _keyring()
        if keyring is None:
            self._keep_in_file(env_key, plain, legacy)
            return
        try:
            keyring.set_password(KEYRING_SERVICE, env_key, plain)
        except Exception as exc:  # noqa: BLE001  # a locked keychain: the key file keeps the key
            _log_keychain_refusal(f"{env_key} was not moved into the keychain", exc)
            self._keep_in_file(env_key, plain, legacy)
            return
        try:
            self._drop_file_value(env_key)
        except OSError as exc:
            # The plain copy stays; ``get`` prefers it, and it holds the key the keychain holds.
            log_failure(LOG, f"The plain copy of {env_key} stays", exc)
        self._remove_legacy_value(legacy, env_key)

    def _keep_in_file(self, env_key: str, value: str, legacy: _WindowStore | None) -> None:
        """Keep *value* in the key file, and drop the copy *legacy* holds once it is there."""
        if self._file_values().get(env_key) != value:
            try:
                self._store_file_value(env_key, value)
            except OSError as exc:
                # Nothing is lost: the old copy stays where it is, and the next start tries again.
                log_failure(LOG, f"{env_key} was not moved into the key file", exc)
                return
        self._remove_legacy_value(legacy, env_key)

    @staticmethod
    def _legacy_value(legacy: _WindowStore | None, env_key: str) -> str:
        """Return the key *legacy* still holds for *env_key* (``""`` when it holds none)."""
        if legacy is None:
            return ""
        value = legacy.value(_LEGACY_GROUP + "/" + env_key)
        return value if isinstance(value, str) else ""

    @staticmethod
    def _remove_legacy_value(legacy: _WindowStore | None, env_key: str) -> None:
        if legacy is not None:
            legacy.remove(_LEGACY_GROUP + "/" + env_key)

    # ── the key file ─────────────────────────────────────────────────────────

    def _file_values(self) -> dict[str, str]:
        """Return every key the file holds, by name (``{}`` when it holds none or is unreadable)."""
        try:
            return self._read_file_values()
        except (OSError, ValueError) as exc:
            LOG.warning("the key file could not be read: %s", kind_of(exc))
            return {}

    @staticmethod
    def _read_file_values() -> dict[str, str]:
        """Return every key the file holds, by name.

        Raises:
            OSError: the file is there but cannot be read.
            ValueError: the file is no JSON object.
        """
        try:
            text = key_file().read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}  # no key file yet: no key is stored in one
        stored = json.loads(text)
        if not isinstance(stored, dict):
            raise ValueError  # a list or a number: as damaged as text that is no JSON
        return {str(name): str(value) for name, value in stored.items() if value}

    def _store_file_value(self, env_key: str, value: str) -> None:
        """Keep *value* for *env_key* in the key file, beside the keys it already holds.

        A damaged file is moved aside first, never written over.

        Raises:
            ConfigFileNotWrittenError: the file cannot be read, moved aside or written; the key
                is then not stored.
        """
        path = key_file()
        with config_file_written(KEY_FILE_NAME):
            try:
                values = self._read_file_values()
            except ValueError as exc:
                LOG.warning("the key file is damaged and is set aside: %s", kind_of(exc))
                path.replace(path.with_name(DAMAGED_KEY_FILE_NAME))
                values = {}
            values[env_key] = value
            self._write_file_values(values)

    def _drop_file_value(self, env_key: str) -> None:
        """Delete the plain copy of *env_key*, if the key file holds one.

        Raises:
            ConfigFileNotWrittenError: the file holds the copy and cannot be written.
        """
        values = self._file_values()
        if values.pop(env_key, None) is None:
            return  # no copy, or a file that cannot be read: nothing of it is read as a key
        with config_file_written(KEY_FILE_NAME):
            self._write_file_values(values)

    @staticmethod
    def _write_file_values(values: dict[str, str]) -> None:
        text = json.dumps(values, indent=2, sort_keys=True) + "\n"
        write_text_atomic(key_file(), text, mode=_OWNER_ONLY)
