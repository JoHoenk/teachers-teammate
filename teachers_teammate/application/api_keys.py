"""The API keys the app uses, out of the store and the environment.

A key the teacher saved in Settings is kept by the store (the system's keychain, or a file of
the app's own that only the user can read); a key typed into the open Settings window stays in
this object.  The environment is only read, through the callable the composition root hands in: a
key exported before the app started is found just the same, and the window says where it came
from.  Nothing a child process inherits sees a key
the teacher gave this app, and neither does a library that reads the environment on its own.

The store is asked on first use of a key and the answer is remembered, ``"no key"`` included: a
keychain read can ask the teacher to unlock it, so a run that asks nothing online never touches
the keychain.  A key an earlier version left in the window store moves on that first use too.

Which providers there are, and what each one's key is called, is the domain's table.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from ..domain.credentials import KeyLocation
from ..domain.providers import PROVIDERS, provider_info
from .ports import LegacyKeyStore, SecretStore


class ApiKeys:
    """The API keys of the online AI services: what the app holds, the environment, the store."""

    def __init__(self, store: SecretStore, environment: Callable[[str], str | None]) -> None:
        self._store = store
        #: The environment's answer for a variable's name — ``os.environ.get`` where the root
        #: builds this, so this layer reads no environment of its own.
        self._environment = environment
        #: The window store an earlier version kept plain-text keys in, once one is handed over.
        self._legacy: LegacyKeyStore | None = None
        #: The keys the app holds, by environment-variable name.  A name that is here wins over
        #: the environment, so a key typed into Settings takes effect for the rest of the session.
        self._held: dict[str, str] = {}
        #: What the store answered for a name, ``""`` included, so the keychain is asked once.
        self._stored: dict[str, str] = {}

    def key_for(self, provider: str) -> str | None:
        """Return the key of *provider*, or ``None`` when the app has none for it."""
        info = provider_info(provider)
        env_key = info.env_key if info is not None else ""
        return (self.key(env_key) or None) if env_key else None

    def key(self, env_key: str) -> str:
        """Return the key for *env_key*: what the app holds, else the environment's, else the stored."""
        if env_key in self._held:
            return self._held[env_key]
        from_environment = (self._environment(env_key) or "").strip()
        if from_environment:
            return from_environment
        if env_key not in self._stored:
            self._store.migrate(env_key, self._legacy)
            self._stored[env_key] = self._store.get(env_key).strip()
        return self._stored[env_key]

    def held(self, env_key: str) -> str | None:
        """Return what the app holds for *env_key*, or ``None`` when it holds nothing."""
        return self._held.get(env_key)

    def remember(self, env_key: str, value: str | None) -> None:
        """Hold *value* for *env_key*, or hold nothing again when *value* is ``None``."""
        if value is None:
            self._held.pop(env_key, None)
        else:
            self._held[env_key] = value.strip()

    def set_outside_app(self, env_key: str) -> bool:
        """Return whether *env_key* is set in the environment, i.e. outside the app."""
        return env_key not in self._held and bool((self._environment(env_key) or "").strip())

    # ── the store ─────────────────────────────────────────────────────────────

    def load_stored(self, env_keys: Iterable[str], legacy: LegacyKeyStore | None = None) -> None:
        """Hand the stored keys to the app, where the app reads them (a key in the environment wins).

        *env_keys* are the names the providers use; a secret store cannot be listed.  *legacy* is
        the window store an earlier version kept a plain-text key in: a key still there moves
        where a key belongs now, which is why only the windows hand one over.
        """
        for env_key in env_keys:
            self._store.migrate(env_key, legacy)
            if self.set_outside_app(env_key):
                continue
            value = self._store.get(env_key).strip()
            self._stored[env_key] = value
            if value:
                self.remember(env_key, value)

    def move_old_keys_on_use(self, legacy: LegacyKeyStore) -> None:
        """Move a key *legacy* still holds where a key is kept now, the first time it is read.

        The command line hands the window store over at start; nothing is moved, and the
        keychain is not touched, until a command reads a key.  The windows move every key at
        once in :meth:`load_stored`.
        """
        self._legacy = legacy

    def save(self, env_key: str, value: str) -> KeyLocation:
        """Keep *value* for *env_key* in the store, and return where it ended up.

        Raises:
            OSError: the store could not keep it; the app still holds it for this session.
        """
        value = value.strip()
        location = self._store.set(env_key, value)
        self._stored[env_key] = value
        return location

    def forget(self, env_key: str) -> None:
        """Forget the key for *env_key* wherever it is kept.

        Raises:
            OSError: a plain copy of the key could not be deleted.
        """
        self._store.remove(env_key)
        self._stored[env_key] = ""

    def forget_all(self) -> None:
        """Forget every provider's key: what the uninstaller runs before the program files go.

        Raises:
            OSError: a key could not be deleted; every other key is forgotten all the same.
        """
        failure: OSError | None = None
        for env_key in self._provider_env_keys():
            try:
                self.forget(env_key)
            except OSError as exc:
                # The next provider's key still goes; the first failure is raised at the end.
                failure = failure or exc
        if failure is not None:
            raise failure

    def _provider_env_keys(self) -> list[str]:
        """Return the names of the providers' keys, each once."""
        names = []
        for info in PROVIDERS.values():
            if info.env_key and info.env_key not in names:
                names.append(info.env_key)
        return names

    def location(self) -> KeyLocation:
        """Return where a key saved now would be kept."""
        return self._store.location()
