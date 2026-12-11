"""API keys for the online AI services: one draft per key, shown in two places.

Keys are not part of the pipeline settings.  The app's key store keeps them in the system's
secret store (Keychain, Credential Manager, Secret Service) when there is one, otherwise in a
file of the app's own that only its user can read, and the note on the group says which.  Saved
keys are handed to the app at start-up, where a key set before the app started takes priority
(see ``MainWindow._load_credentials_from_settings``).

While the Settings window is open, a key is edited as an :class:`ApiKeyDrafts` entry that every
page shares.  A key takes effect as soon as it is committed -- the providers ask the app for it
when they list their models, so the list can load and check it before OK -- it goes into the
store only on OK, and every other way out of the window puts it back.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import html
import logging
from urllib.parse import urlparse

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...application.ai_resources import ProviderModels, ProviderService
from ...application.api_keys import ApiKeys
from ...domain.credentials import KeyLocation
from ...domain.model_listing import KeyCheck, KeyState
from ...messages import log_failure, message_of, model_list_unexpected
from ...texts import credentials as keys_text
from ...texts import dialogs as dlg
from .. import _handles, _html, _theme
from .._background import LatestTask
from .._errors import show_failure, show_notice
from .._timers import single_shot

_logger = logging.getLogger(__name__)

#: How long after the last keystroke a typed key counts as entered.
COMMIT_DELAY_MS = 800


@dataclass(frozen=True)
class StoredKeys:
    """What OK did with the keys the window changed."""

    in_file: list[str] = field(default_factory=list)
    """Kept in the key file although the keychain is in use (it refused them)."""
    not_saved: list[str] = field(default_factory=list)
    """Kept nowhere: the app holds them until it closes."""
    error: OSError | None = None
    """Why the first of :attr:`not_saved` was not kept."""


class ApiKeyDrafts(QObject):
    """The API keys as edited in the open Settings window, shared by every page.

    A key takes effect as soon as it is committed (the providers ask the app for it when they
    list their models), it goes into the store only on OK (:meth:`apply`), and every other way
    out of the window puts what the app held back (:meth:`discard`).  The environment is never
    written: only a key the teacher exported is read from there.

    A key that is set is checked at once, in the background (:meth:`check`): the service is asked
    for its models with it, and every row that shows the key says what came back.
    """

    #: The key of this environment variable changed (only on a real change).
    changed = Signal(str)
    #: The check of this environment variable's key started or ended: :meth:`key_check` says which.
    check_changed = Signal(str)

    def __init__(
        self,
        providers: ProviderService,
        keys: ApiKeys,
        models: ProviderModels,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._providers = providers
        self._keys = keys
        self._models = models
        #: The last check of each key in this window; a key being checked is in ``_checking``.
        self._checks: dict[str, KeyCheck] = {}
        self._checking: set[str] = set()
        self._check_tasks: dict[str, LatestTask] = {}
        #: What the key was when the window first touched it, and what the app held for it then
        #: (``None`` = nothing, so the environment's counts again), which :meth:`discard` puts back.
        self._initial: dict[str, str] = {}
        self._held_before: dict[str, str | None] = {}
        self._location: KeyLocation | None = None

    # ── what the services need ────────────────────────────────────────────────

    def titles(self) -> dict[str, str]:
        """Return ``{env_key: title}``: providers that share one key (Mistral, Mistral EU) share a title."""
        names: dict[str, list[str]] = {}
        for provider in self._providers.list_providers():
            env_key = self._providers.env_key(provider)
            if env_key:
                names.setdefault(env_key, []).append(self._providers.display_name(provider))
        return {env_key: " · ".join(titles) for env_key, titles in names.items()}

    def env_key_of(self, provider: str) -> str:
        """Return the environment variable *provider* reads its key from (``""`` = needs none)."""
        service = self._providers
        return service.env_key(provider) if service.provider_needs_key(provider) else ""

    def providers_of(self, env_key: str) -> list[str]:
        """Return the providers that read their key from *env_key* (Mistral and Mistral EU share)."""
        return [
            provider
            for provider in self._providers.list_providers()
            if self._providers.env_key(provider) == env_key
        ]

    def key_url_of(self, env_key: str) -> str:
        """Return the page where a key for *env_key* is created (``""`` when no provider says)."""
        return self._providers.key_page(env_key)

    # ── values ────────────────────────────────────────────────────────────────

    def value(self, env_key: str) -> str:
        """Return the key as it is now: what the app holds, else the environment's.

        The store is read once, at start-up: a keychain read can ask the user to unlock it, so
        it never happens while this window is open.
        """
        return self._keys.key(env_key) if env_key else ""

    def set_outside_app(self, env_key: str) -> bool:
        """Return whether the key was set outside the app, i.e. exported before it started."""
        return self._keys.set_outside_app(env_key)

    def location(self) -> KeyLocation:
        """Return where a saved key would be kept (asked once per window)."""
        if self._location is None:
            self._location = self._keys.location()
        return self._location

    def set(self, env_key: str, value: str) -> None:
        """Use *value* for *env_key* from now on; an empty value means "no key for now".

        Setting the value the key already has does nothing: no snapshot, no signal, so the two
        views of a key cannot echo each other.  Both sides are compared stripped, so a key that
        only came from the environment is not "changed" by the whitespace around it.
        """
        value = value.strip()
        if value == self.value(env_key).strip():
            return
        self._snapshot(env_key)
        self._keys.remember(env_key, value)
        self.changed.emit(env_key)
        self.check(env_key)

    # ── whether a key works ───────────────────────────────────────────────────

    def checked_service(self, env_key: str) -> str:
        """Return the name of the service a key for *env_key* is checked with."""
        providers = self.providers_of(env_key)
        return self._providers.display_name(providers[0]) if providers else ""

    def key_check(self, env_key: str) -> KeyCheck | None:
        """Return what the last check of *env_key*'s key said, ``None`` while none has an answer."""
        return None if env_key in self._checking else self._checks.get(env_key)

    def is_checking(self, env_key: str) -> bool:
        """Return whether the service is being asked about *env_key*'s key right now."""
        return env_key in self._checking

    def check(self, env_key: str) -> None:
        """Ask the service, in the background, whether it takes the key now held for *env_key*.

        Mistral and Mistral EU share a key; the first of them is asked.  A key that is gone is
        not checked, and what an earlier check said about it is forgotten.
        """
        providers = self.providers_of(env_key)
        self._checks.pop(env_key, None)
        if not providers or not self.value(env_key).strip():
            self._checking.discard(env_key)
            self.check_changed.emit(env_key)
            return
        provider = providers[0]
        self._checking.add(env_key)
        self.check_changed.emit(env_key)
        task = self._check_tasks.setdefault(env_key, LatestTask(self, network=True))
        task.submit(
            lambda: self._models.check_key(provider),
            lambda result, error: self._on_checked(env_key, provider, result, error),
        )

    def _on_checked(
        self, env_key: str, provider: str, result: object, error: BaseException | None
    ) -> None:
        if error is not None or not isinstance(result, KeyCheck):
            if error is not None:
                log_failure(_logger, f"Checking the key of {provider}", error)
            service = self._providers.display_name(provider)
            result = KeyCheck(KeyState.FAILED, model_list_unexpected(service))
        self._checking.discard(env_key)
        self._checks[env_key] = result
        self.check_changed.emit(env_key)

    def remove(self, env_key: str) -> None:
        """Forget the key (also one that only the environment had, for the rest of the session)."""
        self.set(env_key, "")

    def _snapshot(self, env_key: str) -> None:
        """Keep what the key was before the window first changed it, so it can be put back."""
        if env_key in self._initial:
            return
        self._initial[env_key] = self.value(env_key).strip()
        self._held_before[env_key] = self._keys.held(env_key)

    # ── leaving the window ────────────────────────────────────────────────────

    def apply(self) -> StoredKeys:
        """Save the keys the window changed (OK).

        A key nobody touched is left alone: one that only came from the environment must not
        be stored just because OK was pressed.  Says which keys could not go into the keychain
        although it is in use (locked, prompt cancelled) and were kept in the key file instead,
        and which could not be saved or deleted at all, so the caller can say so.
        """
        in_file: list[str] = []
        not_saved: list[str] = []
        error: OSError | None = None
        for env_key, initial in self._initial.items():
            final = self.value(env_key)
            if final == initial:
                continue
            try:
                if final:
                    location = self._keys.save(env_key, final)
                    if location is KeyLocation.KEY_FILE and self.location() is KeyLocation.KEYCHAIN:
                        in_file.append(env_key)
                else:
                    self._keys.forget(env_key)
            except OSError as exc:
                # The other keys are still saved; the caller names this one.
                not_saved.append(env_key)
                error = error or exc
        self._initial.clear()
        self._held_before.clear()
        return StoredKeys(in_file, not_saved, error)

    def discard(self) -> list[str]:
        """Put back what the app held before, for every key the window changed.

        Emits nothing: the window is closing.  Returns the keys that were put back, so the
        caller can drop what was learned with the discarded keys (cached model lists).
        """
        restored = list(self._held_before)
        for env_key, before in self._held_before.items():
            self._keys.remember(env_key, before)
        self._initial.clear()
        self._held_before.clear()
        return restored


def store_key_drafts(drafts: ApiKeyDrafts, parent: QWidget | None = None) -> None:
    """Save the keys the window changed, and say where they went when the keychain refused.

    The note on the keys promised the keychain, so a key that had to be kept in the key file
    instead is called out by name, and so is a key that could not be saved at all.  Both windows
    that edit keys (Settings and the Setup Assistant) leave through here, so neither can forget
    the warning.
    """
    stored = drafts.apply()
    titles = drafts.titles()

    def services(env_keys: list[str]) -> str:
        return ", ".join(titles.get(env_key, env_key) for env_key in env_keys)

    if stored.error is not None:
        reason = str(message_of(stored.error))
        show_failure(parent, dlg.keys_not_saved(services(stored.not_saved), reason), stored.error)
    if stored.in_file:
        show_notice(parent, dlg.key_not_in_keychain(services(stored.in_file)))


def discard_key_drafts(drafts: ApiKeyDrafts, models: ProviderModels) -> None:
    """Put the keys back and forget the model lists fetched with the discarded keys.

    A list fetched with a key that is no longer in use says nothing about the next one, so it
    must not be shown to the next window.
    """
    for env_key in drafts.discard():
        for provider in drafts.providers_of(env_key):
            models.invalidate_model_cache(provider, "")


class ApiKeyRow(QWidget):
    """One API key: the service it belongs to, a field wide enough to paste into, Show/Remove.

    The name sits above the field instead of in a column beside it, so no column can be
    squeezed to a sliver and cut the name or the buttons.  What is typed is committed to the
    shared :class:`ApiKeyDrafts` when the field loses focus and 800 ms after the last
    keystroke, so a pasted key is checked without the teacher having to leave the field.

    An *inline* row (under the AI service) adds a grey line saying where the key is kept.
    """

    remove_requested = Signal(object)

    def __init__(
        self,
        drafts: ApiKeyDrafts,
        env_key: str,
        title: str,
        *,
        inline: bool = False,
        key_url: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._drafts = drafts
        self.env_key = env_key
        self._inline = inline
        self._key_url = key_url
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setHorizontalSpacing(6)
        layout.setColumnStretch(0, 1)

        self._name = QLabel()
        self._name.setTextFormat(Qt.TextFormat.RichText)
        self._name.setWordWrap(True)
        layout.addWidget(self._name, 0, 0)

        self.field = QLineEdit(drafts.value(env_key))
        self.field.setObjectName(_handles.KEY_FIELD)
        self.field.setEchoMode(QLineEdit.EchoMode.Password)
        self.field.setPlaceholderText(keys_text.KEY_PLACEHOLDER)
        self.field.setMinimumWidth(220)
        layout.addWidget(self.field, 1, 0)

        self._reveal = QPushButton(keys_text.SHOW_KEY)
        self._reveal.setCheckable(True)
        self._reveal.toggled.connect(self._on_reveal_toggled)
        layout.addWidget(self._reveal, 1, 1)

        self.remove_button = QPushButton(keys_text.REMOVE_KEY)  # shares the column with Show
        self.remove_button.setObjectName(_handles.KEY_REMOVE)
        self.remove_button.clicked.connect(self._on_remove_clicked)
        layout.addWidget(self.remove_button, 0, 1)

        self.line = QLabel()
        self.line.setTextFormat(Qt.TextFormat.RichText)
        self.line.setWordWrap(True)
        _theme.set_role(self.line, _theme.Role.NOTE)
        self.line.linkActivated.connect(self._open_key_page)
        self.line.setVisible(inline)
        layout.addWidget(self.line, 2, 0, 1, 2)

        # Whether the service takes the key: asked as soon as a key is entered.
        self.check_line = QLabel()
        self.check_line.setObjectName(_handles.KEY_CHECK_LINE)
        self.check_line.setTextFormat(Qt.TextFormat.RichText)
        self.check_line.setWordWrap(True)
        self.check_line.linkActivated.connect(lambda _link: self._drafts.check(self.env_key))
        layout.addWidget(self.check_line, 3, 0, 1, 2)
        drafts.check_changed.connect(self._on_check_changed)

        self._timer = single_shot(self, COMMIT_DELAY_MS, self.commit)
        self.field.textEdited.connect(lambda _text: self._timer.start())
        self.field.editingFinished.connect(self.commit)
        self.field.textChanged.connect(lambda _text: self._update_remove_button())

        self._set_title(title)
        self._update_remove_button()
        self._update_line()
        self._update_check_line()

    # ── public API ────────────────────────────────────────────────────────────

    def commit(self) -> None:
        """Hand what the field shows to the drafts (also used by OK, which must not lose it)."""
        self._timer.stop()
        self._drafts.set(self.env_key, self.field.text())

    def stop(self) -> None:
        """Forget a commit that is still waiting (the window is closing without saving)."""
        self._timer.stop()

    def show_value(self, value: str) -> None:
        """Show *value* without committing it (``setText`` emits neither edit signal)."""
        self._timer.stop()
        if self.field.text() != value:
            self.field.setText(value)

    def retarget(self, env_key: str, title: str, key_url: str = "") -> None:
        """Edit the key of another service with this row (a pending edit is committed first)."""
        self.commit()
        self.env_key = env_key
        self._key_url = key_url
        self._set_title(title)
        self.show_value(self._drafts.value(env_key))
        self._update_line()
        self._update_check_line()

    def refresh_line(self) -> None:
        """Say again where the key is kept (the answer can change when it is set or removed)."""
        self._update_line()

    # ── internal ──────────────────────────────────────────────────────────────

    def _set_title(self, title: str) -> None:
        self._name.setText(_html.bold_with_note(title, self.env_key))

    def _update_remove_button(self) -> None:
        self.remove_button.setEnabled(bool(self.field.text().strip()))

    def _update_line(self) -> None:
        if not self._inline:
            return
        if self._drafts.set_outside_app(self.env_key):
            text = keys_text.KEY_LINE_OUTSIDE
        elif self._drafts.location() is KeyLocation.KEYCHAIN:
            text = keys_text.KEY_LINE_KEYCHAIN
        else:
            text = keys_text.KEY_LINE_FILE
        if self._key_url:
            host = urlparse(self._key_url).netloc or self._key_url
            link = _html.link(self._key_url, host)
            text = f"{html.escape(text)} {keys_text.key_line_get_key(link)}"
        else:
            text = html.escape(text)
        self.line.setText(text)

    def _on_check_changed(self, env_key: str) -> None:
        if env_key == self.env_key:
            self._update_check_line()

    def _update_check_line(self) -> None:
        """Say what the service made of the key: being asked, taken, refused, or not asked yet."""
        env_key = self.env_key
        if not env_key or not self._drafts.value(env_key).strip():
            self.check_line.setVisible(False)
            return
        service = self._drafts.checked_service(env_key)
        again = _html.link("check", keys_text.CHECK_KEY_AGAIN)
        check = self._drafts.key_check(env_key)
        if self._drafts.is_checking(env_key):
            text = _html.toned(keys_text.key_checking(service), _theme.Tone.INFO)
        elif check is None:
            text = _html.link("check", keys_text.check_key(service))
        elif check.state is KeyState.WORKS:
            text = _html.toned(keys_text.key_works(service), _theme.Tone.SUCCESS)
        elif check.state is KeyState.FAILED:
            reason = str(check.reason) if check.reason is not None else ""
            text = f"{_html.toned(keys_text.key_failed(reason), _theme.Tone.ERROR)} {again}"
        else:
            text = _html.toned(keys_text.key_unchecked(service), _theme.Tone.MUTED)
        self.check_line.setText(text)
        self.check_line.setVisible(True)

    def _open_key_page(self, link: str) -> None:
        QDesktopServices.openUrl(QUrl(link))

    def _on_remove_clicked(self) -> None:
        self._timer.stop()
        self.field.clear()
        self.remove_requested.emit(self)

    def _on_reveal_toggled(self, shown: bool) -> None:
        mode = QLineEdit.EchoMode.Normal if shown else QLineEdit.EchoMode.Password
        self.field.setEchoMode(mode)
        self._reveal.setText(keys_text.HIDE_KEY if shown else keys_text.SHOW_KEY)


class CredentialsGroup(QGroupBox):
    """The API keys with a value, one row each, plus a picker to add a key for another service.

    The rows are views of the shared :class:`ApiKeyDrafts`: a key typed under the AI service
    on the AI models page appears here, and a key removed here empties the field there.
    """

    def __init__(
        self,
        providers: ProviderService,
        keys: ApiKeys,
        models: ProviderModels,
        parent: QWidget | None = None,
        *,
        drafts: ApiKeyDrafts | None = None,
    ) -> None:
        super().__init__(keys_text.GROUP_TITLE, parent)
        self.setObjectName(_handles.KEY_GROUP)
        self.drafts = drafts or ApiKeyDrafts(providers, keys, models, parent=self)
        layout = QVBoxLayout(self)

        in_keychain = self.drafts.location() is KeyLocation.KEYCHAIN
        note = QLabel(keys_text.GROUP_NOTE_KEYCHAIN if in_keychain else keys_text.GROUP_NOTE_FILE)
        note.setObjectName(_handles.KEY_GROUP_NOTE)
        note.setWordWrap(True)
        _theme.set_role(note, _theme.Role.NOTE)
        layout.addWidget(note)

        self._rows: list[ApiKeyRow] = []
        self._rows_layout = QVBoxLayout()
        self._rows_layout.setSpacing(2)
        layout.addLayout(self._rows_layout)

        self._add_row = QWidget()
        add_layout = QHBoxLayout(self._add_row)
        add_layout.setContentsMargins(0, 0, 0, 0)
        self._add_combo = QComboBox()
        self._add_combo.setObjectName(_handles.KEY_ADD_BOX)
        add_layout.addWidget(self._add_combo, stretch=1)
        self._add_btn = QPushButton(keys_text.ADD_KEY)
        self._add_btn.setObjectName(_handles.KEY_ADD_BUTTON)
        self._add_btn.clicked.connect(self._add_new_row)
        add_layout.addWidget(self._add_btn)
        layout.addWidget(self._add_row)

        self._load_rows()
        self.drafts.changed.connect(self._on_key_changed)

    # ── public API ────────────────────────────────────────────────────────────

    def rows(self) -> list[ApiKeyRow]:
        """Return the key rows, in the order shown."""
        return list(self._rows)

    def field(self, env_key: str) -> QLineEdit | None:
        """Return the input field of the row for *env_key*, or ``None`` when it has no row."""
        row = self._row_of(env_key)
        return row.field if row is not None else None

    def commit(self) -> None:
        """Hand every field to the drafts and stop the waiting timers (OK pressed)."""
        for row in self._rows:
            row.commit()

    def stop(self) -> None:
        """Forget edits that are still waiting for their pause (the window closes unsaved)."""
        for row in self._rows:
            row.stop()

    # ── rows ──────────────────────────────────────────────────────────────────

    def _row_of(self, env_key: str) -> ApiKeyRow | None:
        return next((row for row in self._rows if row.env_key == env_key), None)

    def _load_rows(self) -> None:
        for env_key in self.drafts.titles():
            if self.drafts.value(env_key):
                self._append_row(env_key)
        self._refresh_add_combo()

    def _append_row(self, env_key: str) -> ApiKeyRow:
        row = ApiKeyRow(self.drafts, env_key, self.drafts.titles().get(env_key, env_key))
        row.remove_requested.connect(self._remove_row)
        self._rows.append(row)
        self._rows_layout.addWidget(row)
        return row

    def _refresh_add_combo(self) -> None:
        """List the services that have no key row yet; hide the picker when all have one."""
        used = {row.env_key for row in self._rows}
        self._add_combo.clear()
        for env_key, title in self.drafts.titles().items():
            if env_key not in used:
                self._add_combo.addItem(title, userData=env_key)
        self._add_row.setVisible(self._add_combo.count() > 0)

    def _add_new_row(self) -> None:
        env_key = self._add_combo.currentData()
        if not env_key:
            return
        row = self._append_row(str(env_key))
        self._refresh_add_combo()
        row.field.setFocus()

    def _remove_row(self, row: object) -> None:
        if not isinstance(row, ApiKeyRow) or row not in self._rows:
            return
        self._rows.remove(row)
        self._rows_layout.removeWidget(row)
        row.deleteLater()
        self._refresh_add_combo()
        self.drafts.remove(row.env_key)

    def _on_key_changed(self, env_key: str) -> None:
        """Follow a key edited elsewhere: add its row, or show the new value."""
        value = self.drafts.value(env_key)
        row = self._row_of(env_key)
        if row is None:
            if value and env_key in self.drafts.titles():
                self._append_row(env_key)
                self._refresh_add_combo()
            return
        # A cleared field keeps its row, so it is not yanked away while a new key is pasted.
        row.show_value(value)
