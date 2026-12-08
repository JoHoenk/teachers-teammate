"""Tests for where the API keys are kept: the system keychain, or the app's own key file."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from teachers_teammate.domain.credentials import KeyLocation
from teachers_teammate.exceptions import ConfigFileNotWrittenError
from teachers_teammate.infrastructure import credential_store
from teachers_teammate.infrastructure.credential_store import (
    DAMAGED_KEY_FILE_NAME,
    KEY_FILE_NAME,
    KEYRING_SERVICE,
    CredentialStore,
)
from teachers_teammate.infrastructure.credential_store import _keyring as real_keyring
from teachers_teammate.infrastructure.credential_store import key_file as real_key_file
from teachers_teammate.messages import config_file_not_written, message_of

from tests.conftest import make_api_keys

from ..fakes.fake_keyring import FakeKeyring
from ..fakes.fake_secret_store import FakeSecretStore

_LEGACY_KEY = "credentials/OPENAI_API_KEY"


@pytest.fixture(name="keychain")
def _keychain(monkeypatch) -> FakeKeyring:
    """A working system keychain."""
    fake = FakeKeyring()
    monkeypatch.setattr(credential_store, "_keyring", lambda: fake)
    return fake


@pytest.mark.criterion("Keep_Api_Keys_Keychain_Or_Own_File")
@pytest.mark.criterion("Keep_Api_Keys_Remove")
def test_without_a_keychain_keys_live_in_a_file_of_their_own(credential_file) -> None:
    """
    Given  a computer without a system keychain
    When   a key is saved, read back and removed
    Then   it is kept in a file of its own, reported as such, and gone after removing
    """
    store = CredentialStore()
    assert store.location() is KeyLocation.KEY_FILE

    assert store.set("OPENAI_API_KEY", "sk-1") is KeyLocation.KEY_FILE
    assert credential_file == {"OPENAI_API_KEY": "sk-1"}
    assert store.get("OPENAI_API_KEY") == "sk-1"

    store.remove("OPENAI_API_KEY")
    assert credential_file == {}
    assert store.get("OPENAI_API_KEY") == ""


def test_a_key_saved_by_an_earlier_session_is_read_from_the_file(credential_file) -> None:
    """
    Given  a key file an earlier session left behind
    When   a new store -- the next start -- asks for the key
    Then   the answer is the file's
    """
    credential_file["MISTRAL_API_KEY"] = "m-stored"

    assert CredentialStore().get("MISTRAL_API_KEY") == "m-stored"
    assert CredentialStore().get("OPENAI_API_KEY") == ""


@pytest.mark.skipif(os.name != "posix", reason="a file mode is a POSIX notion")
@pytest.mark.criterion("Keep_Api_Keys_Keychain_Or_Own_File")
def test_the_key_file_is_readable_by_its_user_only(credential_file, monkeypatch) -> None:
    """
    Given  a key saved on a computer without a keychain
    When   the file the app wrote is looked at
    Then   only its owner may read and write it, and it sits in the config root
    """
    assert CredentialStore().set("OPENAI_API_KEY", "sk-1") is KeyLocation.KEY_FILE

    path = credential_store.key_file()
    assert path.name == KEY_FILE_NAME
    assert path.stat().st_mode & 0o777 == 0o600
    assert json.loads(path.read_text(encoding="utf-8")) == {"OPENAI_API_KEY": "sk-1"}


@pytest.mark.criterion("Keep_Api_Keys_Keychain_Or_Own_File")
def test_with_a_keychain_keys_go_there_and_not_into_the_file(keychain, credential_file) -> None:
    """
    Given  a working system keychain, and an old plain-text copy of the key in the key file
    When   a new key is saved
    Then   the keychain holds it, the plain copy is deleted, and reading returns the new key
    """
    credential_file["OPENAI_API_KEY"] = "sk-old"
    store = CredentialStore()
    assert store.location() is KeyLocation.KEYCHAIN

    assert store.set("OPENAI_API_KEY", "sk-new") is KeyLocation.KEYCHAIN

    assert keychain.passwords == {(KEYRING_SERVICE, "OPENAI_API_KEY"): "sk-new"}
    assert credential_file == {}
    assert store.get("OPENAI_API_KEY") == "sk-new"


@pytest.mark.criterion("Keep_Api_Keys_Refused_By_The_Keychain")
def test_a_keychain_that_refuses_the_write_does_not_lose_the_key(
    monkeypatch, credential_file
) -> None:
    """
    Given  a keychain that is locked and refuses to store
    When   a key is saved
    Then   it is kept in the key file instead, and the caller is told so
    """
    locked = FakeKeyring(refuses_writes=True)
    monkeypatch.setattr(credential_store, "_keyring", lambda: locked)

    assert CredentialStore().set("OPENAI_API_KEY", "sk-1") is KeyLocation.KEY_FILE

    assert credential_file == {"OPENAI_API_KEY": "sk-1"}
    assert CredentialStore().get("OPENAI_API_KEY") == "sk-1"


@pytest.mark.criterion("Keep_Api_Keys_Remove")
def test_removing_forgets_the_key_in_both_places(keychain, credential_file) -> None:
    """
    Given  a key in the keychain and a plain copy in the key file
    When   the key is removed, and a key that was never stored is removed
    Then   both copies are gone and nothing raises
    """
    keychain.passwords[(KEYRING_SERVICE, "OPENAI_API_KEY")] = "sk-1"
    credential_file["OPENAI_API_KEY"] = "sk-1"

    CredentialStore().remove("OPENAI_API_KEY")
    CredentialStore().remove("MISTRAL_API_KEY")

    assert keychain.passwords == {}
    assert credential_file == {}


def test_start_up_moves_a_plain_key_out_of_the_window_store(
    keychain, legacy_keys, monkeypatch
) -> None:
    """
    Given  a key an earlier version left in the window store, a keychain, and no such key in the
           environment
    When   the keys are loaded at start-up
    Then   the app holds the key, the keychain holds it, and the window store no longer does
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    legacy_keys.store[_LEGACY_KEY] = "sk-old"
    keys = make_api_keys(CredentialStore())

    keys.load_stored(["OPENAI_API_KEY", "MISTRAL_API_KEY"], legacy_keys)

    assert keys.key("OPENAI_API_KEY") == "sk-old"
    assert keychain.passwords == {(KEYRING_SERVICE, "OPENAI_API_KEY"): "sk-old"}
    assert legacy_keys.store == {}
    assert "OPENAI_API_KEY" not in os.environ
    assert "MISTRAL_API_KEY" not in os.environ


def test_without_a_keychain_the_move_lands_in_the_key_file(
    credential_file, legacy_keys, monkeypatch
) -> None:
    """
    Given  a key an earlier version left in the window store, and no keychain
    When   the keys are loaded at start-up, and once more (as the app asks again later)
    Then   the key file holds the key and the window store holds nothing
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    legacy_keys.store[_LEGACY_KEY] = "sk-old"
    store = CredentialStore()

    make_api_keys(store).load_stored(["OPENAI_API_KEY"], legacy_keys)
    make_api_keys(store).load_stored(["OPENAI_API_KEY"], legacy_keys)

    assert credential_file == {"OPENAI_API_KEY": "sk-old"}
    assert legacy_keys.store == {}


def test_a_provider_without_a_stored_key_is_not_asked_again(monkeypatch) -> None:
    """
    Given  a store with no key for a provider, read once at start-up
    When   the key is asked for later
    Then   the answer is "no key" and the store is not read a second time
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    store = FakeSecretStore()
    keys = make_api_keys(store)

    keys.load_stored(["OPENAI_API_KEY"])
    assert keys.key("OPENAI_API_KEY") == ""
    assert keys.key("OPENAI_API_KEY") == ""

    assert store.asked == ["OPENAI_API_KEY"]


@pytest.mark.criterion("Keep_Api_Keys_Environment_Wins")
def test_a_key_in_the_environment_wins_over_the_stored_one(keychain, monkeypatch) -> None:
    """
    Given  a key in the keychain and another one set in the environment before the app started
    When   the keys are loaded at start-up
    Then   the environment's key is the one in use, the app holds none of its own, and the
           environment still has only the key it had
    """
    keychain.passwords[(KEYRING_SERVICE, "OPENAI_API_KEY")] = "sk-stored"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    keys = make_api_keys(CredentialStore())

    keys.load_stored(["OPENAI_API_KEY"])

    assert keys.key("OPENAI_API_KEY") == "sk-env"
    assert keys.held("OPENAI_API_KEY") is None
    assert os.environ["OPENAI_API_KEY"] == "sk-env"


def test_a_keychain_that_refuses_the_move_leaves_the_key_in_the_file(
    credential_file, legacy_keys, monkeypatch
) -> None:
    """
    Given  a keychain that is locked, and a key in the window store
    When   the keys are loaded at start-up
    Then   the key file holds it and is where the app reads it from, so it is usable and the
           window store holds nothing
    """
    locked = FakeKeyring(refuses_writes=True)
    monkeypatch.setattr(credential_store, "_keyring", lambda: locked)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    legacy_keys.store[_LEGACY_KEY] = "sk-old"
    keys = make_api_keys(CredentialStore())

    keys.load_stored(["OPENAI_API_KEY"], legacy_keys)

    assert keys.key("OPENAI_API_KEY") == "sk-old"
    assert credential_file == {"OPENAI_API_KEY": "sk-old"}
    assert legacy_keys.store == {}


def test_a_move_that_cannot_be_written_anywhere_keeps_the_old_copy(
    legacy_keys, monkeypatch
) -> None:
    """
    Given  no keychain, and a key file that cannot be written
    When   the keys are loaded at start-up
    Then   the window store still holds the key, so nothing is lost, and the next start retries
    """

    def refuse(path: Path, text: str, **_options: object) -> None:
        raise OSError("the disk is full")

    legacy_keys.store[_LEGACY_KEY] = "sk-old"
    monkeypatch.setattr(credential_store, "write_text_atomic", refuse)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    make_api_keys(CredentialStore()).load_stored(["OPENAI_API_KEY"], legacy_keys)

    assert legacy_keys.store == {_LEGACY_KEY: "sk-old"}


@pytest.mark.parametrize(
    ("module", "usable"),
    [
        (None, False),  # keyring is not installed
        (SimpleNamespace(get_keyring=lambda: SimpleNamespace(priority=0)), False),  # "fail" backend
        (SimpleNamespace(get_keyring=lambda: SimpleNamespace(priority=5)), True),
    ],
    ids=["not-installed", "no-backend", "working-backend"],
)
def test_the_keychain_counts_only_when_keyring_has_a_working_backend(
    monkeypatch, module, usable
) -> None:
    """
    Given  keyring missing, installed without any backend (a Linux session with no secret
           service), or installed with a working backend
    When   the app asks for the keychain
    Then   only the working backend counts; the others mean "use the key file"
    """
    monkeypatch.delenv("TEACHERS_TEAMMATE_TMPDIR", raising=False)
    monkeypatch.setitem(sys.modules, "keyring", module)

    assert (real_keyring() is not None) is usable


def test_under_an_override_folder_the_keychain_is_never_used(monkeypatch, tmp_path) -> None:
    """
    Given  a run under ``TEACHERS_TEAMMATE_TMPDIR`` on a machine with a working keychain
    When   the app asks for the keychain and for where a new key would be kept
    Then   there is none and the key file is named, so the teacher's own keys are neither read
           nor written
    """
    asked: list[str] = []

    def get_keyring() -> SimpleNamespace:
        asked.append("backend")
        return SimpleNamespace(priority=5)

    monkeypatch.setenv("TEACHERS_TEAMMATE_TMPDIR", str(tmp_path))
    monkeypatch.setitem(sys.modules, "keyring", SimpleNamespace(get_keyring=get_keyring))

    assert real_keyring() is None
    assert CredentialStore.location() is KeyLocation.KEY_FILE
    assert asked == []


def test_a_keychain_that_raises_while_loading_counts_as_missing(monkeypatch) -> None:
    """
    Given  keyring whose backend cannot be loaded (broken D-Bus, for example)
    When   the app asks for the keychain
    Then   it is treated as missing instead of crashing
    """
    monkeypatch.delenv("TEACHERS_TEAMMATE_TMPDIR", raising=False)

    def broken() -> None:
        raise RuntimeError("D-Bus is not available")

    monkeypatch.setitem(sys.modules, "keyring", SimpleNamespace(get_keyring=broken))

    assert real_keyring() is None


def test_a_refused_replacement_is_not_shadowed_by_the_old_keychain_key(
    monkeypatch, credential_file
) -> None:
    """
    Given  an older key in the keychain, and a keychain that now refuses writes (locked)
    When   a new key is saved, and the keys are loaded at the next start
    Then   the new key is the one in use, it is not thrown away in favour of the old one, and
           the old keychain entry is gone
    """
    locked = FakeKeyring(refuses_writes=True)
    locked.passwords[(KEYRING_SERVICE, "OPENAI_API_KEY")] = "sk-old"
    monkeypatch.setattr(credential_store, "_keyring", lambda: locked)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert CredentialStore().set("OPENAI_API_KEY", "sk-new") is KeyLocation.KEY_FILE

    assert locked.passwords == {}
    assert CredentialStore().get("OPENAI_API_KEY") == "sk-new"
    keys = make_api_keys(CredentialStore())
    keys.load_stored(["OPENAI_API_KEY"])
    assert keys.key("OPENAI_API_KEY") == "sk-new"


def test_a_plain_copy_moves_into_the_keychain_once_it_is_there(
    keychain, credential_file, monkeypatch
) -> None:
    """
    Given  a plain copy in the key file (left by a failed keychain write) and a keychain that
           works again
    When   the keys are loaded at start-up
    Then   the keychain holds the key and the plain copy is gone
    """
    credential_file["OPENAI_API_KEY"] = "sk-new"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    keys = make_api_keys(CredentialStore())
    keys.load_stored(["OPENAI_API_KEY"])

    assert keys.key("OPENAI_API_KEY") == "sk-new"
    assert keychain.passwords == {(KEYRING_SERVICE, "OPENAI_API_KEY"): "sk-new"}
    assert credential_file == {}


def test_the_newer_plain_key_replaces_a_stale_keychain_key_when_it_is_moved(
    keychain, credential_file, monkeypatch
) -> None:
    """
    Given  a plain copy in the key file (left by a failed keychain write) and an older key under
           the same name in the keychain
    When   the keys are loaded at start-up
    Then   the plain key is used and overwrites the keychain entry, so the file copy is dropped
           without losing the newer key
    """
    keychain.passwords[(KEYRING_SERVICE, "OPENAI_API_KEY")] = "sk-old"
    credential_file["OPENAI_API_KEY"] = "sk-new"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    keys = make_api_keys(CredentialStore())

    keys.load_stored(["OPENAI_API_KEY"])

    assert keys.key("OPENAI_API_KEY") == "sk-new"
    assert keychain.passwords == {(KEYRING_SERVICE, "OPENAI_API_KEY"): "sk-new"}
    assert credential_file == {}


def test_a_key_set_outside_the_app_is_known_as_such(monkeypatch, credential_file) -> None:
    """
    Given  one key exported before start-up and one only stored
    When   the stored keys are loaded, twice (the app asks again later)
    Then   only the exported one counts as set outside the app, and no key reaches the
           environment
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-outside")
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    credential_file["MISTRAL_API_KEY"] = "m-stored"
    keys = make_api_keys(CredentialStore())

    keys.load_stored(["OPENAI_API_KEY", "MISTRAL_API_KEY"])
    keys.load_stored(["OPENAI_API_KEY", "MISTRAL_API_KEY"])

    assert keys.set_outside_app("OPENAI_API_KEY")
    assert not keys.set_outside_app("MISTRAL_API_KEY")
    assert keys.key("MISTRAL_API_KEY") == "m-stored"
    assert "MISTRAL_API_KEY" not in os.environ


def test_the_store_built_by_the_composition_moves_the_window_store_key(
    keychain, monkeypatch
) -> None:
    """
    Given  the app's services as the composition builds them, and a key in the window store
    When   the window hands that store to the start-up read of the keys
    Then   the key reaches the app, the keychain holds it, and the window store no longer does
    """
    from teachers_teammate.composition import build_app_services  # noqa: PLC0415
    from ..fakes.memory_settings import MemorySettings  # noqa: PLC0415

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    window_store = MemorySettings({"credentials/OPENAI_API_KEY": "sk-old"})

    services = build_app_services()
    services.keys.load_stored(["OPENAI_API_KEY"], window_store)

    assert services.keys.key("OPENAI_API_KEY") == "sk-old"
    assert keychain.passwords == {(KEYRING_SERVICE, "OPENAI_API_KEY"): "sk-old"}
    assert window_store.store == {}


def test_the_key_file_is_a_file_of_its_own_in_the_config_root(monkeypatch, tmp_path: Path) -> None:
    """
    Given  a folder of this run's own (an override, as a test or the walkthrough uses one)
    When   the app asks where its key file is
    Then   it names a file beside the settings file, not the settings file itself
    """
    monkeypatch.setenv("TEACHERS_TEAMMATE_TMPDIR", str(tmp_path))

    assert real_key_file() == tmp_path / KEY_FILE_NAME


def _refuse_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every write of the key file fail, as a full disk or a read-only folder does."""

    def refuse(path: Path, text: str, **_options: object) -> None:
        raise OSError("the disk is full")

    monkeypatch.setattr(credential_store, "write_text_atomic", refuse)


def test_a_key_in_the_file_wins_over_one_left_in_the_window_store(
    credential_file, legacy_keys, monkeypatch
) -> None:
    """
    Given  no keychain, a key in the key file, and an older one left in the window store
    When   the keys are loaded at start-up
    Then   the key file's key stays and is used, and the window store holds nothing
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    credential_file["OPENAI_API_KEY"] = "sk-file"
    legacy_keys.store[_LEGACY_KEY] = "sk-old"
    keys = make_api_keys(CredentialStore())

    keys.load_stored(["OPENAI_API_KEY"], legacy_keys)

    assert credential_file == {"OPENAI_API_KEY": "sk-file"}
    assert keys.key("OPENAI_API_KEY") == "sk-file"
    assert legacy_keys.store == {}


def test_a_damaged_key_file_is_set_aside_and_not_written_over(credential_file) -> None:
    """
    Given  a key file that is no JSON (edited by hand, say)
    When   a key is saved
    Then   the damaged file is kept beside the new one, which holds the key
    """
    path = credential_store.key_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"MISTRAL_API_KEY": "m-1",', encoding="utf-8")

    assert CredentialStore().set("OPENAI_API_KEY", "sk-1") is KeyLocation.KEY_FILE

    damaged = path.with_name(DAMAGED_KEY_FILE_NAME)
    assert damaged.read_text(encoding="utf-8") == '{"MISTRAL_API_KEY": "m-1",'
    assert credential_file == {"OPENAI_API_KEY": "sk-1"}


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="a file mode stops only a POSIX non-root user"
)
def test_a_key_file_that_cannot_be_read_is_not_written_over(credential_file) -> None:
    """
    Given  a key file holding a key that this user cannot read
    When   another key is saved
    Then   saving fails and the file is untouched, so its key is not lost
    """
    credential_file["MISTRAL_API_KEY"] = "m-1"
    path = credential_store.key_file()
    before = path.read_bytes()
    path.chmod(0)
    try:
        with pytest.raises(ConfigFileNotWrittenError) as raised:
            CredentialStore().set("OPENAI_API_KEY", "sk-1")
    finally:
        path.chmod(0o600)

    assert isinstance(raised.value.__cause__, PermissionError)
    assert path.read_bytes() == before


@pytest.mark.skipif(os.name != "posix", reason="a file mode is a POSIX notion")
def test_a_key_file_others_could_read_is_made_private_by_the_next_save(credential_file) -> None:
    """
    Given  a key file others may read (copied in by hand, say)
    When   a key is saved
    Then   only its owner may read it afterwards
    """
    credential_file["MISTRAL_API_KEY"] = "m-1"
    path = credential_store.key_file()
    path.chmod(0o644)

    CredentialStore().set("OPENAI_API_KEY", "sk-1")

    assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.criterion("Keep_Api_Keys_Cannot_Be_Saved")
def test_a_key_that_cannot_be_written_is_reported_not_dropped(credential_file, monkeypatch) -> None:
    """
    Given  no keychain, and a key file that cannot be written
    When   a key is saved, and an older one removed
    Then   both raise an error that names the key file, so the window can say which file was
           not written, without quoting the system's own words
    """
    credential_file["MISTRAL_API_KEY"] = "m-1"
    _refuse_writes(monkeypatch)
    store = CredentialStore()

    with pytest.raises(ConfigFileNotWrittenError) as saved:
        store.set("OPENAI_API_KEY", "sk-1")
    with pytest.raises(ConfigFileNotWrittenError) as removed:
        store.remove("MISTRAL_API_KEY")

    for raised in (saved, removed):
        assert message_of(raised.value) == config_file_not_written(KEY_FILE_NAME)
        assert "the disk is full" in str(raised.value.__cause__)


def test_a_keychain_save_reports_an_older_plain_copy_it_cannot_delete(
    keychain, credential_file, monkeypatch
) -> None:
    """
    Given  an older plain copy of a key in the key file, which cannot be written
    When   a new key is saved and the keychain accepts it
    Then   saving raises: the older copy would be read first and shadow the new key
    """
    credential_file["OPENAI_API_KEY"] = "sk-older"
    _refuse_writes(monkeypatch)

    with pytest.raises(ConfigFileNotWrittenError):
        CredentialStore().set("OPENAI_API_KEY", "sk-new")


@pytest.mark.criterion("Keep_Api_Keys_Remove")
def test_forgetting_every_key_goes_on_past_one_that_fails(
    keychain, credential_file, monkeypatch
) -> None:
    """
    Given  two providers' keys in the keychain and in a key file that cannot be written
    When   every key is forgotten (the uninstaller)
    Then   the keychain holds neither, and the failure is raised once all were tried
    """
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        credential_file[name] = "plain"
        keychain.passwords[(KEYRING_SERVICE, name)] = "kept"
    _refuse_writes(monkeypatch)

    with pytest.raises(ConfigFileNotWrittenError):
        make_api_keys(CredentialStore()).forget_all()

    assert keychain.passwords == {}
