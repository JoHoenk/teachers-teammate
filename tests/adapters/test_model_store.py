"""Tests for the model store and its checked downloads (no network)."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import sys
import threading
from typing import Any
import zipfile

import pytest
import requests

from teachers_teammate.domain.local_models import LocalModel, ModelFile
from teachers_teammate.exceptions import (
    ModelDownloadCancelledError,
    ModelDownloadError,
    ModelMissingError,
)
from teachers_teammate.infrastructure import model_files
from teachers_teammate.infrastructure.model_files import (
    BUNDLED_MODELS_DIR_ENV,
    MODELS_DIR_ENV,
    ModelStore,
    default_bundled_models_dir,
    default_models_dir,
)
from teachers_teammate.messages import MessageKey, download_too_large, message_of

_BODIES = {"a.bin": b"alpha" * 1000, "b.yml": b"beta: 1\n"}


def _model() -> LocalModel:
    files = tuple(
        ModelFile(name, len(body), hashlib.sha256(body).hexdigest())
        for name, body in _BODIES.items()
    )
    return LocalModel("t-model", "Org/Test_Model", "c" * 40, files)


class _Response:
    def __init__(self, body: bytes, chunk: int = 1000) -> None:
        self._body = body
        self._chunk = chunk
        self.closed = False

    def close(self) -> None:
        """Remember that the connection was given back."""
        self.closed = True

    def raise_for_status(self) -> None:
        """Pretend the answer was 200."""

    def iter_content(self, chunk_size: int = 0) -> Any:
        """Yield the body in small chunks."""
        for i in range(0, len(self._body), self._chunk):
            yield self._body[i : i + self._chunk]


def _getter(
    bodies: dict[str, bytes],
    calls: list[str] | None = None,
    responses: list[_Response] | None = None,
    chunk: int = 1000,
) -> Any:
    def get(url: str, **_kwargs: Any) -> _Response:
        if calls is not None:
            calls.append(url)
        response = _Response(bodies[url.rsplit("/", 1)[-1]], chunk=chunk)
        if responses is not None:
            responses.append(response)
        return response

    return get


def test_correct_download_installs_and_writes_marker(tmp_path: Path) -> None:
    """
    Given  a store with a fake server that serves the right bytes
    When   the model is downloaded
    Then   it is installed, the files are under root/<repo name>/<revision>, and progress ends
           at the total
    """
    model = _model()
    store = ModelStore(tmp_path, http_get=_getter(_BODIES))
    seen: list[tuple[int, int]] = []

    store.download([model], on_progress=lambda d, t: seen.append((d, t)))

    assert store.is_installed(model)
    assert store.folder(model) == tmp_path / "Test_Model" / ("c" * 40)
    assert store.file(model, "a.bin").read_bytes() == _BODIES["a.bin"]
    assert seen[-1] == (model.size, model.size)
    assert seen[0] == (0, model.size)
    assert not list(store.folder(model).glob("*.part"))


def test_wrong_checksum_is_refused_and_leaves_no_file(tmp_path: Path) -> None:
    """
    Given  a server that serves bytes of the right length but another content
    When   the model is downloaded
    Then   a ModelDownloadError is raised and nothing is installed
    """
    model = _model()
    bad = {"a.bin": b"x" * len(_BODIES["a.bin"]), "b.yml": _BODIES["b.yml"]}
    store = ModelStore(tmp_path, http_get=_getter(bad))

    with pytest.raises(ModelDownloadError, match="damaged"):
        store.download([model])

    assert not store.is_installed(model)
    assert not (store.folder(model) / "a.bin").exists()
    assert not list(store.folder(model).glob("*.part"))


def test_short_body_is_refused(tmp_path: Path) -> None:
    """
    Given  a server that stops before the end of the file
    When   the model is downloaded
    Then   it is refused as damaged
    """
    model = _model()
    short = {"a.bin": _BODIES["a.bin"][:-1], "b.yml": _BODIES["b.yml"]}
    store = ModelStore(tmp_path, http_get=_getter(short))

    with pytest.raises(ModelDownloadError):
        store.download([model])

    assert not store.is_installed(model)


def test_a_body_longer_than_the_file_stops_the_download(tmp_path: Path) -> None:
    """
    Given  a server that keeps sending after the file it should deliver
    When   the model is downloaded
    Then   it stops instead of filling the disk, and nothing is installed
    """
    model = _model()
    oversized = dict(_BODIES, **{"a.bin": _BODIES["a.bin"] + b"more" * 3000})
    store = ModelStore(tmp_path, http_get=_getter(oversized))

    with pytest.raises(ModelDownloadError) as raised:
        store.download([model])

    assert message_of(raised.value) == download_too_large("a.bin")

    assert not store.is_installed(model)
    assert not list(store.folder(model).glob("*.part"))


def test_part_file_is_never_reported_installed(tmp_path: Path) -> None:
    """
    Given  a folder with only a half-written .part file
    When   is_installed and missing are asked
    Then   the model counts as missing
    """
    model = _model()
    store = ModelStore(tmp_path)
    store.folder(model).mkdir(parents=True)
    (store.folder(model) / "a.bin.part").write_bytes(b"half")

    assert not store.is_installed(model)
    assert store.missing([model]) == [model]
    with pytest.raises(ModelMissingError):
        store.file(model, "a.bin")


def test_cancel_removes_the_partial_file(tmp_path: Path) -> None:
    """
    Given  a download whose cancel event is set while the first file arrives
    When   the model is downloaded
    Then   ModelDownloadCancelledError is raised and no .part file remains
    """
    model = _model()
    cancel = threading.Event()
    store = ModelStore(tmp_path, http_get=_getter(_BODIES))

    def stop_after_first_chunk(done: int, total: int) -> None:
        if done > 0:
            cancel.set()

    with pytest.raises(ModelDownloadCancelledError):
        store.download([model], on_progress=stop_after_first_chunk, cancel=cancel)

    assert not store.is_installed(model)
    assert not list(store.folder(model).glob("*.part"))


def test_every_response_is_closed_after_a_download_and_after_a_cancel(tmp_path: Path) -> None:
    """
    Given  a download that finishes and another that is cancelled while a file arrives
    When   both have ended
    Then   every streamed response was closed, so no connection stays open
    """
    model = _model()
    responses: list[_Response] = []
    ModelStore(tmp_path / "ok", http_get=_getter(_BODIES, responses=responses)).download([model])
    assert responses
    assert all(r.closed for r in responses)

    responses.clear()
    cancel = threading.Event()
    store = ModelStore(tmp_path / "stopped", http_get=_getter(_BODIES, responses=responses))

    def stop_after_first_chunk(done: int, total: int) -> None:
        if done > 0:
            cancel.set()

    with pytest.raises(ModelDownloadCancelledError):
        store.download([model], on_progress=stop_after_first_chunk, cancel=cancel)
    assert responses
    assert all(r.closed for r in responses)


def test_two_downloads_at_once_take_turns_and_fetch_each_file_once(tmp_path: Path) -> None:
    """
    Given  two stores on the same folder that both download the same model at the same time
    When   both finish
    Then   neither fails, the files are fetched once (the second finds them there) and no
           .part file remains
    """
    model = _model()
    calls: list[str] = []
    stores = [ModelStore(tmp_path, http_get=_getter(_BODIES, calls)) for _ in range(2)]
    errors: list[BaseException] = []

    def work(store: ModelStore) -> None:
        try:
            store.download([model])
        except BaseException as exc:  # noqa: BLE001 - reported by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(store,)) for store in stores]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert errors == []
    assert sorted(c.rsplit("/", 1)[-1] for c in calls) == ["a.bin", "b.yml"]
    assert stores[0].is_installed(model)
    assert not list(stores[0].folder(model).glob("*.part"))


def test_a_download_waiting_for_another_can_be_cancelled(tmp_path: Path) -> None:
    """
    Given  another download holds the lock and a second one is cancelled while it waits
    When   the second download runs
    Then   it raises ModelDownloadCancelledError without fetching anything
    """
    from teachers_teammate.infrastructure import model_files as store_module  # noqa: PLC0415

    calls: list[str] = []
    cancel = threading.Event()
    cancel.set()
    waiting = ModelStore(tmp_path, http_get=_getter(_BODIES, calls))

    with store_module._DOWNLOAD_LOCK, pytest.raises(ModelDownloadCancelledError):
        waiting.download([_model()], cancel=cancel)

    assert calls == []


def test_missing_bytes_counts_only_missing_files(tmp_path: Path) -> None:
    """
    Given  one of two files already in place
    When   missing_bytes is asked
    Then   only the other file's size is counted, and a finished model counts zero
    """
    model = _model()
    store = ModelStore(tmp_path, http_get=_getter(_BODIES))
    store.folder(model).mkdir(parents=True)
    (store.folder(model) / "a.bin").write_bytes(_BODIES["a.bin"])

    assert store.missing_bytes([model]) == len(_BODIES["b.yml"])

    store.download([model])
    assert store.missing_bytes([model]) == 0
    assert store.missing([model]) == []


def test_download_fetches_only_what_is_missing(tmp_path: Path) -> None:
    """
    Given  one file already downloaded
    When   the model is downloaded
    Then   only the other file is requested
    """
    model = _model()
    calls: list[str] = []
    store = ModelStore(tmp_path, http_get=_getter(_BODIES, calls))
    store.folder(model).mkdir(parents=True)
    (store.folder(model) / "a.bin").write_bytes(_BODIES["a.bin"])

    store.download([model])

    assert [c.rsplit("/", 1)[-1] for c in calls] == ["b.yml"]
    assert store.is_installed(model)


def test_unreachable_host_names_the_host(tmp_path: Path) -> None:
    """
    Given  a network that refuses the connection
    When   the model is downloaded
    Then   the error names huggingface.co so the network people know what to allow
    """

    def refuse(_url: str, **_kwargs: Any) -> Any:
        raise requests.ConnectionError("no route")

    store = ModelStore(tmp_path, http_get=refuse)

    with pytest.raises(ModelDownloadError, match=r"huggingface\.co"):
        store.download([_model()])


def test_env_var_moves_the_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Given  TEACHERS_TEAMMATE_MODELS_DIR set
    When   a store is made without a root
    Then   it uses that folder
    """
    monkeypatch.setenv(MODELS_DIR_ENV, str(tmp_path / "elsewhere"))

    assert default_models_dir() == tmp_path / "elsewhere"
    assert ModelStore().root() == tmp_path / "elsewhere"


# ── the model files the app carries itself ────────────────────────────────


def _bundle(folder: Path, model: LocalModel) -> Path:
    """Write *model* into *folder* the way the build's fetch script does."""
    target = folder / model.repo.split("/")[-1] / model.revision
    target.mkdir(parents=True)
    for name, body in _BODIES.items():
        (target / name).write_bytes(body)
    (target / ".verified").write_text(model.revision, encoding="utf-8")
    return target


def test_a_bundled_model_is_installed_without_a_download(tmp_path: Path) -> None:
    """
    Given  a model the app carries itself and an empty download folder
    When   the store is asked whether it is installed and where its files are
    Then   it is installed, the files are read from the bundle, and nothing is downloaded
    """
    model = _model()
    bundled = _bundle(tmp_path / "bundle", model)
    calls: list[str] = []
    store = ModelStore(
        tmp_path / "downloads",
        http_get=_getter(_BODIES, calls),
        bundled_root=tmp_path / "bundle",
    )

    assert store.bundled_missing([model]) == []
    assert store.is_installed(model)
    assert store.missing([model]) == []
    assert store.file(model, "a.bin") == bundled / "a.bin"

    store.download([model])

    assert calls == []
    assert not store.folder(model).exists()


def test_a_damaged_bundled_file_falls_back_to_the_download_folder(tmp_path: Path) -> None:
    """
    Given  a bundle whose copy of one file is truncated, and a complete download
    When   the store is asked where the model is
    Then   the download folder answers, so a damaged bundle file is not read
    """
    model = _model()
    bundled = _bundle(tmp_path / "bundle", model)
    (bundled / "a.bin").write_bytes(b"short")
    store = ModelStore(
        tmp_path / "downloads", http_get=_getter(_BODIES), bundled_root=tmp_path / "bundle"
    )
    store.download([model])

    assert store.is_installed(model)
    assert store.file(model, "a.bin") == store.folder(model) / "a.bin"


def test_an_empty_or_damaged_bundle_folder_is_not_bundled(tmp_path: Path) -> None:
    """
    Given  a bundle whose folder for the model exists but is empty, and one with a short file
    When   the store is asked what the bundle is missing
    Then   the model is missing in both, though a folder is there
    """
    model = _model()
    empty = tmp_path / "empty"
    (empty / "Test_Model" / model.revision).mkdir(parents=True)
    assert ModelStore(tmp_path / "d1", bundled_root=empty).bundled_missing([model]) == [model]

    damaged = _bundle(tmp_path / "damaged", model)
    (damaged / "a.bin").write_bytes(b"short")
    assert ModelStore(tmp_path / "d2", bundled_root=tmp_path / "damaged").bundled_missing(
        [model]
    ) == [model]


def test_bundled_missing_ignores_what_was_downloaded(tmp_path: Path) -> None:
    """
    Given  a model that sits complete in the download folder and not in the bundle
    When   the store is asked what the bundle is missing
    Then   the model is still missing from the bundle, though it counts as installed
    """
    model = _model()
    store = ModelStore(
        tmp_path / "downloads", http_get=_getter(_BODIES), bundled_root=tmp_path / "bundle"
    )
    store.download([model])

    assert store.is_installed(model)
    assert store.bundled_missing([model]) == [model]


def test_a_model_the_bundle_does_not_carry_is_not_bundled(tmp_path: Path) -> None:
    """
    Given  a bundle folder that holds another model
    When   the store is asked about this one
    Then   it is not bundled and not installed
    """
    store = ModelStore(tmp_path / "downloads", bundled_root=tmp_path / "bundle")

    assert store.bundled_missing([_model()]) == [_model()]
    assert not store.is_installed(_model())
    assert store.missing([_model()]) == [_model()]


def test_the_bundle_folder_is_beside_the_package_or_the_frozen_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a checkout without the models, one that fetched them, and a frozen build
    When   the default bundle folder is worked out
    Then   the checkout without the folder has no bundle, the one with it reads
           ``teachers_teammate/_models``, the variable points it elsewhere or switches it off,
           and a build reads the copy beside its program
    """
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    monkeypatch.delenv(BUNDLED_MODELS_DIR_ENV)
    monkeypatch.setattr(
        model_files, "__file__", str(tmp_path / "infrastructure" / "model_files.py")
    )
    assert default_bundled_models_dir() is None

    (tmp_path / "_models").mkdir()
    assert default_bundled_models_dir() == tmp_path / "_models"

    monkeypatch.setenv(BUNDLED_MODELS_DIR_ENV, str(tmp_path / "elsewhere"))
    assert default_bundled_models_dir() == tmp_path / "elsewhere"
    monkeypatch.setenv(BUNDLED_MODELS_DIR_ENV, "")
    assert default_bundled_models_dir() is None

    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path / "frozen"), raising=False)
    assert default_bundled_models_dir() == tmp_path / "frozen" / "teachers_teammate" / "_models"


# ── A model that comes as one archive ─────────────────────────────────────


def _archive(entries: dict[str, bytes]) -> bytes:
    """Return a zip of *entries*, a mapping of the name inside the archive to its bytes."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as contents:
        for name, body in entries.items():
            contents.writestr(name, body)
    return buffer.getvalue()


_ARCHIVE_ROOT = "test_model/test_model-3.8.0"
_MODEL_INSIDE = {
    f"{_ARCHIVE_ROOT}/config.cfg": b"[nlp]\n",
    f"{_ARCHIVE_ROOT}/meta.json": b"{}\n",
    f"{_ARCHIVE_ROOT}/LICENSE": b"MIT\n",
}


def _archive_body(entries: dict[str, bytes] | None = None) -> bytes:
    """Return the wheel of a name-detection model, as spaCy publishes it."""
    return _archive(_MODEL_INSIDE if entries is None else entries)


def _archive_model(entries: dict[str, bytes] | None = None) -> LocalModel:
    """Return a model that comes as one archive, with the folder inside it named."""
    body = _archive_body(entries)
    return LocalModel(
        "test_model",
        "test_model",
        "3.8.0",
        (
            ModelFile(
                "test_model-3.8.0-py3-none-any.whl", len(body), hashlib.sha256(body).hexdigest()
            ),
        ),
        archive_root=_ARCHIVE_ROOT,
    )


def test_an_archive_model_is_unpacked_from_its_own_folder(tmp_path: Path) -> None:
    """
    Given  a model that comes as one archive, holding the model in a folder of its own
    When   it is downloaded
    Then   the model's files are unpacked into its folder, the archive is gone, and the marker
           is written last
    """
    model = _archive_model()
    store = ModelStore(
        tmp_path, http_get=_getter({"test_model-3.8.0-py3-none-any.whl": _archive_body()})
    )

    store.download([model])

    assert store.is_installed(model)
    folder = store.folder_of(model)
    assert folder == tmp_path / "test_model" / "3.8.0"
    assert (folder / "meta.json").read_bytes() == b"{}\n"
    assert (folder / "config.cfg").is_file()
    assert not (folder / "test_model-3.8.0-py3-none-any.whl").exists()
    assert (folder / ".verified").read_text(encoding="utf-8") == "3.8.0"


def test_only_the_model_inside_the_archive_is_unpacked(tmp_path: Path) -> None:
    """
    Given  an archive that holds another folder beside the model's own
    When   it is downloaded
    Then   that folder is not unpacked: only what lies under the model's own folder is
    """
    entries = dict(_MODEL_INSIDE)
    entries["test_model-3.8.0.dist-info/METADATA"] = b"Name: test_model\n"
    model = _archive_model(entries)
    store = ModelStore(
        tmp_path,
        http_get=_getter({"test_model-3.8.0-py3-none-any.whl": _archive_body(entries)}),
    )

    store.download([model])

    assert store.is_installed(model)
    assert not list(store.folder_of(model).glob("*.dist-info"))


def test_an_archive_that_reaches_outside_its_folder_is_refused(tmp_path: Path) -> None:
    """
    Given  an archive with a member that would land outside the model's folder
    When   it is downloaded
    Then   the whole archive is refused, and the model is not installed
    """
    entries = dict(_MODEL_INSIDE)
    entries[f"{_ARCHIVE_ROOT}/../../../escaped.txt"] = b"no"
    model = _archive_model(entries)
    store = ModelStore(
        tmp_path,
        http_get=_getter({"test_model-3.8.0-py3-none-any.whl": _archive_body(entries)}),
    )

    with pytest.raises(ModelDownloadError) as raised:
        store.download([model])

    assert raised.value.args[0].key is MessageKey.MODEL_ARCHIVE_DAMAGED
    assert not store.is_installed(model)
    assert not (tmp_path / "escaped.txt").exists()


def test_an_archive_that_is_no_zip_is_refused(tmp_path: Path) -> None:
    """
    Given  a file that is not an archive, at the pinned size and hash
    When   it is downloaded
    Then   the store says the archive is damaged and keeps nothing
    """
    body = b"not a zip at all"
    model = LocalModel(
        "test_model",
        "test_model",
        "3.8.0",
        (
            ModelFile(
                "test_model-3.8.0-py3-none-any.whl", len(body), hashlib.sha256(body).hexdigest()
            ),
        ),
        archive_root=_ARCHIVE_ROOT,
    )
    store = ModelStore(tmp_path, http_get=_getter({"test_model-3.8.0-py3-none-any.whl": body}))

    with pytest.raises(ModelDownloadError) as raised:
        store.download([model])

    assert raised.value.args[0].key is MessageKey.MODEL_ARCHIVE_DAMAGED
    assert not store.is_installed(model)


def test_an_archive_without_the_model_inside_is_refused(tmp_path: Path) -> None:
    """
    Given  an archive whose members all lie outside the model's own folder
    When   it is downloaded
    Then   it is refused rather than left as an empty model
    """
    body = _archive_body({"elsewhere/model/config.cfg": b"[nlp]\n"})
    model = _archive_model({"elsewhere/model/config.cfg": b"[nlp]\n"})
    store = ModelStore(tmp_path, http_get=_getter({"test_model-3.8.0-py3-none-any.whl": body}))

    with pytest.raises(ModelDownloadError) as raised:
        store.download([model])

    assert raised.value.args[0].key is MessageKey.MODEL_ARCHIVE_DAMAGED


def test_a_cancelled_archive_download_keeps_nothing(tmp_path: Path) -> None:
    """
    Given  a download the teacher cancels while the archive arrives
    When   the store downloads it
    Then   the download is cancelled, and neither the model nor a partial file is left
    """
    cancel = threading.Event()

    def stop_after_first_chunk(done: int, _total: int) -> None:
        if done:
            cancel.set()

    model = _archive_model()
    store = ModelStore(
        tmp_path,
        # A few bytes at a time, so the cancel lands while the archive is still arriving.
        http_get=_getter({"test_model-3.8.0-py3-none-any.whl": _archive_body()}, chunk=16),
    )

    with pytest.raises(ModelDownloadCancelledError):
        store.download([model], on_progress=stop_after_first_chunk, cancel=cancel)

    assert not store.is_installed(model)
    assert not list(store.folder(model).glob("*.part"))
    assert not list(store.folder(model).glob("*.whl"))
