"""The model files the app runs itself: the ones it carries, and the folder it downloads into.

Every install carries the reader, the page models and five name-detection models
(``teachers_teammate/_models``: the wheel holds them, and a source checkout fetches them once
with ``tools/build/fetch_models.py``).  A model the bundle holds counts as installed.  What the
app does not carry — the French name-detection model — is downloaded on the teacher's request
into the download folder, and is read from there.

A model comes as loose files or as one archive that holds the model in a folder of its own.  An
archive is downloaded whole, checked against the size and SHA-256 pinned in
:mod:`teachers_teammate.domain.local_models`, and only the members under its
:attr:`~LocalModel.archive_root` are unpacked into the model's folder; the archive is deleted
again.  Every file is checked before it becomes visible under its final name.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager
import hashlib
import logging
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import threading
from typing import Any
from urllib.parse import urlsplit
import zipfile

from .. import __version__
from ..domain.local_models import (
    MODEL_MARKER,
    LocalModel,
    ModelFile,
    model_folder,
)
from ..exceptions import ModelDownloadCancelledError, ModelDownloadError, ModelMissingError
from ..messages import (
    Message,
    app_files_missing,
    download_cancelled,
    download_damaged,
    download_too_large,
    kind_of,
    message_of,
    model_archive_damaged,
    model_folder_not_writable,
    model_host_unreachable,
)
from .storage_root import app_data_folder

_logger = logging.getLogger(__name__)

MODELS_DIR_ENV = "TEACHERS_TEAMMATE_MODELS_DIR"
"""Tests and developers point the models folder elsewhere with this variable."""

BUNDLED_MODELS_DIR_ENV = "TEACHERS_TEAMMATE_BUNDLED_MODELS_DIR"
"""Points the folder of the shipped models elsewhere; set but empty, the app carries none."""

_CHUNK = 1024 * 1024
_TIMEOUT = (10, 60)

#: The file an unpacked model carries its own description in; a folder with it holds a model.
_ARCHIVE_META = "meta.json"

ProgressFn = Callable[[int, int], None]
"""``(bytes done, bytes total)`` over the whole download call."""

_DOWNLOAD_LOCK = threading.Lock()
"""One download at a time in this process: two would write the same ``.part`` files."""
_LOCK_POLL_S = 0.2


@contextmanager
def _one_download_at_a_time(cancel: threading.Event | None) -> Iterator[None]:
    """Hold the download lock; a download that waits for it can still be cancelled."""
    while not _DOWNLOAD_LOCK.acquire(timeout=_LOCK_POLL_S):
        if cancel is not None and cancel.is_set():
            raise ModelDownloadCancelledError(download_cancelled())
    try:
        yield
    finally:
        _DOWNLOAD_LOCK.release()


def default_models_dir() -> Path:
    """Return the folder the models live in (next to the add-on packages), or the env var."""
    override = os.environ.get(MODELS_DIR_ENV)
    if override:
        return Path(override)
    return app_data_folder() / "models"


def default_bundled_models_dir() -> Path | None:
    """Return the folder of the model files that ship with the app, or ``None``.

    The frozen build has them beside the program (the spec adds ``teachers_teammate/_models``),
    and so does a wheel (and a source checkout after ``tools/build/fetch_models.py``): the same
    folder inside the package.  A folder that is not there is no bundle.
    """
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass is not None:
        return Path(meipass) / "teachers_teammate" / "_models"
    override = os.environ.get(BUNDLED_MODELS_DIR_ENV)
    if override is not None:
        return Path(override) if override else None
    package = Path(__file__).resolve().parents[1] / "_models"
    return package if package.is_dir() else None


class ModelStore:
    """Keeps model sets under ``root / <repo name> / <revision>``.

    A model the bundle carries is read from there instead; the download folder is only used for
    what the app does not ship.
    """

    def __init__(
        self,
        root: Path | None = None,
        *,
        http_get: Callable[..., Any] | None = None,
        bundled_root: Path | None = None,
        pip_root: Path | None = None,
    ) -> None:
        self._root = root if root is not None else default_models_dir()
        self._bundled_root = (
            bundled_root if bundled_root is not None else default_bundled_models_dir()
        )
        #: Where pip put a model for an earlier version of the app (the add-on folder).
        self._pip_root = pip_root
        # ``None`` = ``requests.get``, imported when a download starts: asking whether a model
        # is installed (the cache key does, for every page) must not need the package.
        self._http_get = http_get

    def root(self) -> Path:
        """Return the folder that holds all model sets."""
        return self._root

    def folder(self, model: LocalModel) -> Path:
        """Return the download folder of *model* (it may not exist yet)."""
        return self._root / model_folder(model)

    def bundled_folder(self, model: LocalModel) -> Path | None:
        """Return the folder *model* ships in, or ``None`` when the app does not carry it."""
        if self._bundled_root is None:
            return None
        folder = self._bundled_root / model_folder(model)
        return folder if folder.is_dir() else None

    def bundled_missing(self, models: Iterable[LocalModel]) -> list[LocalModel]:
        """Return the models of *models* the app's own bundle does not carry completely.

        Only the bundle counts, never the download folder: a build that lost its models is
        found out even on a computer where they were downloaded earlier.  A folder that exists
        but lacks the marker or a file at its pinned size is as missing as no folder.
        """
        missing: list[LocalModel] = []
        for model in models:
            folder = self.bundled_folder(model)
            if folder is None or not self._complete(folder, model):
                missing.append(model)
        return missing

    def is_installed(self, model: LocalModel) -> bool:
        """Return whether *model* is complete: the marker is there and its files are there.

        Cheap on purpose (no hashing): the readiness line asks it every few seconds.
        """
        return self._installed_folder(model) is not None

    def folder_of(self, model: LocalModel) -> Path:
        """Return the folder *model* is installed in, the bundle first.

        The folder the loader is handed: spaCy loads a name-detection model from here.

        Raises:
            ModelMissingError: if *model* is not installed.
        """
        folder = self._installed_folder(model)
        if folder is None:
            raise ModelMissingError(app_files_missing(model.repo))
        return folder

    def _installed_folder(self, model: LocalModel) -> Path | None:
        """Return the folder *model* is complete in (the bundle first), or ``None``."""
        for folder in (self.bundled_folder(model), self.folder(model)):
            if folder is not None and self._complete(folder, model):
                return folder
        return self._pip_installed_folder(model)

    def _pip_installed_folder(self, model: LocalModel) -> Path | None:
        """Return the folder pip unpacked *model* into at its pinned version, or ``None``."""
        if self._pip_root is None or not model.archive_root:
            return None
        folder = self._pip_root / model.archive_root
        return folder if (folder / _ARCHIVE_META).is_file() else None

    @staticmethod
    def _complete(folder: Path, model: LocalModel) -> bool:
        """Return whether *folder* holds *model* completely."""
        if not (folder / MODEL_MARKER).is_file():
            return False
        if model.archive_root:
            # Unpacked from the archive: the model's own description is what a load needs.
            return (folder / _ARCHIVE_META).is_file()
        for file in model.files:
            try:
                if (folder / file.name).stat().st_size != file.size:
                    return False
            except OSError as exc:
                _logger.debug(
                    "Cannot stat %s, the model counts as incomplete: %s", file.name, kind_of(exc)
                )
                return False
        return True

    def missing(self, models: Iterable[LocalModel]) -> list[LocalModel]:
        """Return the models of *models* that are not installed."""
        return [m for m in models if not self.is_installed(m)]

    def missing_bytes(self, models: Iterable[LocalModel]) -> int:
        """Return the bytes still to download for *models* (whole files that are absent)."""
        total = 0
        for model in self.missing(models):
            if model.archive_root:
                total += model.size
                continue
            folder = self.folder(model)
            for file in model.files:
                if not self._file_ok(folder / file.name, file):
                    total += file.size
        return total

    def file(self, model: LocalModel, name: str) -> Path:
        """Return the path of file *name* of *model*.

        Raises:
            ModelMissingError: if *model* is not installed.
        """
        return self.folder_of(model) / name

    # ── download ──────────────────────────────────────────────────────────

    def download(
        self,
        models: Iterable[LocalModel],
        *,
        on_progress: ProgressFn | None = None,
        cancel: threading.Event | None = None,
    ) -> None:
        """Download what is missing of *models*, checking every file.

        Raises:
            ModelDownloadCancelledError: when *cancel* is set (no partial file is kept).
            ModelDownloadError: for any other failure, with a sentence a teacher can act on.
        """
        with _one_download_at_a_time(cancel):
            # Worked out inside the lock: a download that waited finds the files there.
            todo = self.missing(models)
            total = self.missing_bytes(todo)
            done = 0
            if on_progress:
                on_progress(done, total)
            for model in todo:
                folder = self.folder(model)
                try:
                    folder.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    raise ModelDownloadError(
                        model_folder_not_writable(folder, message_of(exc))
                    ) from exc
                if model.archive_root:
                    self._fetch_archive(model, folder, done, total, on_progress, cancel)
                    done += model.size
                    continue
                for file in model.files:
                    target = folder / file.name
                    if self._file_ok(target, file):
                        continue
                    before = done

                    def report(n: int, base: int = before) -> None:
                        if on_progress:
                            on_progress(base + n, total)

                    self._fetch(model.url(file), file, target, report, cancel)
                    done += file.size
                self._mark(folder, model)
                _logger.info("Downloaded %s (%s)", model.repo, model.short_revision)
            if on_progress:
                on_progress(total, total)

    def _fetch_archive(
        self,
        model: LocalModel,
        folder: Path,
        done: int,
        total: int,
        on_progress: ProgressFn | None,
        cancel: threading.Event | None,
    ) -> None:
        """Download the one archive of *model*, unpack the model from it, and drop the archive."""
        file = model.files[0]
        archive = folder / file.name

        def report(n: int) -> None:
            if on_progress:
                on_progress(done + n, total)

        self._fetch(model.url(file), file, archive, report, cancel)
        self._unpack(archive, model, folder)
        try:
            archive.unlink()
        except OSError as exc:
            _logger.warning("Could not delete %s after unpacking it: %s", archive, kind_of(exc))
        self._mark(folder, model)
        _logger.info("Downloaded %s (%s)", model.repo, model.short_revision)

    def _unpack(self, archive: Path, model: LocalModel, folder: Path) -> None:
        """Extract the model of *model* from *archive* into *folder*.

        Only the members under :attr:`LocalModel.archive_root` are written, and a member that
        would land outside *folder* (an absolute path, a ``..``) refuses the whole archive: a
        download that asks for more than the model it should hold is not unpacked at all.

        Raises:
            ModelDownloadError: if the archive cannot be read, or holds what no model does.
        """
        root = PurePosixPath(model.archive_root)
        try:
            with zipfile.ZipFile(archive) as contents:
                written = 0
                for info in contents.infolist():
                    if info.is_dir():
                        continue
                    member = PurePosixPath(info.filename)
                    if member.is_absolute() or ".." in member.parts:
                        raise ModelDownloadError(model_archive_damaged(archive.name))
                    if member.parts[: len(root.parts)] != root.parts:
                        continue
                    relative = Path(*member.parts[len(root.parts) :])
                    if not relative.parts:
                        continue
                    target = folder / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with contents.open(info) as source, target.open("wb") as out:
                        shutil.copyfileobj(source, out)
                    written += 1
        except zipfile.BadZipFile as exc:
            raise ModelDownloadError(model_archive_damaged(archive.name)) from exc
        except OSError as exc:
            raise ModelDownloadError(model_folder_not_writable(folder, message_of(exc))) from exc
        if not written:
            raise ModelDownloadError(model_archive_damaged(archive.name))

    @staticmethod
    def _mark(folder: Path, model: LocalModel) -> None:
        """Write the marker that makes *folder* a complete model."""
        try:
            (folder / MODEL_MARKER).write_text(model.revision, encoding="utf-8")
        except OSError as exc:
            raise ModelDownloadError(model_folder_not_writable(folder, message_of(exc))) from exc

    def _file_ok(self, path: Path, file: ModelFile) -> bool:
        try:
            return path.is_file() and path.stat().st_size == file.size
        except OSError as exc:
            _logger.debug("Cannot stat %s, treating it as not downloaded: %s", path, kind_of(exc))
            return False

    def _fetch(
        self,
        url: str,
        file: ModelFile,
        target: Path,
        report: Callable[[int], None],
        cancel: threading.Event | None,
    ) -> None:
        import requests  # noqa: PLC0415

        part = target.with_name(target.name + ".part")
        digest = hashlib.sha256()
        size = 0
        try:
            try:
                response = (self._http_get or requests.get)(
                    url,
                    stream=True,
                    timeout=_TIMEOUT,
                    headers={"User-Agent": f"teachers-teammate/{__version__}"},
                )
            except requests.RequestException as exc:
                raise ModelDownloadError(_network_message(url, exc)) from exc
            # Closed on every way out (cancel, failure, success): a streamed response keeps
            # its connection until then.
            with closing(response):
                try:
                    response.raise_for_status()
                except requests.RequestException as exc:
                    raise ModelDownloadError(_network_message(url, exc)) from exc
                try:
                    with part.open("wb") as out:
                        for chunk in response.iter_content(chunk_size=_CHUNK):
                            if cancel is not None and cancel.is_set():
                                raise ModelDownloadCancelledError(download_cancelled())
                            if not chunk:
                                continue
                            out.write(chunk)
                            digest.update(chunk)
                            size += len(chunk)
                            if size > file.size:
                                # The answer outgrew the file it should be: reading on would
                                # fill the disk for a download that cannot pass the check.
                                raise ModelDownloadError(download_too_large(file.name))
                            report(size)
                except requests.RequestException as exc:
                    raise ModelDownloadError(_network_message(url, exc)) from exc
                except OSError as exc:
                    raise ModelDownloadError(_disk_message(part, exc)) from exc
            if size != file.size or digest.hexdigest() != file.sha256:
                raise ModelDownloadError(download_damaged(file.name))
            try:
                os.replace(part, target)
            except OSError as exc:
                raise ModelDownloadError(_disk_message(target, exc)) from exc
        finally:
            part.unlink(missing_ok=True)


def _network_message(url: str, exc: Exception) -> Message:
    """Return what a failed request says, naming the host the network must allow."""
    host = urlsplit(url).hostname or url
    return model_host_unreachable(host, exc.__class__.__name__)


def _disk_message(path: Path, exc: OSError) -> Message:
    """Return what a file that cannot be written says."""
    return model_folder_not_writable(path.parent, message_of(exc))
