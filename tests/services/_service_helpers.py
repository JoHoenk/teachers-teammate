"""Shared helpers for the unit tests of the application services.

Every test file of ``test_run_service`` / ``test_documents_service`` / ``test_commands_service``
builds its services the way the entry points do (:func:`build_app_services`), so a test overrides
only the part it is about.  The helpers here are the ones more than one of those files needs.
"""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import MagicMock
import pytest
from teachers_teammate.config import Config
from teachers_teammate.composition import (
    AppServices,
    FileParts,
    OllamaParts,
    Overrides,
    build_app_services,
)
from teachers_teammate.application.documents import DocumentCommands
from teachers_teammate.application.ports import (
    AddonPackages,
    HardwareProbe,
    OllamaProgram,
    OllamaServer,
    ServerDiscovery,
)
from teachers_teammate.domain.document_state import CorrectionRecord, OcrResult, document_texts_of
from teachers_teammate.domain.document_texts import DocumentTexts
from teachers_teammate.domain.ollama_snapshot import InstalledModel, ServerSnapshot
from teachers_teammate.domain.teacher_work import TeacherWork, text_identity
from teachers_teammate.infrastructure.document_store import FileDocumentStore
from teachers_teammate.infrastructure.input_files import InputFiles
from teachers_teammate.domain.text import text_of
from teachers_teammate.infrastructure.model_files import ModelStore
from teachers_teammate.infrastructure.preview_image_store import PreviewImageStore
from teachers_teammate.infrastructure.state_repository import (
    StateRepository,
    compute_file_hash,
)
from teachers_teammate.application.run._freshness import CacheReconciliationService
from teachers_teammate.infrastructure.storage_root import document_stem
from teachers_teammate.messages import Message
from tests.conftest import (
    fake_reader_store,
    make_config,
    make_key_facts,
    teacher_work_store,
)
from tests.fakes.fake_hardware_probe import FakeHardwareProbe
from tests.fakes.fake_input_reader import FakeInputReader
from tests.fakes.fake_ollama_program import FakeOllamaProgram
from tests.fakes.fake_ollama_server import FakeOllamaServer
from tests.fakes.fake_result_cache import FakeResultCache
from tests.fakes.fake_server_discovery import FakeServerDiscovery


def _input_reader_of(*names: str) -> FakeInputReader:
    """A reader of input files that finds the files called *names* (none by default)."""
    return FakeInputReader([Path(name) for name in names])


#: The module the Ollama program lookup lives in, as the tests patch it.
_INSTALL = "teachers_teammate.infrastructure.ollama_install"
#: The reader's model files as the tests find them: in place, unless a test passes its own store.
_DEFAULT_STORE: ModelStore | None = None


def _build_services(**overrides) -> AppServices:
    """Return the services built the way the entry points build them.

    The reader's model files come from ``_DEFAULT_STORE``, so a run over these services meets a
    computer that has the reader installed unless a test says otherwise.
    """
    overrides.setdefault("files", FileParts(models=_DEFAULT_STORE))
    parts = {name: overrides.pop(name) for name in ("files", "ollama") if name in overrides}
    return build_app_services(overrides=Overrides(**overrides), **parts)


def _make_svc(  # one keyword per part a test replaces
    *,
    result_cache=None,
    inputs=None,
    model_store=None,
    hardware: HardwareProbe | None = None,
    ollama: OllamaServer | None = None,
    program: OllamaProgram | None = None,
    server_discovery: ServerDiscovery | None = None,
    addons: AddonPackages | None = None,
) -> AppServices:
    """Return the services over a computer nothing is probed from unless a test scripts one."""
    return _build_services(
        inputs=inputs or _input_reader_of(),
        result_cache=result_cache or FakeResultCache(_empty_store()),
        files=FileParts(models=model_store or _DEFAULT_STORE, addons=addons),
        hardware=hardware if hardware is not None else FakeHardwareProbe(),
        ollama=OllamaParts(
            server=ollama,
            program=program if program is not None else FakeOllamaProgram(found=False),
            discovery=server_discovery if server_discovery is not None else FakeServerDiscovery(),
        ),
    )


def _svc_with_document(
    tmp_path: Path,
    *,
    reading: str = "hello world",
    text_format: str = "plain",
    corrected: str = "",
    review: dict | None = None,
) -> tuple[AppServices, Path]:
    """A service over a real state store holding one document the machine read."""
    source = tmp_path / "scan.png"
    source.write_text("x")
    repo = StateRepository(tmp_path / "state")
    state = repo.record_ocr_result(
        source,
        repo.load_or_create(source, compute_file_hash(source)),
        OcrResult(
            source_hash=compute_file_hash(source),
            reading=reading,
            preview_img="",
            source_image="",
            ocr_config_hash="ocr",
            preview_config_hash="",
            text_format=text_format,
        ),
    )
    if corrected:
        repo.record_correction_result(
            source,
            state,
            CorrectionRecord(
                answer_text=corrected,
                correction_config_hash="corr",
                answer_review=review,
                source_hash=text_identity(reading),
            ),
        )
    return _make_svc(result_cache=FakeResultCache(repo)), source


# ── run_selected / run_preview_only ───────────────────────────────────────


def _repo_with_document(
    tmp_path: Path, *, corrected: str = "", review: dict | None = None, text_format: str = "plain"
) -> tuple[StateRepository, Path]:
    """A state store holding one document the machine read, and proofread when asked."""
    source = tmp_path / "input" / "note.txt"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("hello world")
    repo = StateRepository(tmp_path / "state")
    state = repo.record_ocr_result(
        source,
        repo.load_or_create(source, compute_file_hash(source)),
        OcrResult(
            source_hash=compute_file_hash(source),
            reading="hello world",
            preview_img="",
            source_image="",
            ocr_config_hash="ocr",
            preview_config_hash="",
            text_format=text_format,
        ),
    )
    if corrected:
        repo.record_correction_result(
            source,
            state,
            CorrectionRecord(
                answer_text=corrected,
                correction_config_hash="corr",
                answer_review=review,
                source_hash=text_identity("hello world"),
            ),
        )
    return repo, source


def _commands_for(repo: StateRepository, **kwargs) -> DocumentCommands:
    """The window's write commands over *repo*, with the teacher's work in a temporary folder."""
    work_store = kwargs.pop("work_store", teacher_work_store())
    kwargs.setdefault(
        "documents_for",
        lambda _config: FileDocumentStore(repo, work_store),
    )
    return DocumentCommands(facts=make_key_facts(), **kwargs)


def _empty_store() -> MagicMock:
    """Return a state store that has no result for any file."""
    store = MagicMock()
    store.load_valid.return_value = None
    return store


def _reader_service(tmp_path: Path, *, ollama: OllamaServer | None = None) -> AppServices:
    """Return a service over an empty reader store that finds the files of a real folder."""
    return _make_svc(
        model_store=fake_reader_store(tmp_path, installed=False),
        inputs=InputFiles(),
        ollama=ollama,
    )


# ── what the recommendation service is asked for ────────────────────────────


def _ollama_config(tmp_path: Path, **overrides):
    """Config whose OCR and proofreading both use Ollama."""
    values: dict = {
        "ocr_engine": "ollama",
        "ocr_model": "qwen3-vl:8b",
        "correction_enabled": True,
        "correction_provider": "ollama",
        "correction_model": "qwen3.5:9b",
    }
    values.update(overrides)
    return make_config(tmp_path, **values)


def _serving(models: list[str], error: Message | None = None) -> ServerSnapshot:
    """Return the answer of a server with *models* installed and *error* when it is down."""
    return ServerSnapshot(
        version="0.12.3",
        models=tuple(InstalledModel(tag=tag) for tag in models),
        unreachable=error,
    )


def _server_answers(models: list[str], error: Message | None = None) -> FakeOllamaServer:
    """Return the server port answering with *models* installed and *error* when it is down."""
    return FakeOllamaServer(answer=_serving(models, error))


def _computer(svc, monkeypatch, *, profile, card_gb=None, reason=None) -> None:
    """Make *svc* report *profile*, as the probe it was built with would be described."""
    from teachers_teammate.domain.hardware_profile import DetectionReason, HardwareDetection  # noqa: PLC0415

    detection = HardwareDetection(
        profile=profile,
        reason=reason or DetectionReason.GPU_DETECTED,
        memory_gb=card_gb,
        system_memory_gb=64.0,
    )
    monkeypatch.setattr(
        svc.recommendations, "resolve_hardware_profile", lambda _setting, _url: detection
    )


def _proofread(
    tmp_path: Path, *names: str, model: str = "qwen3.5:9b"
) -> tuple[Config, StateRepository, list[Path]]:
    """Return a config, a repository and sources with a stored proofreading each."""
    cfg = make_config(tmp_path, correction_enabled=True, correction_model=model)
    repo = StateRepository(tmp_path / "state")
    recon = CacheReconciliationService(
        facts=make_key_facts(),
        state_repo=repo,
        artifact_store=PreviewImageStore(tmp_path / "art"),
        config=cfg,
        stem=document_stem,
    )
    sources: list[Path] = []
    for name in names:
        source = tmp_path / name
        source.write_text(f"text of {name}")
        ctx = recon.prepare(source, source_hash=compute_file_hash(source))
        ctx = recon.record_ocr(
            source,
            ctx,
            reading=f"text of {name}",
            preview_img="",
            source_image="",
            text_format="plain",
        )
        recon.record_correction(
            source,
            ctx,
            answer_text=f"corrected {name}",
            source_text=f"text of {name}",
        )
        sources.append(source)
    return cfg, repo, sources


def _change_work(source: Path, change) -> None:
    """Apply *change* to the work of *source*, as the window's commands do."""
    teacher_work_store().update(compute_file_hash(source), source.name, change)


def _texts_of(repo: StateRepository, source: Path, work: TeacherWork | None) -> DocumentTexts:
    """Return the texts *source* has under *work*, as the window's commands see them."""
    state = repo.load(source)
    assert state is not None
    return document_texts_of(state, work, text_of)


def reader_models_in_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every service built here a store that holds the built-in reader's models."""
    monkeypatch.setattr(
        sys.modules[__name__], "_DEFAULT_STORE", fake_reader_store(tmp_path / "default_reader")
    )
