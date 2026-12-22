"""Shared pytest fixtures for the test suite."""

from __future__ import annotations

import dataclasses
import faulthandler
import functools
import importlib.util
import io
import ipaddress
import logging
import os
from collections.abc import Callable, Iterable, Iterator, MutableMapping
from pathlib import Path
import shutil
import socket
import sys
import threading
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock

import pytest
from hypothesis import settings

from tests._places import locate
from tests._qt_events import deliver_queued_events
from tests.fakes.key_file import KeyFile
from tests.fakes.memory_settings import MemorySettings
from tests.fakes.recorded_events import RecordedEvents

if TYPE_CHECKING:
    from teachers_teammate.application.api_keys import ApiKeys
    from teachers_teammate.application.engines import TextEngines
    from teachers_teammate.application.run import JobBuilder
    from teachers_teammate.config import Config
    from teachers_teammate.domain.hardware_profile import HardwareDetection
    from teachers_teammate.domain.ollama_address import ServerLocator
    from teachers_teammate.domain.request_figures import RequestFigures
    from teachers_teammate.domain.run_events import Events
    from teachers_teammate.infrastructure.model_connections import LlmBuilder
    from teachers_teammate.infrastructure.model_files import ModelStore
    from langchain_core.language_models import BaseChatModel
    from teachers_teammate.composition import AnonymizerBuilder, EngineParts
    from teachers_teammate.infrastructure.teacher_work_store import TeacherWorkStore
    from teachers_teammate.application.ports import (
        ProofreadingUnit,
        SecretStore,
        SpeedStore,
    )

# Use headless Qt in CI/local Bazel test runs unless explicitly overridden.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_API", "pyside6")

# ── Image / PDF fixtures ───────────────────────────────────────────────────


@pytest.fixture
def sample_png(tmp_path: Path) -> Path:
    """A white PNG rendering legible black text ("Hello World").

    The text is large enough that a real OCR engine (the built-in reader) returns a
    non-empty result, which the integration tests rely on. Other consumers only
    need a valid, openable image.
    """
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

    img = Image.new("RGB", (400, 120), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=48)
    draw.text((20, 30), "Hello World", fill=(0, 0, 0), font=font)
    path = tmp_path / "sample.png"
    img.save(path)
    return path


@pytest.fixture
def sample_pdf(tmp_path: Path, sample_png: Path) -> Path:
    """A single-page PDF wrapping the sample PNG."""
    from PIL import Image  # noqa: PLC0415

    pdf_path = tmp_path / "sample.pdf"
    Image.open(sample_png).convert("RGB").save(str(pdf_path), "PDF")
    return pdf_path


@pytest.fixture
def sample_multipage_pdf(tmp_path: Path, sample_png: Path):
    """A factory for a scanned PDF of *pages* pages, each one the sample PNG.

    A scanned PDF has no text layer, so every page is rendered and prepared — the case in
    which the app keeps more than one page image.  With *shadow* the pages are lit from the
    right, so the automatic preparation has something to do on each of them.
    """
    from PIL import Image  # noqa: PLC0415

    def write(name: str = "sample.pdf", *, pages: int = 3, shadow: bool = False) -> Path:
        pdf_path = tmp_path / name
        page = Image.open(sample_png).convert("RGB")
        if shadow:
            import numpy as np  # noqa: PLC0415

            gradient = np.linspace(0.4, 1.0, page.width)[None, :, None]
            page = Image.fromarray((np.asarray(page, dtype=np.float32) * gradient).astype(np.uint8))
        page.save(
            str(pdf_path),
            "PDF",
            save_all=True,
            append_images=[page.copy() for _ in range(pages - 1)],
        )
        return pdf_path

    return write


_ANNOTATIONS: dict[str, bytes] = {
    "Ink": (
        b"<< /Type /Annot /Subtype /Ink /Rect [100 100 200 200] "
        b"/InkList [[100 100 150 150 200 100]] /C [1 0 0] >>"
    ),
    "FreeText": (
        b"<< /Type /Annot /Subtype /FreeText /Rect [100 100 300 140] "
        b"/Contents (42 apples) /DA (/Helv 12 Tf 0 g) >>"
    ),
    "Widget": (
        b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (answer) /V (42 apples) "
        b"/Rect [100 100 300 140] >>"
    ),
    "Highlight": (
        b"<< /Type /Annot /Subtype /Highlight /Rect [72 715 300 735] "
        b"/QuadPoints [72 735 300 735 72 715 300 715] /C [1 1 0] >>"
    ),
}


def _page_content_parts(
    escaped_text: str,
    media_box: tuple[int, int, int, int],
    *,
    image: str | None,
    image_size: tuple[int, int] | None,
    scribbles: int,
    ruled_lines: int,
) -> list[str]:
    """Return the content-stream operators of one :func:`write_text_pdf` page."""
    left, bottom, right, top = media_box
    parts: list[str] = []
    if image:
        width, height = image_size or (right - left, top - bottom)
        parts.append(f"q {width} 0 0 {height} {left} {bottom} cm /{image} Do Q")
    parts.append(f"BT /F1 12 Tf {left + 72} {top - 72} Td ({escaped_text}) Tj ET")
    for i in range(scribbles):
        x, y = left + 100 + 10 * i, bottom + 300
        parts.append(f"{x} {y} m {x + 5} {y + 20} {x + 10} {y - 20} {x + 15} {y} c S")
    for i in range(ruled_lines):
        y = bottom + 200 + 10 * i
        parts.append(f"{left + 50} {y} m {right - 50} {y} l S")
    return parts


def write_text_pdf(  # noqa: PLR0913  # each keyword toggles one PDF feature under test
    path: Path,
    pages: list[str],
    *,
    full_page_image: bool = False,
    image_in_form: bool = False,
    image_size: tuple[int, int] | None = None,
    annotation: str | None = None,
    scribbles: int = 0,
    ruled_lines: int = 0,
    media_box: tuple[int, int, int, int] = (0, 0, 612, 792),
) -> Path:
    """Write a PDF whose pages carry *pages* as a real (embedded) text layer.

    ``full_page_image`` adds a media-box-sized image under the text (a scan with a text
    layer); ``image_in_form`` draws that image from a scaled Form XObject instead of
    directly.  ``image_size`` (width, height in points) adds an image of that size at the
    page's lower-left corner instead (a pasted photo or logo).  ``annotation`` names a
    subtype of :data:`_ANNOTATIONS` to add to every page.  ``scribbles`` adds that many
    curved pen strokes as vector paths, ``ruled_lines`` that many horizontal lines.
    ``media_box`` sets the page box, which need not start at the origin.
    """
    objects: list[bytes] = [b""]  # 1-based ids; index 0 unused

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects) - 1

    left, bottom, right, top = media_box
    has_image = full_page_image or image_in_form or image_size is not None

    catalog_id = add(b"")
    pages_id = add(b"")
    font_id = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    image_id = (
        add(
            b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray "
            b"/BitsPerComponent 8 /Length 1 >>\nstream\n\x80\nendstream"
        )
        if has_image
        else 0
    )
    form_id = 0
    if image_in_form:
        form_stream = b"q 1 0 0 1 0 0 cm /Im1 Do Q"
        form_id = add(
            b"<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] "
            b"/Resources << /XObject << /Im1 %d 0 R >> >> /Length %d >>\nstream\n"
            % (image_id, len(form_stream))
            + form_stream
            + b"\nendstream"
        )
    page_ids: list[int] = []
    for text in pages:
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        parts = _page_content_parts(
            escaped,
            media_box,
            image="Fm1" if image_in_form else "Im1" if has_image else None,
            image_size=image_size,
            scribbles=scribbles,
            ruled_lines=ruled_lines,
        )
        stream = " ".join(parts).encode("latin-1")
        content_id = add(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        annots = b""
        if annotation:
            annot_id = add(_ANNOTATIONS[annotation])
            annots = b" /Annots [%d 0 R]" % annot_id
        xobjects = b""
        if image_in_form:
            xobjects = b" /XObject << /Fm1 %d 0 R >>" % form_id
        elif has_image:
            xobjects = b" /XObject << /Im1 %d 0 R >>" % image_id
        page_ids.append(
            add(
                b"<< /Type /Page /Parent %d 0 R /MediaBox [%d %d %d %d] /Contents %d 0 R "
                b"/Resources << /Font << /F1 %d 0 R >>%s >>%s >>"
                % (pages_id, left, bottom, right, top, content_id, font_id, xobjects, annots)
            )
        )
    kids = b" ".join(b"%d 0 R" % pid for pid in page_ids)
    objects[pages_id] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(page_ids))
    objects[catalog_id] = b"<< /Type /Catalog /Pages %d 0 R >>" % pages_id

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj_id in range(1, len(objects)):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % obj_id + objects[obj_id] + b"\nendobj\n"
    xref_pos = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % len(objects)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects),
        catalog_id,
        xref_pos,
    )
    path.write_bytes(bytes(out))
    return path


# ── Config helper ──────────────────────────────────────────────────────────


def _slice_of_key() -> dict[str, tuple[str, str]]:
    """Return the slice of a :class:`~teachers_teammate.config.Config` each settings key is read
    into, so a test overrides a field by the key a settings file would hold it under."""
    from teachers_teammate.config import (  # noqa: PLC0415
        AnonymizerSettings,
        OutputConfig,
        ProofreadingConfig,
        ReviewConfig,
        settings_keys,
    )

    return {
        key: (part, name)
        for part, cls in (
            ("proofreading", ProofreadingConfig),
            ("review", ReviewConfig),
            ("output", OutputConfig),
            ("anonymizer", AnonymizerSettings),
        )
        for key, name in settings_keys(cls).items()
    }


#: The field of :class:`~teachers_teammate.config.OcrConfig` each flat OCR key is read into.
_OCR_FIELD_OF_KEY = {
    "ocr_engine": "engine",
    "ocr_model": "model",
    "preprocess_method": "preprocess_method",
    "ocr_temperature": "temperature",
}


def _route(
    settings: dict[str, Any], slices: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Apply *settings* to *slices*; return the slices, the OCR fields and the rest."""
    reader_fields: dict[str, Any] = {}
    scalars: dict[str, Any] = {}
    slice_of_key = _slice_of_key()
    for key, value in settings.items():
        if key in slices:
            slices[key] = value
        elif key in slice_of_key:
            part, field_name = slice_of_key[key]
            slices[part] = dataclasses.replace(slices[part], **{field_name: value})
        elif key in _OCR_FIELD_OF_KEY:
            reader_fields[_OCR_FIELD_OF_KEY[key]] = value
        else:
            scalars[key] = value
    return slices, reader_fields, scalars


def config_kwargs(
    *,
    input_dir: Path,
    output_dir: Path,
    recursive: bool = False,
    ocr: Any = None,
    **settings: Any,
) -> dict[str, Any]:
    """Return the constructor arguments of a :class:`~teachers_teammate.config.Config`.

    *settings* is flat as a settings file holds it: a key overrides the field of the slice it
    belongs to (``correction_enabled=``), and a slice's own name replaces the whole slice
    (``proofreading=``).  "Original page" is the default preparation, so tests do not depend on
    the automatic one.
    """
    from teachers_teammate.config import (  # noqa: PLC0415
        AnonymizerSettings,
        OcrConfig,
        OutputConfig,
        ProofreadingConfig,
        ReviewConfig,
    )

    slices = {
        "proofreading": ProofreadingConfig(),
        "review": ReviewConfig(),
        "output": OutputConfig(),
        "anonymizer": AnonymizerSettings(),
    }
    slices, reader_fields, scalars = _route(settings, slices)
    page: dict[str, Any] = {"engine": "ppocr", "model": "", "preprocess_method": "none"}
    page.update(reader_fields)
    reader = ocr if ocr is not None else OcrConfig(**page)
    return {
        "input_dir": input_dir,
        "output_dir": output_dir,
        "recursive": recursive,
        "ocr": reader,
        **scalars,
        **slices,
    }


def with_settings(config: Config, **settings: Any) -> Config:
    """Return *config* with *settings* applied, keyed as a settings file keys a value."""
    slices = {
        "proofreading": config.proofreading,
        "review": config.review,
        "output": config.output,
        "anonymizer": config.anonymizer,
    }
    slices, reader_fields, scalars = _route(settings, slices)
    if reader_fields:
        slices["ocr"] = dataclasses.replace(config.ocr, **reader_fields)
    return dataclasses.replace(config, **scalars, **slices)


def make_config(tmp_path: Path, **overrides: object):
    """Return a minimal :class:`~teachers_teammate.config.Config` suitable for testing.

    ``output_dir`` is created automatically.  A field is overridden by the settings key that holds
    it (``correction_enabled=``) or by naming the whole slice (``proofreading=``).
    """
    from teachers_teammate.config import Config  # noqa: PLC0415

    output_dir = overrides.pop("output_dir", tmp_path / "output")
    assert isinstance(output_dir, Path)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_dir = overrides.pop("input_dir", tmp_path / "input")
    assert isinstance(input_dir, Path)
    input_dir.mkdir(parents=True, exist_ok=True)
    recursive = overrides.pop("recursive", False)

    defaults: dict[str, object] = {
        "language": "English",
        "ollama_url": "http://127.0.0.1:11434",
        "ocr_timeout": 60,
        "correction_enabled": False,
        "correction_provider": "openai",
        "correction_model": "",
    }
    defaults.update(overrides)
    return Config(
        **config_kwargs(
            input_dir=input_dir, output_dir=output_dir, recursive=bool(recursive), **defaults
        )
    )


def make_api_keys(
    store: SecretStore, environment: Callable[[str], str | None] = os.environ.get
) -> ApiKeys:
    """Return the app's keys over *store*, reading *environment* for the exported keys."""
    from teachers_teammate.application.api_keys import ApiKeys  # noqa: PLC0415

    return ApiKeys(store, environment)


def make_key_facts():
    """Return this computer's key facts with an empty model folder, as a test finds it.

    The cache keys a document gets are worked out from these; a test never reads the models of
    the machine it runs on.
    """
    from teachers_teammate.application.engines import (  # noqa: PLC0415
        APP_EXCHANGES,
        exchange_identity,
    )
    from teachers_teammate.infrastructure.key_facts import MachineKeyFacts  # noqa: PLC0415
    from teachers_teammate.infrastructure.model_files import ModelStore  # noqa: PLC0415

    identity = functools.partial(exchange_identity, exchanges=APP_EXCHANGES)
    return MachineKeyFacts(ModelStore(), identity)


def pipeline_dependencies(tmp_path: Path, **fields: object):
    """Return what a run is given from outside; its speed samples go into *tmp_path*.

    The teacher's work and the model folder are the app's own stores, which the autouse fixtures
    point at empty temporary folders: a run and the test that set the work up see one folder.  A
    test that replaces a part of the run hands it in as a *field*: the ports of
    :class:`~teachers_teammate.composition.RunPorts` first, then any field of
    :class:`~teachers_teammate.application.run.RunDependencies` itself.
    """
    from dataclasses import replace  # noqa: PLC0415

    from teachers_teammate.application.engines import (  # noqa: PLC0415
        APP_EXCHANGES,
        exchange_identity,
    )
    from teachers_teammate.composition import (  # noqa: PLC0415
        EngineParts,
        RunPorts,
        run_dependencies,
    )
    from teachers_teammate.infrastructure.document_writer import OutputFiles  # noqa: PLC0415
    from teachers_teammate.infrastructure.input_files import InputFiles  # noqa: PLC0415
    from teachers_teammate.infrastructure.key_facts import MachineKeyFacts  # noqa: PLC0415
    from teachers_teammate.infrastructure.model_files import ModelStore  # noqa: PLC0415
    from teachers_teammate.infrastructure.preview_image_store import PreviewImageStore  # noqa: PLC0415
    from teachers_teammate.infrastructure.result_cache import ResultFolders  # noqa: PLC0415
    from teachers_teammate.infrastructure.state_repository import StateRepository  # noqa: PLC0415
    from teachers_teammate.infrastructure.speed_store import FileSpeedStore  # noqa: PLC0415

    model_store = cast(ModelStore, fields.pop("model_store", None) or ModelStore())
    task_text = fields.pop("task_text", None)
    # What a test stands in for one of the engines: a page reader, a corrector, a review.
    engines = EngineParts(
        page_reader=cast(Any, fields.pop("page_reader", None)),
        corrector=cast(Any, fields.pop("corrector", None)),
        evaluator=cast(Any, fields.pop("evaluator", None)),
    )
    ports = RunPorts(
        names_for=cast(Any, fields.pop("anonymizer", None) or app_anonymizer()),
        facts=MachineKeyFacts(
            model_store, functools.partial(exchange_identity, exchanges=APP_EXCHANGES)
        ),
        inputs=cast(Any, fields.pop("inputs", None) or InputFiles()),
        writer=cast(Any, fields.pop("writer", None) or OutputFiles()),
        result_cache=cast(
            Any,
            fields.pop("result_cache", None)
            or ResultFolders(documents=StateRepository, pages=PreviewImageStore),
        ),
        samples=cast(Any, fields.pop("samples", None) or FileSpeedStore(tmp_path)),
        work_store=cast(Any, fields.pop("work_store", None) or teacher_work_store()),
        model_files=model_store,
    )
    jobs = job_builder(
        cast(Any, ports.names_for),
        samples=cast(Any, ports.samples),
        model_store=model_store,
        llm=cast(Any, fields.pop("llm", None)),
        engines=engines,
    )
    dependencies = run_dependencies(
        ports,
        events=cast(Any, fields.pop("events", None)) or RecordedEvents(),
        jobs=jobs,
        task_text=cast(Any, task_text),
    )
    # What a test replaces besides the ports is a field of the run's dependencies: a stand-in
    # corrector, a client factory, the locator the test's servers are placed by.
    fields.setdefault("locate", locate)
    return replace(dependencies, **fields)


def llm_online(
    provider: str, model: str, ollama_url: str, *, locate: ServerLocator = locate
) -> bool:
    """Return whether a request to *model* on *provider* leaves this computer, as Privacy says.

    The privacy rule over the provider modules, with the tests' :func:`locate` unless a test places
    its server elsewhere.
    """
    from teachers_teammate.domain.data_location import (  # noqa: PLC0415
        DataLocation,
        llm_stage_location,
    )
    from teachers_teammate.domain.providers import provider_info  # noqa: PLC0415

    # The domain rule Privacy's ``data_flow.llm_online`` applies; an infrastructure test cannot
    # import the application layer.  ``test_text_engines`` holds the two to the same answers.
    info = provider_info(provider)
    where = llm_stage_location(
        self_hosted=info is not None and info.self_hosted, model=model, server=locate(ollama_url)
    )
    return where is DataLocation.ONLINE


def unkeyed_llm(*, provider: str, model: str, temperature: float) -> BaseChatModel:
    """Return the chat model of *provider* with no key: a test holds none."""
    from teachers_teammate.composition import build_llm  # noqa: PLC0415

    return build_llm(provider, model, temperature=temperature, api_key="")


def app_anonymizer() -> AnonymizerBuilder:
    """Return the app's anonymizer, over one privacy service's caches."""
    from teachers_teammate.application.anonymization import (  # noqa: PLC0415
        AnonymizationService,
    )
    from teachers_teammate.infrastructure.model_files import ModelStore  # noqa: PLC0415
    from teachers_teammate.infrastructure.spacy_models import SpacyModels  # noqa: PLC0415
    from teachers_teammate.infrastructure.system_locale import (  # noqa: PLC0415
        system_language,
    )

    return AnonymizationService(
        names=SpacyModels(ModelStore()), system_language=system_language
    ).anonymizer_for


def job_builder(
    names_for: AnonymizerBuilder,
    *,
    samples: SpeedStore,
    model_store: ModelStore | None = None,
    llm: LlmBuilder | None = None,
    engines: EngineParts | None = None,
    hardware: HardwareDetection | None = None,
    locate: ServerLocator = locate,
) -> JobBuilder:
    """Return the one builder of a job's engines, over the parts a test hands in.

    The app's own assembly of one job's engines (``composition._engines_for``) is handed in, so a
    run, a comparison and the speed test read a page, proofread a text and review it here as they
    do in the app.  *engines* stands a page reader, a corrector or a review in; *hardware* sizes a
    local model's context window, as a run's hardware does.
    """
    from teachers_teammate.application.run import JobBuilder  # noqa: PLC0415
    from teachers_teammate.composition import EngineParts, _engines_for  # noqa: PLC0415
    from teachers_teammate.infrastructure.model_files import ModelStore  # noqa: PLC0415
    from teachers_teammate.run_rules import resolve_run_windows  # noqa: PLC0415

    return JobBuilder(
        names_for=names_for,
        llm_online=functools.partial(llm_online, locate=locate),
        locate=locate,
        samples=samples,
        engines_for=functools.partial(
            _engines_for,
            model_files=model_store or ModelStore(),
            llm=llm or unkeyed_llm,
            engines=engines or EngineParts(),
        ),
        windows_for=lambda config: resolve_run_windows(config, hardware),
    )


def text_engines(  # noqa: PLR0913  # one keyword per part a run hands the engines
    config: Config,
    *,
    events: Events | None = None,
    samples: SpeedStore,
    stop_event: threading.Event | None = None,
    model_store: ModelStore | None = None,
    hardware: HardwareDetection | None = None,
    locate: ServerLocator = locate,
    tmp_dir: Path | None = None,
    figures: Callable[[RequestFigures], None] | None = None,
    **seams: Any,
) -> TextEngines:
    """Return the text engines of *config*, built as a run or a comparison builds them.

    The engines are put together by the one builder a run, a comparison and the speed test ask
    (:class:`~teachers_teammate.application.run.JobBuilder`), over the root's own assembly of them.
    Building contacts no server.  *tmp_dir* gives the engines page ports as a run's are (without
    it they are a comparison's, which reads no pages), and *figures* is told what every request
    cost — the run's samples, unless a test asks for the speed test's.  *seams* replaces one of
    the parts the root hands in (``llm``, ``anonymizer``, ``page_reader``).
    """
    from teachers_teammate.application.engines import (  # noqa: PLC0415
        JobAdditions,
        reading_refusal,
    )
    from teachers_teammate.application.run import (  # noqa: PLC0415
        RunStatsCollector,
        StepSampler,
    )
    from teachers_teammate.composition import EngineParts  # noqa: PLC0415
    from teachers_teammate.domain.run_events import Remark  # noqa: PLC0415
    from teachers_teammate.infrastructure.model_files import ModelStore  # noqa: PLC0415
    from teachers_teammate.run_rules import resolve_run_windows  # noqa: PLC0415

    stand_in = seams.pop("page_reader", None)
    unknown = set(seams) - {"llm", "anonymizer"}
    assert not unknown, f"not a part of a run: {sorted(unknown)}"
    anonymizer = cast(Any, seams.pop("anonymizer", None) or app_anonymizer())
    narrative = events or RecordedEvents()
    jobs = job_builder(
        anonymizer,
        samples=samples,
        model_store=model_store or ModelStore(),
        llm=seams.pop("llm", None),
        engines=EngineParts(page_reader=stand_in),
        hardware=hardware,
        locate=locate,
    )
    collector = RunStatsCollector(config.ollama_url, samples.add, samples.stamp)
    names = None
    if config.anonymizer.enabled:
        names, notice = anonymizer(config)
        if notice is not None:
            narrative(Remark(message=notice.message))
    added = JobAdditions(
        stop_event=stop_event,
        names=names,
        sampler=StepSampler(collector),
        figures=figures or collector.record,
    )
    windows = resolve_run_windows(config, hardware)
    if tmp_dir is None:
        return jobs.pageless_engines(config, events=narrative, added=added, windows=windows)
    return jobs.run_engines(
        config,
        events=narrative,
        tmp_dir=tmp_dir,
        added=added,
        refusal=lambda spec: reading_refusal(
            spec.engine,
            spec.model,
            locate=locate,
            ollama_url=config.ollama_url,
            recognition=config.recognition_enabled,
        ),
        windows=windows,
    )


def proofreading_unit(config: Config, **parts: Any) -> ProofreadingUnit:
    """Return the unit that proofreads one text with *config*, built as a comparison builds it.

    A test that needs the real unit behind a comparison's ``unit_for`` gets it here, from the one
    builder a comparison asks (:meth:`JobBuilder.proofreading_unit
    <teachers_teammate.application.run.JobBuilder.proofreading_unit>`), so what a comparison
    measures is what a run sends.  *parts* names what a test replaces: ``samples``,
    ``model_store``, ``llm``, ``anonymizer``, ``page_reader``, ``hardware``, ``locate``,
    ``events`` and the ``stop_event`` that ends a request.
    """
    from teachers_teammate.composition import EngineParts  # noqa: PLC0415

    cost = parts.pop("samples")
    events = parts.pop("events", None)
    stop_event = parts.pop("stop_event", None)
    jobs = job_builder(
        parts.pop("anonymizer", None) or app_anonymizer(),
        samples=cost,
        model_store=parts.pop("model_store", None),
        llm=parts.pop("llm", None),
        engines=EngineParts(page_reader=parts.pop("page_reader", None)),
        hardware=parts.pop("hardware", None),
        locate=parts.pop("locate", locate),
    )
    assert not parts, f"not a part of a run: {sorted(parts)}"
    return jobs.proofreading_unit(config, events=events, stop_event=stop_event)


# ── Network isolation ──────────────────────────────────────────────────────


def _is_loopback(host: object) -> bool:
    """Return whether *host* is the loopback interface, by name or by address."""
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if str(host) == "localhost":
        return True
    try:
        return ipaddress.ip_address(str(host)).is_loopback
    except ValueError:
        return False


def _connects_to_loopback(address: object) -> bool:
    """Return whether a socket's *address* stays on the loopback interface.

    A unix socket's address is a path, not a host, so it is not an address that leaves the
    computer.
    """
    if not isinstance(address, tuple) or not address:
        return True
    return _is_loopback(address[0])


@pytest.fixture(autouse=True)
def _no_network_but_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse every connection that is not loopback, naming the host it was asked for.

    The suite's one server is :class:`tests.fakes.fake_ollama.FakeOllama`, which listens on
    ``127.0.0.1``.  Anything else — a release feed, an update check, a model download, a
    provider a test forgot to replace — is refused here, in every runner (Bazel, plain pytest,
    the platform job), instead of depending on a CI machine without a network.
    """
    connect = socket.socket.connect
    connect_ex = socket.socket.connect_ex
    create_connection = socket.create_connection

    def refuse(address: object) -> None:
        host = address[0] if isinstance(address, tuple) and address else address
        raise OSError(f"the test suite asked for {host!r}, which is not the loopback interface")

    def guarded_connect(self: socket.socket, address: object) -> None:
        if not _connects_to_loopback(address):
            refuse(address)
        connect(self, address)  # ty: ignore[invalid-argument-type]

    def guarded_connect_ex(self: socket.socket, address: object) -> int:
        if not _connects_to_loopback(address):
            refuse(address)
        return connect_ex(self, address)  # ty: ignore[invalid-argument-type]

    def guarded_create_connection(address: tuple, *args: object, **kwargs: object) -> socket.socket:
        if not _connects_to_loopback(address):
            refuse(address)
        return create_connection(address, *args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)


@pytest.fixture(autouse=True)
def _no_background_network_tasks(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never let MainWindow reach the network for the update check during tests.

    MainWindow asks the release service at construction; no test may wait on a socket.  The
    module's own name is patched, so a test of the service itself keeps the real one.  A test
    marked ``real_update_check`` keeps the window's own check and gives it a stand-in feed.
    """
    if request.node.get_closest_marker("real_update_check") is not None:
        return
    try:
        from teachers_teammate.gui import _update_check  # noqa: PLC0415
    except ImportError:  # a target without PySide6
        return
    monkeypatch.setattr(_update_check, "check_for_update", lambda *args, **kwargs: None)


# ── Background tasks ───────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _background_tasks_end_with_the_test() -> Iterator[None]:
    """A test ends with no background task running, so none of it reaches the next test.

    The GUI runs its tasks on a shared pool of the whole process; a task still working when a
    test ends would report into the next one and make it flaky. No test has to ask for this.
    A task the test left is let finish; one still running a wait round later fails the test,
    and so does one that never ends.
    """
    yield
    background = sys.modules.get("teachers_teammate.gui._background")
    if background is None:  # a target without the GUI
        return
    deliver_queued_events()
    at_end = _unreported_tasks(background)
    left: set[Any] = set()
    # The answers can start the next task, hence the rounds.
    for round_ in range(3):
        if not _unreported_tasks(background):
            break
        background.wait_for_background_tasks(_WAIT_ROUND_MS)
        deliver_queued_events()
        if round_ == 0:
            left = at_end & _unreported_tasks(background)
    hung = _unreported_tasks(background)
    # A hung task stays pending: it fails the test that left it, and no later one.
    _reported_tasks.clear()
    _reported_tasks.update(background._active)
    left |= hung
    if left:
        pytest.fail(
            "the test ended with a background task still running: "
            + ", ".join(sorted(task.name for task in left)),
            pytrace=False,
        )


#: How long one round of letting a test's background tasks finish waits.
_WAIT_ROUND_MS = 3000
#: The tasks a test has already been failed for.
_reported_tasks: set[object] = set()


def _unreported_tasks(background: ModuleType) -> set[Any]:
    """Return the pending tasks no earlier test has been failed for."""
    return set(background._active) - _reported_tasks


@pytest.fixture(autouse=True)
def _models_dir_in_tmp(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Point the model store at an empty temporary folder: no test sees or fills the real one.

    The bundle of a checkout that fetched its models (``teachers_teammate/_models``) is switched
    off too, so a store meant to hold no models holds none.  A test that needs the built-in
    reader's models builds its own store (``reader_store``) or fakes the reader; none downloads.
    """
    monkeypatch.setenv("TEACHERS_TEAMMATE_MODELS_DIR", str(tmp_path_factory.mktemp("models")))
    monkeypatch.setenv("TEACHERS_TEAMMATE_BUNDLED_MODELS_DIR", "")


#: The data folder the app's own stores are given in the running test: what the teacher's work and
#: their verdicts are stored under.  :func:`teacher_work_store` reads it back, so a test's store and
#: the services the test drives see one folder.
_DATA_FOLDER: Path | None = None


@pytest.fixture(autouse=True)
def _the_teachers_own_folders_in_tmp(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Point the teacher's own folders at fresh temporary ones: no test fills the real ones.

    The composition root builds those folders from the data and config roots, so those are the
    seams patched here.  The work is keyed by the document's content, so two tests that use the same
    ``sample_png`` inside one process would otherwise share one work.
    """
    global _DATA_FOLDER  # noqa: PLW0603  # the tests read the folder back through the helper below
    _DATA_FOLDER = tmp_path_factory.mktemp("data")
    try:
        from teachers_teammate import composition  # noqa: PLC0415
    except ImportError:  # targets that build their stores themselves, without the composition root
        return
    monkeypatch.setattr(composition, "resolve_data_folder", lambda name: _DATA_FOLDER / name)
    config_root = tmp_path_factory.mktemp("config")
    monkeypatch.setattr(composition, "resolve_config_root", lambda: config_root)


def teacher_work_store() -> TeacherWorkStore:
    """Return the teacher's work as the app stores it in this test."""
    from teachers_teammate.infrastructure.teacher_work_store import (  # noqa: PLC0415
        TeacherWorkStore,
    )

    assert _DATA_FOLDER is not None  # the autouse fixture above always sets it
    return TeacherWorkStore(_DATA_FOLDER / "work")


@pytest.fixture(autouse=True)
def _add_on_folder_in_tmp(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Point the add-on packages folder at an empty temporary one and restore ``sys.path``.

    The entry points put that folder on ``sys.path`` and clean up retired add-ons in it; a test
    must never see or touch the real one, nor leave the path changed for the next test.
    """
    try:
        from teachers_teammate.infrastructure import addon_folder  # noqa: PLC0415
    except ImportError:  # pure-unit targets without the package
        return
    folder = tmp_path_factory.mktemp("addon_root")
    monkeypatch.setattr(addon_folder, "app_data_folder", lambda: folder)
    monkeypatch.setattr(sys, "path", list(sys.path))


@pytest.fixture(autouse=True)
def _never_block_system_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test must never really keep the computer awake (nor start ``caffeinate`` & co).

    The application service asks ``power.default_keep_awake()`` when it is built; a test that
    cares about the hold builds its services with ``keep_awake=`` — ``None`` says there is no way.
    """
    try:
        from teachers_teammate.infrastructure import power  # noqa: PLC0415
    except ImportError:  # pure-unit targets without the package
        return
    monkeypatch.setattr(power, "default_keep_awake", lambda **_: None)


@pytest.fixture(autouse=True)
def _no_setup_offer_after_update(monkeypatch: pytest.MonkeyPatch) -> None:
    """A window that reads a saved setup does not offer the Setup Assistant for a new version.

    The offer opens a modal dialog; a test that wants it patches ``_remember_version`` back.
    """
    try:
        from teachers_teammate.gui import _settings_file  # noqa: PLC0415
    except ImportError:  # pure-unit targets without PySide6
        return
    monkeypatch.setattr(_settings_file.SettingsFile, "_remember_version", lambda self: False)


@pytest.fixture(autouse=True)
def credential_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MutableMapping[str, str]:
    """Keep API keys off the real machine: no system keychain, a key file of the test's own.

    Returns the key file as a mapping, so a test can read what was saved or plant a key as if an
    earlier session had saved it.  The app reads and writes the real file, whose mode a test can
    therefore check.
    """
    try:
        from teachers_teammate.infrastructure import credential_store  # noqa: PLC0415
    except ImportError:  # pure-unit targets without PySide6
        return {}

    path = tmp_path / "config" / credential_store.KEY_FILE_NAME
    monkeypatch.setattr(credential_store, "key_file", lambda: path)
    monkeypatch.setattr(credential_store, "_keyring", lambda: None)
    return KeyFile(path)


@pytest.fixture(autouse=True)
def _no_real_window_store_for_the_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the command line off the developer's own window store, where an old key may be."""
    try:
        from teachers_teammate import cli_composition  # noqa: PLC0415
    except ImportError:  # targets without the CLI library
        return
    monkeypatch.setattr(cli_composition, "old_key_store", MemorySettings)


@pytest.fixture
def legacy_keys() -> MemorySettings:
    """The window store an earlier version kept API keys in, for a test of the move."""
    return MemorySettings()


# ── The theme ──────────────────────────────────────────────────────────────


@pytest.fixture
def dark_theme(qapp) -> Iterator[None]:
    """Give the session the theme the app runs with, and take it away again."""
    from teachers_teammate.gui import _theme  # noqa: PLC0415

    before = qapp.styleSheet()
    _theme.apply_theme(qapp)
    yield
    qapp.setStyleSheet(before)


# ── Property tests ─────────────────────────────────────────────────────────


def register_property_profile() -> None:
    """Make every property test draw the same examples in every run.

    A failing property names the example that failed it, and the same example comes back: the
    runs are not randomized, so no example database is kept.
    """
    settings.register_profile("teachers_teammate", derandomize=True, database=None)
    settings.load_profile("teachers_teammate")


# ── Pytest markers ─────────────────────────────────────────────────────────


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "needs_ollama: requires a running Ollama instance")
    config.addinivalue_line(
        "markers",
        "needs_reader_models: runs the built-in reader's real model files (Bazel fetches them)",
    )
    config.addinivalue_line(
        "markers",
        "needs_page_models: runs the page models' real model files (Bazel fetches them)",
    )
    config.addinivalue_line("markers", "gui: exercises PySide6 widgets/event loop")
    config.addinivalue_line(
        "markers", "platform: covers code that differs per operating system; runs on all three"
    )
    config.addinivalue_line(
        "markers", "criterion: links the test to a Criterion of docs/requirements/use_cases.trlc"
    )
    config.addinivalue_line(
        "markers",
        "use_case: links the test to a UseCase of docs/requirements/evaluation_tools.trlc",
    )
    config.addinivalue_line(
        "markers", "rule: links the test to a Rule of docs/requirements/rules.trlc"
    )
    config.addinivalue_line(
        "markers",
        "real_update_check: keeps the window's own update check; its release feed is a stand-in",
    )
    register_property_profile()


PLATFORM_TEST_FILES = frozenset(
    {
        "test_addon_folder.py",
        "test_addon_imports.py",
        "test_addon_pip.py",
        "test_addon_staging.py",
        "test_diagnostics.py",
        "test_frozen_entry.py",
        "test_frozen_modes.py",
        "test_gpu_detector.py",
        "test_gui_bootstrap.py",
        "test_gui_ollama_status_line.py",
        "test_language.py",
        "test_ollama_address.py",
        "test_ollama_discovery.py",
        "test_ollama_install.py",
        "test_ollama_server_service.py",
        "test_ollama_server_client.py",
        "test_ollama_client.py",
        "test_ollama_host.py",
        "test_ollama_request.py",
        "test_ollama_stream.py",
        "test_power.py",
        "test_recommendation_service.py",
        "test_state_repository.py",
        "test_storage_policy.py",
        "test_subprocess_env.py",
    }
)
"""The test files of the code that differs per operating system (paths, processes, Ollama, locale).
`tests.yml` runs these on Windows and macOS, so they stay portable."""


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Mark the platform tests; skip the tests that read Bazel's runfiles outside Bazel."""
    in_bazel = bool(os.environ.get("TEST_SRCDIR"))
    reason = pytest.mark.skip(reason="reads the Bazel runfiles: run it with `bazel test`")
    for item in items:
        if item.path.name in PLATFORM_TEST_FILES:
            item.add_marker(pytest.mark.platform)
        if not in_bazel and "needs_bazel" in item.keywords:
            item.add_marker(reason)


READER_MODEL_ENV = {
    "PPOCR_SMALL_DET_ONNX": ("ppocr-small-det", "inference.onnx"),
    "PPOCR_SMALL_DET_YML": ("ppocr-small-det", "inference.yml"),
    "PPOCR_SMALL_REC_ONNX": ("ppocr-small-rec", "inference.onnx"),
    "PPOCR_SMALL_REC_YML": ("ppocr-small-rec", "inference.yml"),
}
"""Environment variables (set by the Bazel target) naming the pinned model files."""


FETCHED_MODELS_ENV = "TEACHERS_TEAMMATE_TEST_MODELS"
"""A folder ``tools/build/fetch_models.py`` filled: the model files of a run without Bazel."""


def _model_files(env_map: dict[str, tuple[str, str]]) -> dict[str, Path]:
    """Return the pinned model files of *env_map* by variable name; empty unless all are there.

    They come from the folder :data:`FETCHED_MODELS_ENV` names, else from Bazel's runfiles.
    """
    fetched = os.environ.get(FETCHED_MODELS_ENV)
    runfiles = os.environ.get("TEST_SRCDIR")
    found: dict[str, Path] = {}
    for variable, (key, name) in env_map.items():
        if fetched:
            path = _fetched_file(Path(fetched).resolve(), key, name)
        elif runfiles and os.environ.get(variable):
            path = Path(runfiles) / os.environ[variable]
        else:
            return {}
        if not path.is_file():
            return {}
        found[variable] = path
    return found


def _fetched_file(folder: Path, key: str, name: str) -> Path:
    """Return where the store in *folder* holds the file *name* of the model *key*."""
    from teachers_teammate.domain.local_models import PAGE_MODELS, READER_MODELS  # noqa: PLC0415
    from teachers_teammate.infrastructure.model_files import ModelStore  # noqa: PLC0415

    model = next(model for model in (*READER_MODELS, *PAGE_MODELS) if model.key == key)
    return ModelStore(folder).folder(model) / name


def _reader_model_files() -> dict[str, Path]:
    """Return the built-in reader's model files; empty if not available."""
    return _model_files(READER_MODEL_ENV)


skip_no_reader_models = pytest.mark.skipif(
    not _reader_model_files(),
    reason="the built-in reader's model files are not fetched",
)

PAGE_MODEL_ENV = {
    "DOC_ORI_ONNX": ("doc-ori", "inference.onnx"),
    "DOC_ORI_YML": ("doc-ori", "inference.yml"),
    "UVDOC_ONNX": ("uvdoc", "inference.onnx"),
    "UVDOC_YML": ("uvdoc", "inference.yml"),
}
"""Environment variables (set by the Bazel target) naming the page models' pinned files."""


def _page_model_files() -> dict[str, Path]:
    """Return the page models' files; empty if not available."""
    return _model_files(PAGE_MODEL_ENV)


skip_no_page_models = pytest.mark.skipif(
    not _page_model_files(),
    reason="the page models' files are not fetched",
)


def page_models_store(tmp_path: Path):
    """Return a :class:`ModelStore` under *tmp_path* holding the pinned page models.

    Like :func:`reader_store`: the files Bazel fetched are linked into the store's layout.  Only
    for tests marked ``skip_no_page_models``.
    """
    from teachers_teammate.domain.local_models import PAGE_MODELS  # noqa: PLC0415
    from teachers_teammate.infrastructure.model_files import ModelStore  # noqa: PLC0415

    store = ModelStore(tmp_path / "page_models")
    _link_models(store, PAGE_MODELS, PAGE_MODEL_ENV, _page_model_files())
    return store


def fake_page_models_store(tmp_path: Path, *, installed: bool = True):
    """Return a :class:`ModelStore` that looks like it holds the page models (empty files).

    The files have the pinned sizes but no content, so ``is_installed`` is true and nothing can
    run: for tests of identity and settings.  With ``installed=False`` the store is empty.
    """
    import json  # noqa: PLC0415

    from teachers_teammate.domain.local_models import PAGE_MODELS  # noqa: PLC0415
    from teachers_teammate.infrastructure.model_files import ModelStore  # noqa: PLC0415

    store = ModelStore(tmp_path / "fake_page_models")
    if not installed:
        return store
    for model in PAGE_MODELS:
        folder = store.folder(model)
        folder.mkdir(parents=True)
        for file in model.files:
            with (folder / file.name).open("wb") as handle:
                handle.truncate(file.size)
        (folder / ".verified").write_text(json.dumps({}), encoding="utf-8")
    return store


def _link_models(
    store, models, env_map: dict[str, tuple[str, str]], files: dict[str, Path]
) -> None:
    """Link (or copy) the fetched *files* into *store*'s layout for *models*.

    *env_map* names the file each model needs: variable name → (model key, file name).
    """
    import json  # noqa: PLC0415

    for model in models:
        folder = store.folder(model)
        folder.mkdir(parents=True, exist_ok=True)
        for var, (key, name) in env_map.items():
            if key != model.key:
                continue
            try:
                (folder / name).symlink_to(files[var])
            except OSError:
                shutil.copy(files[var], folder / name)
        (folder / ".verified").write_text(json.dumps({}), encoding="utf-8")


def reader_store(tmp_path: Path):
    """Return a :class:`ModelStore` under *tmp_path* holding the pinned reader models.

    The files Bazel fetched are linked (copied where links are not possible) into the store's
    layout, so the real reader runs on the real models.  Only for tests marked
    ``skip_no_reader_models``.
    """
    from teachers_teammate.domain.local_models import READER_MODELS  # noqa: PLC0415
    from teachers_teammate.infrastructure.model_files import ModelStore  # noqa: PLC0415

    store = ModelStore(tmp_path / "models")
    _link_models(store, READER_MODELS, READER_MODEL_ENV, _reader_model_files())
    return store


NAME_MODEL_ENV = {
    "xx_ent_wiki_sm": "SPACY_XX_ENT_WIKI_SM",
    "de_core_news_sm": "SPACY_DE_CORE_NEWS_SM",
    "en_core_web_sm": "SPACY_EN_CORE_WEB_SM",
    "nl_core_news_sm": "SPACY_NL_CORE_NEWS_SM",
    "pt_core_news_sm": "SPACY_PT_CORE_NEWS_SM",
}
"""Environment variables (set by the Bazel target) naming the name models' wheels."""


def _name_model_wheels() -> dict[str, Path]:
    """Return the wheel of each name model the target handed in; those it did not are left out."""
    runfiles = os.environ.get("TEST_SRCDIR")
    found: dict[str, Path] = {}
    for key, variable in NAME_MODEL_ENV.items():
        handed = os.environ.get(variable, "")
        if not handed or not runfiles:
            continue
        path = Path(runfiles) / handed
        if path.is_file():
            found[key] = path
    return found


def name_models_store(tmp_path: Path, models: Iterable[str] | None = None):
    """Return a :class:`ModelStore` under *tmp_path* holding the name models' real files.

    The wheel each model ships in is checked against the pin and unpacked the way a download
    unpacks it: only the members under its ``archive_root``, and the marker last.  *models* picks
    the ones to unpack; the default is every model the target handed in.  Only for tests whose
    target names the wheels.
    """
    from teachers_teammate.domain.name_models import NAME_MODELS  # noqa: PLC0415
    from teachers_teammate.infrastructure.model_files import ModelStore  # noqa: PLC0415

    store = ModelStore(tmp_path / "models")
    wheels = _name_model_wheels()
    for key, wheel in wheels.items():
        if models is not None and key not in models:
            continue
        _unpack_name_model(store, NAME_MODELS[key], wheel)
    return store


def _unpack_name_model(store, model, wheel: Path) -> None:
    """Unpack *wheel* into the store as *model*, checking the digest the domain pins."""
    import hashlib  # noqa: PLC0415
    import zipfile  # noqa: PLC0415

    from teachers_teammate.domain.local_models import MODEL_MARKER  # noqa: PLC0415

    data = wheel.read_bytes()
    (file,) = model.files
    digest = hashlib.sha256(data).hexdigest()
    if digest != file.sha256:
        raise AssertionError(f"{wheel} is not the pinned wheel of {model.key}: {digest}")
    folder = store.folder(model)
    prefix = f"{model.archive_root}/"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in archive.namelist():
            if not member.startswith(prefix) or member.endswith("/"):
                continue
            target = folder / member[len(prefix) :]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))
    (folder / MODEL_MARKER).write_text(model.revision, encoding="utf-8")


def models_store(tmp_path: Path):
    """Return a :class:`ModelStore` holding the reader's and the page models' real files.

    One store, because the app reads both from ``TEACHERS_TEAMMATE_MODELS_DIR``: a test that
    runs the app as it is built (``tests/e2e/walkthrough.py``) points that variable at
    ``store.root()``.  A set Bazel fetched no files for is left out, which is what the callers skip on.
    """
    from teachers_teammate.domain.local_models import PAGE_MODELS, READER_MODELS  # noqa: PLC0415
    from teachers_teammate.infrastructure.model_files import ModelStore  # noqa: PLC0415

    store = ModelStore(tmp_path / "models")
    reader_files = _reader_model_files()
    page_files = _page_model_files()
    if reader_files:
        _link_models(store, READER_MODELS, READER_MODEL_ENV, reader_files)
    if page_files:
        _link_models(store, PAGE_MODELS, PAGE_MODEL_ENV, page_files)
    name_models_store(tmp_path)
    return store


def fake_reader_store(tmp_path: Path, *, installed: bool = True):
    """Return a :class:`ModelStore` under *tmp_path* that looks like it holds the reader models.

    The files have the pinned sizes but no content (sparse), so ``is_installed`` is true and
    nothing can run: for tests of requirement checks and settings, which never read a page.
    With ``installed=False`` the store is empty.
    """
    import json  # noqa: PLC0415

    from teachers_teammate.domain.local_models import READER_MODELS  # noqa: PLC0415
    from teachers_teammate.infrastructure.model_files import ModelStore  # noqa: PLC0415

    store = ModelStore(tmp_path / "fake_models")
    if not installed:
        return store
    for model in READER_MODELS:
        folder = store.folder(model)
        folder.mkdir(parents=True)
        for file in model.files:
            with (folder / file.name).open("wb") as handle:
                handle.truncate(file.size)
        (folder / ".verified").write_text(json.dumps({}), encoding="utf-8")
    return store


def fake_bundle(folder: Path, models) -> Path:
    """Write *models* into *folder* the way the build's fetch script does (sparse, no content).

    The files have the pinned sizes but no content, so ``is_installed`` is true and nothing can
    run: for tests of what the app carries itself.  Returns *folder*, for ``bundled_root``.
    """
    import json  # noqa: PLC0415

    for model in models:
        target = folder / model.repo.split("/")[-1] / model.revision
        target.mkdir(parents=True, exist_ok=True)
        for file in model.files:
            with (target / file.name).open("wb") as handle:
                handle.truncate(file.size)
        (target / ".verified").write_text(json.dumps({}), encoding="utf-8")
        if model.archive_root:
            (target / "meta.json").write_text("{}", encoding="utf-8")
    return folder


# ── Process state ──────────────────────────────────────────────────────────


@pytest.fixture
def process_logging_untouched(monkeypatch: pytest.MonkeyPatch):
    """Let a test start the app's logging and leave the process as it was.

    The handlers it added, its hooks and its crash log go; ``faulthandler`` is replaced by a mock
    (yielded), so the one pytest enabled stays as it is.
    """
    from teachers_teammate.infrastructure import logging_setup  # noqa: PLC0415

    root = logging.getLogger()
    handlers_before = list(root.handlers)
    level_before = root.level
    package_before = logging.getLogger("teachers_teammate").level
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)
    enable = MagicMock()
    monkeypatch.setattr(faulthandler, "enable", enable)
    logging_setup._installed = logging_setup._Installed()
    yield enable
    installed = logging_setup._installed
    if installed.crash_file is not None:
        installed.crash_file.close()
    for handler in list(root.handlers):
        if handler not in handlers_before:
            handler.close()
            root.removeHandler(handler)
    root.setLevel(level_before)
    logging.getLogger("teachers_teammate").setLevel(package_before)
    logging_setup._installed = logging_setup._Installed()
