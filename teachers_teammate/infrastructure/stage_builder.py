"""Stage construction for the OCR pipeline.

Separates the responsibility of building individual pipeline stages
from the orchestration logic in :mod:`infrastructure.pipeline`.

:class:`PipelineComponentFactory` holds the constructor callables used
to build each stage, each typed by a :class:`~typing.Protocol` whose parameters are
keyword-only.  Swap any callable to inject a test double or alternative implementation.

:class:`StageBuilder` applies a :class:`PipelineComponentFactory` to a
:class:`~teachers_teammate.config.Config` to produce concrete service
instances.  It is instantiated by :class:`~infrastructure.pipeline.OCRPipeline`
and can also be used in tests to verify stage wiring without running a
full pipeline.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

    from ..application.ports import PageReader
    from ..domain.engine_specs import ReadSpec
    from ..domain.page_preparation import PreparedPage
    from .ocr_formats import OcrOutputPostprocessor

from ..application.engines import (
    EngineSinks,
    PagePorts,
    ScanPlaces,
    SpeedSampler,
    TextEngines,
    reading_refusal,
)
from ..config import Config
from ..domain.anonymization import AnonymizerConfig, resolve_anonymizer_config
from ..domain.context_budget import RunWindows
from ..domain.data_location import ENGINE_PPOCR
from ..domain.hardware_profile import HardwareDetection
from ..domain.local_models import READER_MODELS
from ..domain.ollama_address import ServerLocator
from ..exceptions import ProviderNotAvailableError
from ..interfaces import (
    Anonymizer,
    DocumentCreator,
    OCRProcessor,
    Reporter,
)
from ..messages import message_of, personal_info_setup_failed
from ..run_rules import resolve_run_windows
from ..texts.addons import anonymizer_notice
from ..texts.dialogs import cli_warning
from ..texts.run import personal_info_not_removed
from .docx_builder import DocxDocumentCreator
from .llm_factory import build_llm
from .model_connections import ModelConnections
from .ocr_processor import OllamaOCRProcessor
from .ollama_client import OllamaClient
from .onnx.store import ModelStore
from .ppocr.engine import PpOcrProcessor
from .preprocessing.recipes import RecipePreparer
from .reporting import StdoutReporter
from .spacy_models import installed_spacy_models
from .system_locale import system_language
from .workflow.preprocess_service import PreprocessService

# ── Default constructors ───────────────────────────────────────────────────


def default_build_page_preparer(
    *, tmp_dir: Path, save_steps: bool, store: ModelStore
) -> RecipePreparer:
    """Build the preparer a run and the preview hand each page to; one pipeline per recipe.

    *store* is where the page models of the automatic preparation are, loaded once per recipe.
    """
    return RecipePreparer(store=store, tmp_dir=tmp_dir, save_steps=save_steps)


def _default_build_ppocr_ocr(
    *, store: ModelStore, stop_event: threading.Event | None
) -> OCRProcessor:
    return PpOcrProcessor(store, stop_event=stop_event)


def _default_build_ollama_ocr(
    *, model: str, client: OllamaClient, timeout: int, temperature: float
) -> OCRProcessor:
    return OllamaOCRProcessor(
        model_name=model, client=client, timeout=timeout, temperature=temperature
    )


def _default_build_llm(*, provider: str, model: str, temperature: float) -> BaseChatModel:
    # Without the app's keys (a test, a tool): the model is built with none.
    return build_llm(provider, model, temperature=temperature, api_key="")


@dataclass(frozen=True)
class LlmBuilderWithKeys:
    """Builds the chat model of a provider with the key the app holds for it.

    The key comes in as ``key_for``, so this layer knows nothing of where keys are kept; the
    composition root hands over the one place they are.
    """

    key_for: Callable[[str], str | None]

    def __call__(self, *, provider: str, model: str, temperature: float) -> BaseChatModel:
        """Return the chat model of *provider*, built with the key it is given."""
        return build_llm(
            provider,
            model,
            temperature=temperature,
            api_key=self.key_for(provider) or "",
        )


def _default_build_doc_creator(*, fmt: str, labels_language: str = "") -> DocumentCreator:
    return DocxDocumentCreator(fmt=fmt, labels_language=labels_language)


def _default_build_anonymizer(*, language: str, config: AnonymizerConfig) -> Anonymizer:
    """Fail: the application layer gives a run the builder that owns the spaCy models."""
    del language, config
    raise NotImplementedError


def _default_check_ocr_model(*, client: OllamaClient, model: str, reporter: Reporter) -> None:
    """Ask *client* whether *model* is there; raise when it is not."""
    client.check_model(model, reporter)


def _default_build_ocr_postprocessor() -> OcrOutputPostprocessor:
    from .ocr_formats import OcrOutputPostprocessor  # noqa: PLC0415

    return OcrOutputPostprocessor()


# ── Factory ────────────────────────────────────────────────────────────────


class PagePreparerBuilder(Protocol):
    """Builds the preparation a page gets before it is read."""

    def __call__(self, *, tmp_dir: Path, save_steps: bool, store: ModelStore) -> RecipePreparer:
        """Return the preparer of a run's pages."""
        ...


class ReaderBuilder(Protocol):
    """Builds the built-in reader."""

    def __call__(self, *, store: ModelStore, stop_event: threading.Event | None) -> OCRProcessor:
        """Return the reader that reads pages with *store*'s models."""
        ...


class OllamaOcrBuilder(Protocol):
    """Builds the OCR processor that reads pages with an Ollama vision model."""

    def __call__(
        self, *, model: str, client: OllamaClient, timeout: int, temperature: float
    ) -> OCRProcessor:
        """Return the processor for *model* on *client*."""
        ...


class LlmBuilder(Protocol):
    """Builds the chat model of an online provider.

    No address: an online service has its own, and the one provider that needs the teacher's
    address is reached through the server's port, never here.
    """

    def __call__(self, *, provider: str, model: str, temperature: float) -> BaseChatModel:
        """Return the chat model of *provider*."""
        ...


class DocCreatorBuilder(Protocol):
    """Builds the Word document writer."""

    def __call__(self, *, fmt: str, labels_language: str = "") -> DocumentCreator:
        """Return the writer for *fmt*."""
        ...


class AnonymizerBuilder(Protocol):
    """Builds the anonymizer of a language."""

    def __call__(self, *, language: str, config: AnonymizerConfig) -> Anonymizer:
        """Return the anonymizer for *language*."""
        ...


class OcrPostprocessorBuilder(Protocol):
    """Builds the notation detector applied to every page of OCR output."""

    def __call__(self) -> OcrOutputPostprocessor:
        """Return the postprocessor."""
        ...


class OcrModelCheck(Protocol):
    """Asks the Ollama server whether the model a run reads pages with is there."""

    def __call__(self, *, client: OllamaClient, model: str, reporter: Reporter) -> None:
        """Raise when *model* is not on the server *client* asks."""
        ...


@dataclass(frozen=True)
class PipelineComponentFactory:
    """Callable set for pipeline stage construction.

    Every field is a constructor callable with a fixed signature, and every parameter of it is
    keyword-only, so two values of the same type cannot be swapped unnoticed.  Swap any callable
    in tests or adapters to inject alternative implementations without subclassing.
    """

    build_page_preparer: PagePreparerBuilder = default_build_page_preparer
    build_ppocr_ocr: ReaderBuilder = _default_build_ppocr_ocr
    build_ollama_ocr: OllamaOcrBuilder = _default_build_ollama_ocr
    build_llm: LlmBuilder = _default_build_llm
    build_doc_creator: DocCreatorBuilder = _default_build_doc_creator
    build_anonymizer: AnonymizerBuilder = _default_build_anonymizer
    build_ocr_postprocessor: OcrPostprocessorBuilder = _default_build_ocr_postprocessor
    #: The check a run makes before it reads pages with Ollama: is the server there, and is the
    #: model?  A seam, so a test can answer without a server.
    check_ocr_model: OcrModelCheck = _default_check_ocr_model


# ── Builder ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class StageBuilder:
    """Builds concrete pipeline stage instances from a Config and a factory.

    Separates stage-construction logic from pipeline orchestration so that
    each stage can be built and tested independently.
    """

    config: Config
    factory: PipelineComponentFactory
    #: Where the built-in reader's model files are looked for.  The application layer passes
    #: the store its readiness check uses, so a run reads the folder that was checked.
    model_store: ModelStore
    reporter: Reporter = field(default_factory=StdoutReporter)
    #: The hardware of the computer that runs Ollama, resolved by the application layer.  Only
    #: needed to size the context window of the local models; ``None`` means "not known" and
    #: keeps the base window.
    hardware: HardwareDetection | None = None
    #: Says whose computer the Ollama address is.  A run hands over the one the rest of the app
    #: classifies with, so the number of tries and the privacy badge cannot disagree.
    locate: ServerLocator = field(kw_only=True)

    def build_connections(self, ollama_client: OllamaClient) -> ModelConnections:
        """Return the connections to this run's models, for the text engines to open.

        One place decides how a request is sent — the server's own API for a local model, its
        LangChain model for an online provider — so a proofreading request and a content review
        on the same provider go the same way.  *ollama_client* is the run's client, built by
        composition; opening a connection contacts no server.
        """
        return ModelConnections(
            timeout=float(self.config.ocr_timeout),
            ollama_client=ollama_client,
            build_llm=self.factory.build_llm,
        )

    def resolved_windows(self) -> RunWindows:
        """Return the context windows of this run (see :func:`~teachers_teammate.run_rules.resolve_run_windows`)."""
        return resolve_run_windows(self.config, self.hardware)

    def build_page_preparer(self, tmp_dir: Path) -> RecipePreparer:
        """Return the preparation of this run's pages, writing into *tmp_dir*."""
        return self.factory.build_page_preparer(
            tmp_dir=tmp_dir, save_steps=self.config.debug, store=self.model_store
        )

    def build_preprocessor_service(
        self, output_dir: Path, *, prepare: Callable[[Path], PreparedPage]
    ) -> PreprocessService:
        """Build the input-loading service; *prepare* prepares each page image it loads."""
        from .input_provider_factory import InputOptions, get_input_provider  # noqa: PLC0415

        options = InputOptions.from_ocr(self.config.ocr)
        return PreprocessService(
            tmp_dir=output_dir,
            prepare=prepare,
            provider_factory=lambda suffix, tmp_dir: get_input_provider(
                suffix, tmp_dir=tmp_dir, options=options
            ),
        )

    def build_reader(
        self,
        spec: ReadSpec,
        *,
        ollama_client: OllamaClient,
        stop_event: threading.Event | None = None,
    ) -> OCRProcessor:
        """Return the reader of *spec*'s engine: the built-in reader, or an Ollama vision model.

        *ollama_client* is the run's client, which the Ollama engine reads with.  The privacy
        rule is the engines' to meet (:meth:`TextEngines.reader`), before this is asked.
        """
        if spec.engine == ENGINE_PPOCR:
            return self.factory.build_ppocr_ocr(store=self.model_store, stop_event=stop_event)
        return self.factory.build_ollama_ocr(
            model=spec.model,
            client=ollama_client,
            timeout=spec.timeout,
            temperature=spec.temperature,
        )

    def reading_refusal(self, spec: ReadSpec) -> str:
        """Return why reading pages with *spec* is refused, ``""`` when allowed or not reading."""
        return reading_refusal(
            spec.engine,
            spec.model,
            locate=self.locate,
            ollama_url=self.config.ollama_url,
            recognition=self.config.recognition_enabled,
        )

    def build_text_engines(
        self,
        ollama_client: OllamaClient,
        *,
        online: Callable[[str, str], bool],
        tmp_dir: Path | None,
        stop_event: threading.Event | None = None,
        names: Anonymizer | None = None,
        sampler: SpeedSampler | None = None,
        page_reader: PageReader | None = None,
    ) -> TextEngines:
        """Return the text engines of this run or comparison, over *ollama_client*.

        The one place the engines are put together, so a run, a comparison and a test get the
        same connections, windows, ports and sinks.  *online* is Privacy's answer to whether a
        request leaves this computer.  *tmp_dir* is where prepared pages go; ``None`` builds
        engines that read no pages (a comparison).  *page_reader* stands in for the engine's
        reader (a test's).
        """
        pages = None
        if tmp_dir is not None:
            pages = PagePorts(
                preparer=self.build_page_preparer(tmp_dir),
                reader_for=lambda spec: (
                    page_reader
                    or self.build_reader(spec, ollama_client=ollama_client, stop_event=stop_event)
                ),
                refusal=self.reading_refusal,
                stop_event=stop_event,
            )
        return TextEngines(
            connections=self.build_connections(ollama_client),
            online=online,
            notation=self.build_ocr_postprocessor(),
            windows=self.resolved_windows(),
            sinks=EngineSinks(reporter=self.reporter, sampler=sampler),
            pages=pages,
            names=names,
        )

    def build_scan_places(self, stop_event: threading.Event | None = None) -> ScanPlaces | None:
        """Build what keeps the places of a scan's lines, or ``None`` when the run keeps none.

        Off with the setting, or when no page is read.  With the built-in reader its own lines
        are used; another reader is joined by the built-in one, which reads each page alongside —
        and when its models are not there nothing is read: no mark, no message, no download.
        """
        cfg = self.config
        if not (cfg.scan_marks and cfg.recognition_enabled):
            return None
        if cfg.ocr.engine == ENGINE_PPOCR:
            return ScanPlaces(None, stop_event)
        if self.model_store.missing(READER_MODELS):
            return None
        reader = self.factory.build_ppocr_ocr(store=self.model_store, stop_event=stop_event)
        return ScanPlaces(reader, stop_event)

    def build_anonymizer_for_run(self) -> Anonymizer | None:
        """Return the anonymizer of this run, or ``None`` when nothing is removed.

        Anonymization does not depend on proofreading: with "Remove personal info" ticked the
        anonymizer is built even when nothing is sent anywhere, so the run can fill the
        session cache and the anonymized text file has something to write.  A missing add-on
        ends a run that sends text, and only costs the preview cache of one that sends none.
        """
        cfg = self.config
        if not cfg.anonymization_enabled:
            return None
        try:
            return self.build_anonymizer()
        except ProviderNotAvailableError as exc:
            if cfg.correction_enabled:
                raise  # text would be sent unprotected: the run must not start
            # Nothing is sent anywhere, so the missing add-on only costs the preview cache.
            self.reporter.warn(cli_warning(personal_info_not_removed(exc)))
            return None

    def build_anonymizer(self) -> Anonymizer:
        """Return the anonymizer of this config's language and settings.

        The one place the settings are resolved into the models and patterns an anonymizer
        loads, so a run, a comparison and a text export all hide the same names.
        """
        cfg = self.config
        try:
            anon_config, notice = resolve_anonymizer_config(
                cfg.anonymizer_config,
                document_language=cfg.language,
                system_language=system_language(),
                installed_models=installed_spacy_models(),
            )
            if notice is not None:
                self.reporter.warn(anonymizer_notice(notice))
            return self.factory.build_anonymizer(language=cfg.language, config=anon_config)
        except (ImportError, OSError) as exc:
            raise ProviderNotAvailableError(personal_info_setup_failed(message_of(exc))) from exc

    def build_text_anonymizer(self, shared: Anonymizer | None = None) -> Anonymizer | None:
        """Return the anonymizer for anonymized text files, or ``None`` when they are off.

        Reuses *shared* (the anonymizer that protects the LLM stages) when there is one.
        """
        if not self.config.text_anonymized_enabled:
            return None
        return shared or self.build_anonymizer()

    def build_ocr_postprocessor(self) -> OcrOutputPostprocessor:
        """Build the notation detector/parser applied to every page of OCR output."""
        return self.factory.build_ocr_postprocessor()

    def build_doc_creator(self) -> DocumentCreator | None:
        if not self.config.docx_enabled:
            return None
        cfg = self.config
        return self.factory.build_doc_creator(
            fmt=cfg.docx_format, labels_language=cfg.explanation_language or cfg.language
        )
