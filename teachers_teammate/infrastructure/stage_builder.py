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

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

    from ..application.ports import InstalledModelFiles, PageReader
    from ..domain.engine_specs import ReadSpec
    from ..domain.page_preparation import PreparedPage
    from ..domain.request_figures import RequestFigures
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
from ..domain.hardware_profile import HardwareDetection
from ..domain.local_models import READER_MODELS
from ..domain.ocr_engines import ENGINE_OLLAMA, ENGINE_PPOCR, engine_info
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
from .ppocr.detect import DetectorSettings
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
    *,
    store: InstalledModelFiles,
    stop_event: threading.Event | None,
    settings: DetectorSettings | None = None,
) -> OCRProcessor:
    return PpOcrProcessor(store, stop_event=stop_event, settings=settings)


def _default_build_ollama_ocr(
    *,
    model: str,
    client: OllamaClient,
    timeout: int,
    temperature: float,
    deadline: float | None = None,
    options: Mapping[str, float | int] | None = None,
    prompt: str = "",
) -> OCRProcessor:
    return OllamaOCRProcessor(
        model_name=model,
        client=client,
        timeout=timeout,
        temperature=temperature,
        total_timeout=deadline,
        options=options,
        prompt=prompt,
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

    def __call__(
        self,
        *,
        store: InstalledModelFiles,
        stop_event: threading.Event | None,
        settings: DetectorSettings | None = None,
    ) -> OCRProcessor:
        """Return the reader that reads pages with *store*'s models.

        *settings* is the detector's numbers; ``None`` takes the app's own.
        """
        ...


class OllamaOcrBuilder(Protocol):
    """Builds the OCR processor that reads pages with an Ollama vision model."""

    def __call__(
        self,
        *,
        model: str,
        client: OllamaClient,
        timeout: int,
        temperature: float,
        deadline: float | None = None,
        options: Mapping[str, float | int] | None = None,
        prompt: str = "",
    ) -> OCRProcessor:
        """Return the processor for *model* on *client*.

        *deadline* bounds a whole answer; ``None`` (a run) lets the model take its time after
        the first token.  *options* and *prompt* are the request's besides the app's own
        (``None`` and ``""`` send exactly what a run sends).
        """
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

    def build_readers(
        self,
        client: OllamaClient,
        *,
        store: InstalledModelFiles,
        stop_event: threading.Event | None = None,
        settings: DetectorSettings | None = None,
        options: Mapping[str, float | int] | None = None,
        page_reader: PageReader | None = None,
    ) -> dict[str, Callable[[ReadSpec], PageReader]]:
        """Return the reader of each engine, by engine id: where an id meets its adapter.

        The one place the engines of a run are put together, so a run, a comparison, a test and a
        tool that measures them read pages the same way.  An engine that reads with one of these
        adapters adds no entry; a new adapter adds its own, next to the module that builds it.  The
        privacy rule is the engines' to meet (:meth:`TextEngines.reader`), before one of these is
        called.

        Args:
            client: The client the Ollama engine reads with.
            store: Where the built-in reader's model files are.
            stop_event: The run's "Stop now": a page's reading gives up when it is set.
            settings: The built-in reader's detector; ``None`` reads with the app's own.
            options: The options a page's request carries besides the app's; ``None`` sends what
                a run sends.
            page_reader: Stands in for every engine's reader (a test's); ``None`` builds the
                app's.
        """
        readers: dict[str, Callable[[ReadSpec], PageReader]] = {
            # It loads its models per instance and reads every spec alike.
            ENGINE_PPOCR: _built_once(
                lambda _spec: self.build_ppocr_ocr(
                    store=store, stop_event=stop_event, settings=settings
                )
            ),
            ENGINE_OLLAMA: lambda spec: self.build_ollama_ocr(
                model=spec.model,
                client=client,
                timeout=spec.timeout,
                temperature=spec.temperature,
                deadline=spec.deadline,
                options=options,
                prompt=spec.prompt,
            ),
        }
        if page_reader is not None:
            return dict.fromkeys(readers, _standing_in(page_reader))
        return readers


def _built_once(build: Callable[[ReadSpec], PageReader]) -> Callable[[ReadSpec], PageReader]:
    """Return a builder that builds one reader and hands it to every spec."""
    built: list[PageReader] = []

    def reader(spec: ReadSpec) -> PageReader:
        if not built:
            built.append(build(spec))
        return built[0]

    return reader


def _standing_in(page_reader: PageReader) -> Callable[[ReadSpec], PageReader]:
    """Return a builder that answers every engine with *page_reader*: a test's reader."""

    def build(_spec: ReadSpec) -> PageReader:
        return page_reader

    return build


@dataclass(frozen=True)
class JobAdditions:
    """What one job adds to the engines its settings describe, besides the reporter.

    All five are optional and most jobs add none of them: a comparison adds nothing, a run adds
    its stop, its anonymizer and its sample sink, a test stands a reader in, and the speed test
    listens to what every request cost.  They travel as one value so the two builders that take
    them keep one parameter per concern instead of one per seam.
    """

    stop_event: threading.Event | None = None
    """The teacher's *stop now*, honoured by a page read, a request and a proofreading."""
    names: Anonymizer | None = None
    """Hides the names of what leaves the computer; ``None`` sends the text as it is."""
    sampler: SpeedSampler | None = None
    """Is told what one step of a run cost, so the estimates have samples of real runs."""
    page_reader: PageReader | None = None
    """Stands in for the engine's reader: a test's pages, read without a model."""
    figures: Callable[[RequestFigures], None] | None = None
    """Is told what every request cost, as the speed test asks."""


NOTHING_ADDED = JobAdditions()
"""What a job that adds nothing hands over: a comparison, or a tool that only measures."""


@dataclass(frozen=True)
class EngineBuild:
    """What building the text engines of one job takes, as the values they need.

    :class:`StageBuilder` reads it off a run's settings.  A caller that has no settings but knows
    what it measures — the speed test, which asks one model for one page and one paragraph —
    fills in the same value from what it has, so the engines of a job are the engines of a run.
    """

    factory: PipelineComponentFactory
    """Fills the readers, the preparation and the connection to an online provider."""
    model_store: ModelStore
    """Where the built-in reader's model files are."""
    reporter: Reporter
    """Where the engines' status lines and warnings go."""
    locate: ServerLocator
    """Says whose computer an Ollama address is: the privacy rule reads it before a page."""
    windows: RunWindows
    """The context windows the requests ask for and are checked against."""
    ollama_url: str
    """The server the requests go to."""
    timeout: float = 120.0
    """Seconds one request may wait for its first token."""
    save_steps: bool = False
    """Whether the preparation keeps what each step of a recipe made: a run's debug folder."""
    recognition: bool = True
    """Whether a page is read at all; with recognition off the privacy rule stands aside."""

    def text_engines(
        self,
        ollama_client: OllamaClient,
        *,
        online: Callable[[str, str], bool],
        tmp_dir: Path | None,
        added: JobAdditions = NOTHING_ADDED,
    ) -> TextEngines:
        """Return this job's text engines, over *ollama_client*.

        The one place the engines are put together, so a run, a comparison, the speed test and a
        test get the same connections, windows, ports and sinks.  *online* is Privacy's answer to
        whether a request leaves this computer.  *tmp_dir* is where prepared pages go; ``None``
        builds engines that read no pages (a comparison).  *added* is what this job adds to
        them: its stop, its anonymizer, its sampler, a stand-in reader and its figures.
        """
        pages = None
        if tmp_dir is not None:
            readers = self.build_readers(ollama_client, stop_event=added.stop_event)
            if added.page_reader is not None:
                readers = {engine: _standing_in(added.page_reader) for engine in readers}
            pages = PagePorts(
                preparer=self.build_page_preparer(tmp_dir),
                readers=readers,
                refusal=self.reading_refusal,
                stop_event=added.stop_event,
            )
        return TextEngines(
            connections=self.build_connections(ollama_client),
            online=online,
            notation=self.build_ocr_postprocessor(),
            windows=self.windows,
            sinks=EngineSinks(reporter=self.reporter, sampler=added.sampler, figures=added.figures),
            pages=pages,
            names=added.names,
        )

    def build_connections(self, ollama_client: OllamaClient) -> ModelConnections:
        """Return the connections to this job's models, for the text engines to open.

        One place decides how a request is sent — the server's own API for a local model, its
        LangChain model for an online provider — so a proofreading request and a content review
        on the same provider go the same way.  Opening a connection contacts no server.
        """
        return ModelConnections(
            timeout=self.timeout,
            ollama_client=ollama_client,
            build_llm=self.factory.build_llm,
        )

    def build_page_preparer(self, tmp_dir: Path) -> RecipePreparer:
        """Return the preparation of this job's pages, writing into *tmp_dir*."""
        return self.factory.build_page_preparer(
            tmp_dir=tmp_dir, save_steps=self.save_steps, store=self.model_store
        )

    def build_ocr_postprocessor(self) -> OcrOutputPostprocessor:
        """Return the notation detector/parser applied to every page of this job's output."""
        return self.factory.build_ocr_postprocessor()

    def build_readers(
        self,
        ollama_client: OllamaClient,
        *,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Callable[[ReadSpec], PageReader]]:
        """Return the reader of each engine, by engine id: where an id meets its adapter.

        The factory's own mapping (:meth:`PipelineComponentFactory.build_readers`), over the
        client of this job and the model store its readiness check looked at.
        """
        return self.factory.build_readers(
            ollama_client, store=self.model_store, stop_event=stop_event
        )

    def reading_refusal(self, spec: ReadSpec) -> str:
        """Return why reading pages with *spec* is refused, ``""`` when allowed or not reading."""
        return reading_refusal(
            spec.engine,
            spec.model,
            locate=self.locate,
            ollama_url=self.ollama_url,
            recognition=self.recognition,
        )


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

    def resolved_windows(self) -> RunWindows:
        """Return the context windows of this run (see :func:`~teachers_teammate.run_rules.resolve_run_windows`)."""
        return resolve_run_windows(self.config, self.hardware)

    def build_page_preparer(self, tmp_dir: Path) -> RecipePreparer:
        """Return the preparation of this run's pages, writing into *tmp_dir*."""
        return self.engines().build_page_preparer(tmp_dir)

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

    def engines(self) -> EngineBuild:
        """Return what this run's engines are built from, read off its settings."""
        return EngineBuild(
            factory=self.factory,
            model_store=self.model_store,
            reporter=self.reporter,
            locate=self.locate,
            windows=self.resolved_windows(),
            ollama_url=self.config.ollama_url,
            timeout=float(self.config.ocr_timeout),
            save_steps=self.config.debug,
            recognition=self.config.recognition_enabled,
        )

    def build_text_engines(
        self,
        ollama_client: OllamaClient,
        *,
        online: Callable[[str, str], bool],
        tmp_dir: Path | None,
        added: JobAdditions = NOTHING_ADDED,
    ) -> TextEngines:
        """Return the text engines of this run or comparison, over *ollama_client*.

        See :meth:`EngineBuild.text_engines`, where the engines are put together: a run, a
        comparison, the speed test and a test share that one place.
        """
        return self.engines().text_engines(
            ollama_client, online=online, tmp_dir=tmp_dir, added=added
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
        info = engine_info(cfg.ocr.engine)
        if info is not None and info.line_places:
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
        return self.engines().build_ocr_postprocessor()

    def build_doc_creator(self) -> DocumentCreator | None:
        if not self.config.docx_enabled:
            return None
        cfg = self.config
        return self.factory.build_doc_creator(
            fmt=cfg.docx_format, labels_language=cfg.explanation_language or cfg.language
        )
