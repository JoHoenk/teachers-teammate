"""The composition root: the application's services, built once per process.

Each entry point (``gui/composition.py``, ``cli_composition.py``, ``frozen_modes.py``) calls
:func:`build_app_services` once and hands the result down; every adapter below it is given the
service it uses and never looks one up.  A second service would have its own anonymizer cache,
its own model listing cache and its own list of installed models, so a download in one place
would not be seen in another.

This is the one place that names the concrete infrastructure classes and the one place a service
is constructed; it is no part of the application layer.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import functools
import os
from pathlib import Path
import tempfile
import time
from typing import TYPE_CHECKING, cast

import teachers_teammate

from .application.ai_resources import (
    AddonService,
    MeasuringConditions,
    ModelRecommendationService,
    OllamaServerService,
    ProviderService,
    ReaderService,
    ServiceOffers,
    SetupService,
    SpeedChoices,
    SpeedEstimateService,
    SpeedTest,
    SpeedTestParts,
    ThisComputer,
    windows_of,
)
from .application.anonymization import AnonymizationService
from .application.api_keys import ApiKeys
from .application.compare_candidates import ComparisonCandidates
from .application.data_flow import DataFlowService, llm_online
from .application.documents import DocumentCommands, DocumentQueries, ExportService
from .application.documents import forget as forget_documents
from .application.engines import (
    EngineSinks,
    JobAdditions,
    PagePorts,
    PagePreview,
    TextEngines,
    exchange_identity,
    reading_refusal,
)
from .application.model_comparison import ComparisonParts, ModelComparisonService
from .application.ports import (
    AddonPackages,
    Corrector,
    DocumentStore,
    DocumentWriter,
    Evaluator,
    HardwareProbe,
    InputReader,
    KeepAwake,
    NewestRelease,
    OllamaProgram,
    OllamaServer,
    PageReader,
    ResultCache,
    ServerDiscovery,
    SettingsStore,
    SpeedStore,
    TaskTextMarker,
    WorkLookup,
)
from .application.releases import ReleaseService
from .application.run import (
    CheckServices,
    EngineJob,
    RunChecks,
    RunDependencies,
    RunParts,
    RunService,
    RunStatsCollector,
    StepSampler,
    TaskTextService,
)
from .application.sending_answers import SendingAnswersService
from .application.settings import SettingsService
from .application.stored_results import StoredResults
from .cache_keys import correction_key
from .domain import text_memos
from .domain.ocr_engines import ENGINE_OLLAMA, ENGINE_PPOCR
from .domain.run_events import Events, Remark
from .infrastructure import logging_setup, power, qt_log, system_locale
from .infrastructure.addon_imports import inject_packages_dir
from .infrastructure.addon_staging import prepare_packages_dir_once
from .infrastructure.compare_store import CompareStore
from .infrastructure.credential_store import CredentialStore
from .infrastructure.document_store import FileDocumentStore
from .infrastructure.document_writer import OutputFiles
from .infrastructure.gpu_detector import SystemHardwareProbe
from .infrastructure.input_files import InputFiles
from .infrastructure.input_provider_factory import first_page_image
from .infrastructure.key_facts import MachineKeyFacts
from .infrastructure.llm_factory import LlmFactoryProviders, build_llm
from .infrastructure.model_connections import LlmBuilder, ModelConnections
from .infrastructure.ocr_formats import OcrOutputPostprocessor
from .infrastructure.ocr_processor import OllamaOCRProcessor
from .infrastructure.ollama_client import OllamaClient
from .infrastructure.ollama_discovery import OllamaDiscovery
from .infrastructure.ollama_host import ollama_server
from .infrastructure.ollama_install import OllamaProgramOnDisk
from .infrastructure.ollama_server_client import OllamaServerClient
from .infrastructure.onnx.store import ModelStore
from .infrastructure.option_mark_store import OptionMarkStore
from .infrastructure.pip_addons import PipAddons
from .infrastructure.ppocr.engine import PpOcrProcessor
from .infrastructure.preprocessing.recipes import RecipePreparer
from .infrastructure.preview_image_store import PreviewImageStore
from .infrastructure.release_feed import GitHubReleaseFeed
from .infrastructure.result_cache import ResultFolders
from .infrastructure.sending_answers_file import SENDING_ANSWERS_FILE_NAME, SendingAnswersFile
from .infrastructure.settings_store import TomlSettingsFile
from .infrastructure.spacy_models import SpacyModels
from .infrastructure.speed_store import FileSpeedStore
from .infrastructure.state_repository import StateRepository
from .infrastructure.storage_root import (
    compare_root,
    default_config_path,
    document_stem,
    new_preview_folder,
    resolve_config_path,
    resolve_config_root,
    resolve_data_folder,
    resolve_data_root,
)
from .infrastructure.stored_files import empty_folder
from .infrastructure.teacher_work_store import TeacherWorkStore
from .infrastructure.test_page import draw_test_page
from .run_rules import resolve_run_windows
from .settings_schema import DEFAULTS, LogDetail
from .texts.issues import issue_text

if TYPE_CHECKING:
    from collections.abc import Mapping
    import threading

    from langchain_core.language_models import BaseChatModel

    from .application.ports import (
        InstalledModelFiles,
        NameHider,
        NotationReader,
        PageReader,
        ProofreadingUnit,
    )
    from .config import Config
    from .domain.anonymization import AnonymizerNotice
    from .domain.engine_specs import ReadSpec
    from .domain.key_facts import KeyFacts
    from .domain.ollama_address import ServerLocator
    from .domain.request_figures import RequestFigures
    from .infrastructure.diagnostics import Diagnostics
    from .infrastructure.ppocr.detect import DetectorSettings


@dataclass(frozen=True)
class AppServices:
    """The application's services, one instance per process.

    Every service is built once here, so the caches that must not exist twice — the anonymizer,
    the model listings, the installed models — are shared by the whole process.  ``run`` runs the
    files; ``run_checks`` answers what a run and a single stage ask before they start.
    """

    run: RunService
    """The run: the files it is given and the summary it leaves."""
    run_checks: RunChecks
    """What a run is asked before it starts, and what one stage needs on its own."""
    ollama: OllamaServerService
    """The Ollama server: discovery, status, model sizes and pulls."""
    providers: ProviderService
    """The LLM providers: what each is, what it needs, and the model lists it offers."""
    offers: ServiceOffers
    """The AI services a picker lists: where each runs, and what it still needs."""
    reader: ReaderService
    """Text recognition: the engines, their models, and the reader's model files."""
    page_preview: PagePreview
    """What the image preparation does to the first page of a file."""
    recommendations: ModelRecommendationService
    """Hardware detection, model classification, ratings and the context choice."""
    speeds: SpeedEstimateService
    """The speed test, the stored measurements and the estimates made from them."""
    anonymization: AnonymizationService
    """Personal-info removal: the spaCy models, the anonymizer cache and its texts."""
    addons: AddonService
    """The optional packages: what is installed, and the installs themselves."""
    releases: ReleaseService
    """This project's releases: which one is newer than this build, if any."""
    data_flow: DataFlowService
    """Where each step of a run takes place, and what every step would use."""
    setup: SetupService
    """What the Setup Assistant asks the computer, and the settings file of a first start."""
    documents: DocumentQueries
    """What the store says about a document."""
    comparison: ModelComparisonService
    """Comparing writing models on one document: its text, each model's answer, the differences."""
    compare_candidates: ComparisonCandidates
    """The writing models a comparison can ask, and what this computer makes of each."""
    export: ExportService
    """The Word file, the text file and the text for the clipboard."""
    commands: DocumentCommands
    """The writes: the teacher's texts and decisions."""
    stored: StoredResults
    """The results kept for earlier runs: how much they take, and deleting them."""
    keys: ApiKeys
    """The API keys of the online AI services: what the app holds for each of them."""
    sending_answers: SendingAnswersService
    """The "don't ask again" answers before a run that sends content away, on this computer."""
    settings: SettingsService
    """The settings file a teacher saved: what it holds, and writing it back."""


@dataclass(frozen=True)
class _Parts:
    """What the services are built from: this process's one store, blocker, server and folders."""

    reader: InputReader
    """The files a run reads: what a folder holds, and what one of them holds."""
    result_cache: ResultCache
    """The results of earlier runs: one cache per output folder, and the root they live under."""
    writer: DocumentWriter
    """The one writer of output files: the Word document and the text files."""
    keys: ApiKeys
    online: LlmFactoryProviders
    work_store: TeacherWorkStore
    settings: SettingsStore
    model_store: ModelStore
    keep_awake: KeepAwake | None
    servers: OllamaServerService
    """The Ollama servers: the answers they gave, their status and their models.

    One service over the ``OllamaServer`` port: the windows, the Setup Assistant and every
    service below ask it, so one answer about a server is the answer the whole app sees.
    """
    hardware: HardwareProbe
    addons: AddonPackages
    names: SpacyModels
    speed_store: SpeedStore
    """The one speed store of the process: the measurements and the samples of real runs."""
    locate: ServerLocator
    """Says whose computer an Ollama address is: the one answer the whole app classifies with."""


@dataclass(frozen=True)
class OllamaParts:
    """The three Ollama ports, for a caller that replaces one: ``None`` is the app's own."""

    server: OllamaServer | None = None
    program: OllamaProgram | None = None
    discovery: ServerDiscovery | None = None

    def service(self, locate: ServerLocator) -> OllamaServerService:
        """Return the one server service over these ports, the app's own where none is given."""
        return OllamaServerService(
            server=self.server or OllamaServerClient(OllamaClient),
            program=self.program or OllamaProgramOnDisk(),
            discovery=self.discovery or OllamaDiscovery(),
            locate=locate,
        )


@dataclass(frozen=True)
class FileParts:
    """The files this installation keeps, for a caller that replaces one: ``None`` is its own.

    The model files a run reads, the folder the add-on packages are installed into and the
    settings file: what the app keeps locally, and the one place a test swaps it for fakes.
    """

    models: ModelStore | None = None
    addons: AddonPackages | None = None
    settings: SettingsStore | None = None
    speed: SpeedStore | None = None


@dataclass(frozen=True)
class EngineParts:
    """The engines a job is built with, for a caller that stands one in: ``None`` is the app's own.

    A test stands a page reader in, or a proofreader and a review that answer without a model;
    the engines of a run are assembled from whatever is handed here, so a stand-in goes through
    the path the app's own engines take.
    """

    page_reader: PageReader | None = None
    corrector: Corrector | None = None
    evaluator: Evaluator | None = None


class _OwnComputer:
    """The default of ``keep_awake``: this computer's own way, asked for when the parts are built.

    A class of its own, so a caller can say "this computer's own" and "no way at all" apart:
    ``THIS_COMPUTER`` is the first, ``None`` the second.
    """


#: The default of ``keep_awake``: however this computer is kept awake, or nothing where it has
#: no way.
THIS_COMPUTER = _OwnComputer()


@dataclass(frozen=True)
class Overrides:
    """The parts a caller stands one in for, where the app builds its own: ``None`` is its own.

    ``FileParts`` and ``OllamaParts`` say the same for the files and the servers, which a test
    replaces most often, so those stay beside this value in the signature; what else a caller
    can replace gathers here.
    """

    inputs: InputReader | None = None
    result_cache: ResultCache | None = None
    writer: DocumentWriter | None = None
    # This computer's own by default; ``None`` says there is no way to keep it awake.
    keep_awake: KeepAwake | _OwnComputer | None = THIS_COMPUTER
    work_store: TeacherWorkStore | None = None
    hardware: HardwareProbe | None = None
    releases: NewestRelease | None = None


def build_app_services(
    *,
    overrides: Overrides | None = None,
    files: FileParts | None = None,
    ollama: OllamaParts | None = None,
) -> AppServices:
    """Build the application's services, sharing the parts that must exist once."""
    replacements = overrides or Overrides()
    parts = _parts(
        overrides=replacements,
        files=files or FileParts(),
        ollama=ollama or OllamaParts(),
    )
    providers, reader = _reading(parts)
    speeds = _speed_estimates(parts, providers)
    anonymization = _anonymization(parts)
    addons = _addons(parts, providers, reader, anonymization)
    data_flow = _data_flow(parts, providers, anonymization)
    offers = ServiceOffers(providers=providers, locate_llm=data_flow.describe_llm_location)
    recommendations = _recommendations(parts, providers, speeds)
    setup = _setup(parts, providers, reader, recommendations, anonymization, addons)
    key_facts = MachineKeyFacts(parts.model_store, exchange_identity)
    documents, commands = _documents(parts, recommendations, data_flow, anonymization, key_facts)
    run_checks = _run_checks(
        parts, providers, reader, recommendations, anonymization, addons, documents
    )
    run = _run(parts, providers, recommendations, anonymization, key_facts, run_checks)
    comparison, compare_candidates = _comparison(
        parts,
        _ModelServices(providers, speeds, recommendations, data_flow),
        anonymization,
        documents,
        run,
        key_facts,
    )
    return AppServices(
        run=run,
        run_checks=run_checks,
        ollama=parts.servers,
        providers=providers,
        offers=offers,
        keys=parts.keys,
        reader=reader,
        page_preview=_page_preview(parts),
        recommendations=recommendations,
        speeds=speeds,
        anonymization=anonymization,
        addons=addons,
        releases=ReleaseService(
            replacements.releases or GitHubReleaseFeed().latest,
            installed_version=teachers_teammate.__version__,
        ),
        data_flow=data_flow,
        setup=setup,
        documents=documents,
        comparison=comparison,
        compare_candidates=compare_candidates,
        export=ExportService(documents=documents, anonymization=anonymization, writer=parts.writer),
        commands=commands,
        stored=_stored(parts, run, anonymization, run_checks),
        sending_answers=_sending_answers(),
        settings=SettingsService(
            parts.settings,
            default_config_path=default_config_path,
            resolve_config_path=resolve_config_path,
        ),
    )


def _stored(
    parts: _Parts,
    run: RunService,
    anonymization: AnonymizationService,
    run_checks: RunChecks,
) -> StoredResults:
    """Return the stored results: what they take, and the one place that deletes them.

    *Delete stored results* has to reach every store a run filled, so the owners' forget
    functions come in as one list rather than one at a time: the domain's memos of parsed texts
    and diffs, Documents' own caches, Privacy's, and the run's.
    """
    return StoredResults(
        activity=run,
        work_store=parts.work_store,
        cache=parts.result_cache,
        forget=(
            text_memos.forget,
            forget_documents,
            anonymization.forget_results,
            run_checks.forget_results,
        ),
        compare=lambda: CompareStore(compare_root()),
        delete_other_work=_delete_work_beside_the_store,
    )


def _sending_answers() -> SendingAnswersService:
    """Return the "don't ask again" answers, kept in their file in the config root."""
    return SendingAnswersService(
        SendingAnswersFile(resolve_config_root() / SENDING_ANSWERS_FILE_NAME)
    )


def _parts(
    *,
    overrides: Overrides,
    files: FileParts,
    ollama: OllamaParts,
) -> _Parts:
    """Return what the services are built from, each part built here or handed in."""
    online = LlmFactoryProviders()
    # One answer about whose computer a server is, for every service below.
    locate = ollama_server
    servers = ollama.service(locate)
    keys = ApiKeys(CredentialStore(), os.environ.get)
    return _Parts(
        keys=keys,
        online=online,
        reader=overrides.inputs or InputFiles(),
        result_cache=overrides.result_cache or _result_folders(),
        writer=overrides.writer or OutputFiles(),
        work_store=overrides.work_store or TeacherWorkStore(resolve_data_folder("work")),
        model_store=files.models or ModelStore(),
        keep_awake=(
            power.default_keep_awake()
            if isinstance(overrides.keep_awake, _OwnComputer)
            else overrides.keep_awake
        ),
        servers=servers,
        hardware=overrides.hardware or SystemHardwareProbe(),
        addons=files.addons or PipAddons(),
        settings=files.settings or TomlSettingsFile(),
        names=SpacyModels(),
        speed_store=files.speed or FileSpeedStore(),
        locate=locate,
    )


def _reading(parts: _Parts) -> tuple[ProviderService, ReaderService]:
    """Return the providers and the text recognition: what reads a page, and with what."""
    providers = ProviderService(
        ollama=parts.servers,
        credentials=parts.keys,
        online=parts.online,
        importable=parts.addons.importable,
    )
    reader = ReaderService(model_files=parts.model_store, providers=providers)
    return providers, reader


def _page_preview(parts: _Parts) -> PagePreview:
    """Return the preview of the image preparation, on the preparer a run builds."""
    return PagePreview(
        first_page=first_page_image,
        preparer_for=functools.partial(
            _build_page_preparer, save_steps=False, store=parts.model_store
        ),
        new_folder=new_preview_folder,
    )


def _speed_estimates(parts: _Parts, providers: ProviderService) -> SpeedEstimateService:
    """Return the speed service, on the one sample store this process keeps."""
    # A run writes what it measured and the estimates read it; two stores would keep two locks
    # on one file.
    return SpeedEstimateService(
        effective_model=providers.effective_model,
        ollama=parts.servers,
        store=parts.speed_store,
        speed_test=SpeedTest(_speed_test_parts(parts, providers)),
        conditions=MeasuringConditions(now=parts.speed_store.stamp, on_battery=power.on_battery),
    )


def _speed_test_parts(parts: _Parts, providers: ProviderService) -> SpeedTestParts:
    """Return what the speed test measures through: a run's engines, and a drawn page.

    The test is handed a way to build the engines of the choices it measures — the same
    connections, context windows and page ports a run builds — so its requests are a run's
    requests.  Only the drawing of the test page is the test's own; keeping it here is what makes
    the page and the folder it lives in the composition's business.
    """
    online = functools.partial(
        llm_online, provider_info=providers.get_provider_info, locate=parts.locate
    )

    def engines_for(
        choices: SpeedChoices,
        *,
        stop_event: threading.Event | None,
        figures: Callable[[RequestFigures], None],
        tmp_dir: Path,
    ) -> TextEngines:
        """Return the engines a run with *choices* would use, over a client *stop_event* ends."""
        client = OllamaClient(choices.ollama_url, cancel_event=stop_event)
        job = EngineJob(
            client=client,
            tmp_dir=tmp_dir,
            save_steps=False,
            # A drawn page on the server the choices name: the same rule a run meets.
            refusal=lambda spec: reading_refusal(
                spec.engine,
                spec.model,
                locate=parts.locate,
                ollama_url=choices.ollama_url,
                recognition=True,
            ),
            added=JobAdditions(stop_event=stop_event, figures=figures),
            windows=windows_of(choices),
            timeout=float(DEFAULTS["ocr_timeout"]),
            online=lambda provider, model: online(provider, model, choices.ollama_url),
        )
        return _engines_for(
            job,
            model_files=parts.model_store,
            llm=_llm_with_keys(parts.keys),
            events=None,
            engines=EngineParts(),
        )

    return SpeedTestParts(
        ollama=parts.servers,
        engines_for=engines_for,
        draw_page=draw_test_page,
        scratch=tempfile.TemporaryDirectory,
    )


def _addons(
    parts: _Parts,
    providers: ProviderService,
    reader: ReaderService,
    anonymization: AnonymizationService,
) -> AddonService:
    """Return the add-ons: what is installed, and the installs themselves."""
    return AddonService(
        model_files=parts.model_store,
        providers=providers,
        reader=reader,
        anonymization=anonymization,
        packages=parts.addons,
    )


def _data_flow(
    parts: _Parts, providers: ProviderService, anonymization: AnonymizationService
) -> DataFlowService:
    """Return the box that says where a step runs and what it would send."""
    return DataFlowService(
        provider_info=providers.get_provider_info,
        locate=parts.locate,
        effective_model=providers.effective_model,
        anonymizer_models=anonymization.describe_anonymizer_models,
    )


def _recommendations(
    parts: _Parts, providers: ProviderService, speeds: SpeedEstimateService
) -> ModelRecommendationService:
    """Return the model advice: hardware detection, classification and ratings."""
    return ModelRecommendationService(
        effective_model=providers.effective_model,
        machine_factor=lambda url, task: speeds.machine_factors(url).for_category(task),
        hardware=parts.hardware,
        ollama=parts.servers,
        providers=providers,
        locate=parts.locate,
    )


def _anonymization(parts: _Parts) -> AnonymizationService:
    """Return the service that removes personal info: the models, and this computer's language."""
    return AnonymizationService(names=parts.names, system_language=system_locale.system_language)


def _setup(
    parts: _Parts,
    providers: ProviderService,
    reader: ReaderService,
    recommendations: ModelRecommendationService,
    anonymization: AnonymizationService,
    addons: AddonService,
) -> SetupService:
    """Return the service the Setup Assistant asks its questions of."""
    return SetupService(
        ollama=parts.servers,
        providers=providers,
        recommendations=recommendations,
        anonymization=anonymization,
        reader=reader,
        addons=addons,
        computer=ThisComputer(
            locate=parts.locate,
            system_language=system_locale.system_language,
        ),
    )


def _documents(
    parts: _Parts,
    recommendations: ModelRecommendationService,
    data_flow: DataFlowService,
    anonymization: AnonymizationService,
    facts: KeyFacts,
) -> tuple[DocumentQueries, DocumentCommands]:
    """Return what reads a document and what writes it, on the factories the run uses too."""
    # One cache per output folder, and the context windows a run uses: the queue, the Check tab
    # and the run all reach a document and compute their keys through these two.
    windows = recommendations.windows_for

    def documents_for(config: Config) -> DocumentStore:
        # One JSON read per call, over the same cache and work store the run uses.
        return FileDocumentStore(
            parts.result_cache.documents_of(config.output_dir), parts.work_store
        )

    documents = DocumentQueries(
        documents_for=documents_for,
        facts=facts,
        windows_for=windows,
        data_flow=data_flow,
        anonymization=anonymization,
    )
    commands = DocumentCommands(
        windows_for=windows,
        documents_for=documents_for,
        facts=facts,
    )
    return documents, commands


def _run_checks(
    parts: _Parts,
    providers: ProviderService,
    reader: ReaderService,
    recommendations: ModelRecommendationService,
    anonymization: AnonymizationService,
    addons: AddonService,
    documents: DocumentQueries,
) -> RunChecks:
    """Return the checks a run passes before it starts: the services they ask, one per topic."""
    return RunChecks(
        services=CheckServices(
            ollama=parts.servers,
            hardware=parts.hardware,
            providers=providers,
            reader=reader,
            recommendations=recommendations,
            anonymization=anonymization,
            addons=addons,
            documents=documents,
            files=parts.reader,
            locate=parts.locate,
        ),
    )


# ── one run's adapters ────────────────────────────────────────────────────

#: Builds the anonymizer of one config, and says what it left out: Privacy's.
AnonymizerBuilder = Callable[["Config"], "tuple[NameHider, AnonymizerNotice | None]"]


@dataclass(frozen=True)
class RunPorts:
    """The ports, stores and facts a run is handed; ``None`` builds this installation's own.

    What the entry point passes on to :func:`run_dependencies`, and the one value a test replaces
    a part of, as :class:`FileParts` and :class:`OllamaParts` are for the services above.
    """

    #: Privacy's anonymizer of one config, and what it left out: one analyser per session.
    names_for: AnonymizerBuilder
    #: What this computer adds to a cache key: the queue and the run key a result the same way.
    facts: KeyFacts
    #: Privacy's classification of a writing model: whether a request leaves this computer.
    online: Callable[[str, str, str], bool]
    #: Builds a provider's chat model, with the key the app holds for it.
    llm: LlmBuilder | None = None
    #: The files a run reads: the ones a folder holds, and what one of them holds.
    reader: InputReader | None = None
    #: The one writer of output files: the Word document and the text files.
    writer: DocumentWriter | None = None
    #: The results of earlier runs: one cache per output folder, and the root they live under.
    result_cache: ResultCache | None = None
    #: The one sample store of this process: the speed estimates read what a run writes.
    samples: SpeedStore | None = None
    #: Where the teacher's work is, so a run reads the corrections they made.
    work_store: WorkLookup | None = None
    #: The model files a run's page reading loads: the page models and the reader's own.
    model_files: ModelStore | None = None
    #: The engines this app builds, or a test's stand-ins for one of them.
    engines: EngineParts | None = None


def run_dependencies(
    ports: RunPorts,
    *,
    events: Events,
    task_text: TaskTextMarker | None = None,
) -> RunDependencies:
    """Assemble what one run is handed: its ports, its stores and the builder of its engines.

    The one assembly of a run, so the window, the command line and a test start a run the same
    way.  Nothing here decides anything for a run: the privacy rule of reading a page, the scan
    places, the anonymizer and the windows are the run's own
    (:class:`~teachers_teammate.application.run._stages.RunStages`).
    """
    model_files = ports.model_files or ModelStore()
    llm = ports.llm or _llm_with_keys(ApiKeys(CredentialStore(), os.environ.get))
    samples = ports.samples or FileSpeedStore()
    return RunDependencies(
        events=events,
        reader=ports.reader or InputFiles(),
        result_cache=ports.result_cache or _result_folders(),
        samples=samples,
        work_store=ports.work_store or TeacherWorkStore(resolve_data_folder("work")),
        client_factory=OllamaClient,
        engines_for=functools.partial(
            _engines_for,
            model_files=model_files,
            llm=llm,
            events=events,
            engines=ports.engines or EngineParts(),
        ),
        preparer_for=lambda tmp_dir, save_steps: _build_page_preparer(
            tmp_dir=tmp_dir, save_steps=save_steps, store=model_files
        ),
        places_reader=lambda stop_event: _build_ppocr_reader(
            store=model_files, stop_event=stop_event
        ),
        model_files=model_files,
        names_for=ports.names_for,
        writer=ports.writer or OutputFiles(),
        stem_of=document_stem,
        clock=samples.stamp,
        monotonic=time.monotonic,
        key_facts=ports.facts,
        locate=ollama_server,
        llm_online=ports.online,
        task_text=task_text,
    )


def _engines_for(
    job: EngineJob,
    *,
    model_files: ModelStore,
    llm: LlmBuilder,
    events: Events | None,
    engines: EngineParts,
) -> TextEngines:
    """Assemble one job's text engines, as a run, the comparison and the speed test ask them.

    The one place the engines are put together, so every job gets the same connections, windows,
    ports and sinks.  *job* carries its client, its refusal, its stop, its anonymizer and its
    windows; ``job.tmp_dir`` is ``None`` for a job that reads no pages (a comparison).
    """
    # A job's client is a ``RunClient`` — the part of it a run drives; the engines send through
    # the whole adapter, and the root is what builds one.
    client = cast("OllamaClient", job.client)
    pages = None
    if job.tmp_dir is not None:
        pages = PagePorts(
            preparer=_build_page_preparer(
                tmp_dir=job.tmp_dir, save_steps=job.save_steps, store=model_files
            ),
            readers=page_readers(
                client=client,
                store=model_files,
                stop_event=job.added.stop_event,
                page_reader=engines.page_reader,
            ),
            refusal=job.refusal,
            stop_event=job.added.stop_event,
        )
    return _text_engines(
        job,
        client=client,
        llm=llm,
        notation=OcrOutputPostprocessor(),
        pages=pages,
        events=events,
        engines=engines,
    )


def page_readers(
    *,
    client: OllamaClient,
    store: InstalledModelFiles,
    stop_event: threading.Event | None = None,
    settings: DetectorSettings | None = None,
    options: Mapping[str, float | int] | None = None,
    page_reader: PageReader | None = None,
) -> dict[str, Callable[[ReadSpec], PageReader]]:
    """Return the reader of each engine, by engine id: where an id meets its adapter.

    The one place the engines of a job are put together, so a run, a comparison, a test and a tool
    that measures them read pages the same way.  An engine that reads with one of these adapters
    adds no entry; a new adapter adds its own, next to the module that builds it.  The privacy rule
    is the engines' to meet (:meth:`TextEngines.reader`), before one of these is called.

    Args:
        client: The client the Ollama engine reads with.
        store: Where the built-in reader's model files are.
        stop_event: The run's "Stop now": a page's reading gives up when it is set.
        settings: The built-in reader's detector; ``None`` reads with the app's own.
        options: The options a page's request carries besides the app's; ``None`` sends what a run
            sends.
        page_reader: Stands in for every engine's reader (a test's); ``None`` builds the app's.
    """
    readers: dict[str, Callable[[ReadSpec], PageReader]] = {
        # It loads its models per instance and reads every spec alike.
        ENGINE_PPOCR: _built_once(
            lambda _spec: _build_ppocr_reader(store=store, stop_event=stop_event, settings=settings)
        ),
        ENGINE_OLLAMA: lambda spec: _build_ollama_reader(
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


def _text_engines(
    job: EngineJob,
    *,
    client: OllamaClient,
    llm: LlmBuilder,
    notation: NotationReader,
    pages: PagePorts | None,
    events: Events | None,
    engines: EngineParts,
) -> TextEngines:
    """Return one job's text engines: the connections, windows, sinks and page ports it asks."""
    return TextEngines(
        connections=ModelConnections(timeout=job.timeout, ollama_client=client, build_llm=llm),
        online=job.online,
        notation=notation,
        windows=job.windows,
        sinks=EngineSinks(events=events, sampler=job.added.sampler, figures=job.added.figures),
        pages=pages,
        additions=replace(job.added, corrector=engines.corrector, evaluator=engines.evaluator),
    )


def _build_page_preparer(*, tmp_dir: Path, save_steps: bool, store: ModelStore) -> RecipePreparer:
    """Build the preparer a run and the preview hand each page to; one pipeline per recipe."""
    return RecipePreparer(store=store, tmp_dir=tmp_dir, save_steps=save_steps)


def _build_ppocr_reader(
    *,
    store: InstalledModelFiles,
    stop_event: threading.Event | None,
    settings: DetectorSettings | None = None,
) -> PageReader:
    """Build the reader that reads pages with *store*'s models."""
    return PpOcrProcessor(store, stop_event=stop_event, settings=settings)


def _build_ollama_reader(
    *,
    model: str,
    client: OllamaClient,
    timeout: int,
    temperature: float,
    deadline: float | None = None,
    options: Mapping[str, float | int] | None = None,
    prompt: str = "",
) -> PageReader:
    """Build the reader that reads a page with an Ollama vision model."""
    return OllamaOCRProcessor(
        model_name=model,
        client=client,
        timeout=timeout,
        temperature=temperature,
        total_timeout=deadline,
        options=options,
        prompt=prompt,
    )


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


def _llm_with_keys(keys: ApiKeys) -> LlmBuilder:
    """Return the builder of a provider's chat model, with the key the app holds for it."""

    def build(*, provider: str, model: str, temperature: float) -> BaseChatModel:
        return build_llm(
            provider, model, temperature=temperature, api_key=keys.key_for(provider) or ""
        )

    return build


def _run(
    parts: _Parts,
    providers: ProviderService,
    recommendations: ModelRecommendationService,
    anonymization: AnonymizationService,
    key_facts: KeyFacts,
    checks: RunChecks,
) -> RunService:
    """Return the run itself: the service the adapters start a batch on.

    The run is given the checks the entry points ask, so a run that starts anyway meets the
    same refusal they show.
    """
    # The ports of a run, gathered once: the anonymizer is Privacy's, so a run and a comparison
    # hide a name once.
    ports = RunPorts(
        names_for=anonymization.anonymizer_for,
        facts=key_facts,
        online=functools.partial(
            llm_online, provider_info=providers.get_provider_info, locate=parts.locate
        ),
        llm=_llm_with_keys(parts.keys),
        reader=parts.reader,
        writer=parts.writer,
        result_cache=parts.result_cache,
        samples=parts.speed_store,
        work_store=parts.work_store,
        model_files=parts.model_store,
    )

    def dependencies(*, events: Events) -> RunDependencies:
        """Return what one run is handed: its stores, its ports and its engines' builder."""
        return run_dependencies(
            ports,
            events=events,
            task_text=TaskTextService(
                state_store_factory=lambda config: parts.result_cache.documents_of(
                    config.output_dir
                ),
                work=parts.work_store,
            ),
        )

    return RunService(
        parts=RunParts(
            run=dependencies,
            reader=parts.reader,
            keep_awake=parts.keep_awake,
            keep_awake_reason=power.KEEP_AWAKE_REASON,
            on_battery=power.on_battery,
            checks=checks,
            issue_words=issue_text,
        ),
        recommendations=recommendations,
    )


@dataclass(frozen=True)
class _ModelServices:
    """The services that answer about a writing model: offered, fitting, fast, and where."""

    providers: ProviderService
    speeds: SpeedEstimateService
    recommendations: ModelRecommendationService
    data_flow: DataFlowService


def _comparison(
    parts: _Parts,
    models: _ModelServices,
    anonymization: AnonymizationService,
    documents: DocumentQueries,
    run: RunService,
    facts: KeyFacts,
) -> tuple[ModelComparisonService, ComparisonCandidates]:
    """Return the model comparison and the models it can ask, over one store of answers.

    A comparison proofreads like a run does and builds its corrector the same way, so the shared
    anonymizer comes in as it does for a run: the same text costs one spaCy pass per session.
    """
    online = functools.partial(
        llm_online, provider_info=models.providers.get_provider_info, locate=parts.locate
    )

    unit_for = _proofreading_unit(
        parts, anonymization.anonymizer_for, online, models.recommendations
    )

    def key_of(config: Config) -> str:
        """Return the proofreading key a run with *config* would write on this computer."""
        return correction_key(config, models.recommendations.windows_for(config), facts)

    store = CompareStore(compare_root())
    service = ModelComparisonService(
        ComparisonParts(
            store=store,
            option_marks=OptionMarkStore(_marks_root()),
            unit_for=unit_for,
            documents=documents.load_view,
            key_of=key_of,
            facts=facts,
            run=run,
            ollama=parts.servers,
            events=None,
        )
    )
    candidates = ComparisonCandidates(
        store=store,
        key_of=key_of,
        advice=models.recommendations,
        providers=models.providers,
        speeds=models.speeds,
        describe_location=models.data_flow.describe_llm_location,
    )
    return service, candidates


def _proofreading_unit(
    parts: _Parts,
    anonymizer: AnonymizerBuilder,
    online: Callable[[str, str, str], bool],
    recommendations: ModelRecommendationService,
) -> Callable[..., ProofreadingUnit]:
    """Return the builder of the unit a comparison proofreads one text with.

    It is built the way a run builds it: the same connections, the same context windows (the key
    computed here is the key a run writes) and the same proofreader, so what a comparison measures
    is what the teacher's run sends.
    """

    def unit_for(
        config: Config, *, events: Events | None = None, stop_event: threading.Event | None = None
    ) -> ProofreadingUnit:
        """Return the unit that proofreads one text with *config*, as a run's does."""
        collector = RunStatsCollector(
            config.ollama_url, parts.speed_store.add, parts.speed_store.stamp
        )
        client = OllamaClient(config.ollama_url, cancel_event=stop_event)
        names = None
        if config.anonymizer.enabled:
            names, notice = anonymizer(config)
            if notice is not None and events is not None:
                events(Remark(message=notice.message))
        job = EngineJob(
            client=client,
            # A comparison reads no pages, so it has no page ports and nothing to refuse.
            tmp_dir=None,
            save_steps=False,
            refusal=lambda _spec: "",
            # What the answers report becomes samples of this machine's speed, as a run's do, so
            # the AI models page learns every model the teacher tried.
            added=JobAdditions(
                names=names, sampler=StepSampler(collector), figures=collector.record
            ),
            # The window a run with these settings would use: the key computed here is its key.
            windows=resolve_run_windows(
                config,
                recommendations.cached_hardware_profile(config.hardware_profile, config.ollama_url),
            ),
            timeout=float(config.ocr_timeout),
            online=lambda provider, model: online(provider, model, config.ollama_url),
        )
        engines = _engines_for(
            job,
            model_files=parts.model_store,
            llm=_llm_with_keys(parts.keys),
            events=events,
            engines=EngineParts(),
        )
        return engines.proofreader(engines.proofread_spec(config))

    return unit_for


def _marks_root() -> Path:
    """Return the folder of the teacher's verdicts on compared changes.

    One name for the store and for the teacher's own work *Delete stored results* deletes only on
    request, so the two cannot part.
    """
    return resolve_data_folder("compare_marks")


def _result_folders() -> ResultFolders:
    """Return the cache of every output folder, over the app's own stores."""
    return ResultFolders(documents=StateRepository, pages=PreviewImageStore)


def _delete_work_beside_the_store() -> None:
    """Delete the teacher's own work that ``TeacherWorkStore`` does not hold.

    Their verdicts on compared changes, and ``benchmark``: run history no part of the app reads.
    """
    for folder in (_marks_root(), resolve_data_root() / "benchmark"):
        empty_folder(folder)


def inject_addon_packages_dir() -> None:
    """Clean up the addon packages directory and prepend it to ``sys.path`` (idempotent).

    Every entry point calls this first, so packages installed under Add-ons are importable after
    a restart however the app was started, and retired add-ons and an interrupted install are
    dealt with once per process.  A folder left by an older app version is not added
    (see ``AddonService.addons_outdated``).
    """
    prepare_packages_dir_once()
    inject_packages_dir()


def start_diagnostics(version: str) -> Diagnostics | None:
    """Start the opt-in diagnostics (``--diagnose``) and return them, or ``None`` when off."""
    from .infrastructure.diagnostics import start_if_requested  # noqa: PLC0415

    return start_if_requested(version)


def diagnostics_phase(line: str) -> None:
    """Record that the start reached *line*; does nothing unless the diagnostics are on."""
    from .infrastructure.diagnostics import phase  # noqa: PLC0415

    phase(line)


def start_logging(
    on_unexpected: Callable[[BaseException], None] | None = None,
    *,
    log_detail: LogDetail | None = None,
    console: bool = True,
    argv: Sequence[str] | None = None,
) -> Path | None:
    """Start the log of this process (idempotent); return its path, or ``None`` when unwritable.

    *on_unexpected* is what the entry point shows a bug that reached no handler with; the log
    line is written with or without it.  *log_detail* is how much goes into the file, *console*
    whether a console this process has gets the lines too, and *argv* the command line the flag
    deciding the detail is read from.
    """
    return logging_setup.start_logging(
        on_unexpected=on_unexpected, log_detail=log_detail, console=console, argv=argv
    )


def set_log_detail(detail: LogDetail, *, from_setting: bool = False) -> LogDetail:
    """Make the log hold *detail*; return the detail in effect.

    The window hands its setting in with *from_setting*: a detail the command line or the
    environment asked for wins over it.
    """
    return logging_setup.set_log_detail(detail, from_setting=from_setting)


def console_wanted(argv: Sequence[str] | None = None) -> bool:
    """Return whether the console of this process should get the log lines too (``-v``)."""
    return logging_setup.console_wanted(argv)


def install_qt_log() -> None:
    """Send Qt's own messages to the log; before the first ``QApplication``, to catch its start."""
    qt_log.install()


def log_folder() -> Path:
    """Return the folder the log file is written to: what Help → Open Log Folder shows."""
    return logging_setup.log_folder()
