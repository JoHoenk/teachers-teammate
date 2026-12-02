"""The application's services, built once per process.

Each entry point (``gui/composition.py``, ``cli_composition.py``, ``frozen_modes.py``) calls
:func:`build_app_services` once and hands the result down; every adapter below it is given the
service it uses and never looks one up.  A second service would have its own anonymizer cache,
its own model listing cache and its own list of installed models, so a download in one place
would not be seen in another.

This is a composition module: it is the one place in ``application/`` that names the concrete
infrastructure classes, and the one place a service is constructed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import functools
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING

import teachers_teammate

from ..cache_keys import correction_key
from ..infrastructure import logging_setup, power, qt_log, system_locale
from ..infrastructure.addon_imports import inject_packages_dir
from ..infrastructure.addon_staging import prepare_packages_dir_once
from ..infrastructure.compare_store import CompareStore
from ..infrastructure.credential_store import CredentialStore
from ..infrastructure.document_store import FileDocumentStore
from ..infrastructure.file_discovery import FileDiscovery
from ..infrastructure.gpu_detector import SystemHardwareProbe
from ..infrastructure.input_provider_factory import first_page_image
from ..infrastructure.key_facts import MachineKeyFacts
from ..infrastructure.llm_factory import LlmFactoryProviders
from ..infrastructure.ollama_client import OllamaClient
from ..infrastructure.ollama_discovery import OllamaDiscovery
from ..infrastructure.ollama_host import ollama_server
from ..infrastructure.ollama_install import OllamaProgramOnDisk
from ..infrastructure.ollama_server_client import OllamaServerClient
from ..infrastructure.onnx.store import ModelStore
from ..infrastructure.option_mark_store import OptionMarkStore
from ..infrastructure.pip_addons import PipAddons
from ..infrastructure.pipeline import OCRPipeline
from ..infrastructure.release_feed import GitHubReleaseFeed
from ..infrastructure.run_stats import RunStatsCollector, StepSampler
from ..infrastructure.sending_answers_file import SENDING_ANSWERS_FILE_NAME, SendingAnswersFile
from ..infrastructure.settings_store import TomlSettingsFile
from ..infrastructure.spacy_models import SpacyModels
from ..infrastructure.speed_store import SampleStore, now_stamp
from ..infrastructure.stage_builder import (
    EngineBuild,
    JobAdditions,
    LlmBuilderWithKeys,
    PipelineComponentFactory,
    StageBuilder,
)
from ..infrastructure.state_repository import StateRepository
from ..infrastructure.storage_root import (
    compare_root,
    new_preview_folder,
    resolve_config_root,
    resolve_data_folder,
    resolve_data_root,
)
from ..infrastructure.teacher_work_store import TeacherWorkStore
from ..infrastructure.test_page import draw_test_page
from ..interfaces import LoggingReporter, SleepBlocker
from ..settings_schema import DEFAULTS, LogDetail
from .addons import AddonService
from .anonymization import AnonymizationService
from .api_keys import ApiKeys
from .commands import DocumentCommands
from .compare_candidates import ComparisonCandidates
from .data_flow import DataFlowService, llm_online
from .documents import DocumentQueries, forget_texts
from .engines import PagePreview, TextEngines, exchange_identity
from .export import ExportService
from .model_comparison import ComparisonParts, ModelComparisonService
from .model_recommendations import ModelRecommendationService
from .ollama_server import OllamaServerService
from .ports import (
    AddonPackages,
    DocumentStore,
    HardwareProbe,
    OllamaProgram,
    OllamaServer,
    ReleaseFeed,
    ServerDiscovery,
    SettingsStore,
)
from .providers import ProviderService
from .reader import ReaderService
from .releases import ReleaseService
from .run import RunParts, RunService, state_store_for, windows_for
from .run_checks import CheckServices, RunChecks
from .sending_answers import SendingAnswersService
from .setup_plan import SetupService, ThisComputer
from .speed_estimates import MeasuringConditions, SpeedChoices, SpeedEstimateService
from .speed_test import SpeedTest, SpeedTestParts, windows_of
from .stored_results import StoredResults
from .task_text import TaskTextService

if TYPE_CHECKING:
    import threading

    from ..config import Config
    from ..domain.key_facts import KeyFacts
    from ..domain.ollama_address import ServerLocator
    from ..domain.request_figures import RequestFigures
    from ..infrastructure.diagnostics import Diagnostics
    from ..interfaces import Reporter
    from .ports import ProofreadingUnit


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
    work_store: TeacherWorkStore
    settings: SettingsStore
    """The settings file a teacher saved: what it holds, and writing it back."""
    model_store: ModelStore
    sleep_blocker: SleepBlocker
    key_facts: KeyFacts
    """What this computer adds to a cache key: its page models, its language, the exchange."""


@dataclass(frozen=True)
class _Parts:
    """What the services are built from: this process's one store, blocker, server and folders."""

    discovery: FileDiscovery
    pipeline_factory: Callable[..., OCRPipeline]
    state_repository_factory: Callable[[Path], StateRepository]
    component_factory: PipelineComponentFactory
    keys: ApiKeys
    online: LlmFactoryProviders
    work_store: TeacherWorkStore
    settings: SettingsStore
    model_store: ModelStore
    sleep_blocker: SleepBlocker
    servers: OllamaServerService
    """The Ollama servers: the answers they gave, their status and their models.

    One service over the ``OllamaServer`` port: the windows, the Setup Assistant and every
    service below ask it, so one answer about a server is the answer the whole app sees.
    """
    hardware: HardwareProbe
    addons: AddonPackages
    names: SpacyModels
    samples: SampleStore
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


def build_app_services(  # noqa: PLR0913  # one keyword per part a caller replaces
    *,
    discovery: FileDiscovery | None = None,
    pipeline_factory: Callable[..., OCRPipeline] | None = None,
    state_repository_factory: Callable[[Path], StateRepository] | None = None,
    component_factory: PipelineComponentFactory | None = None,
    sleep_blocker: SleepBlocker | None = None,
    files: FileParts | None = None,
    work_store: TeacherWorkStore | None = None,
    hardware: HardwareProbe | None = None,
    ollama: OllamaParts | None = None,
    releases: ReleaseFeed | None = None,
) -> AppServices:
    """Build the application's services, sharing the parts that must exist once."""
    parts = _parts(
        discovery=discovery,
        pipeline_factory=pipeline_factory,
        state_repository_factory=state_repository_factory,
        component_factory=component_factory,
        sleep_blocker=sleep_blocker,
        files=files or FileParts(),
        work_store=work_store,
        hardware=hardware,
        ollama=ollama or OllamaParts(),
    )
    providers, reader = _reading(parts)
    speeds = _speed_estimates(parts, providers)
    anonymization = AnonymizationService(names=parts.names)
    addons = _addons(parts, providers, reader, anonymization)
    data_flow = _data_flow(parts, providers, anonymization)
    recommendations = _recommendations(parts, providers, speeds)
    setup = _setup(parts, providers, reader, recommendations, anonymization, addons)
    key_facts = MachineKeyFacts(parts.model_store, exchange_identity)
    documents, commands = _documents(parts, recommendations, data_flow, anonymization, key_facts)
    run_checks = _run_checks(
        parts, providers, reader, recommendations, anonymization, addons, documents
    )
    run = _run(parts, providers, recommendations, anonymization, key_facts)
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
        keys=parts.keys,
        reader=reader,
        page_preview=_page_preview(parts),
        recommendations=recommendations,
        speeds=speeds,
        anonymization=anonymization,
        addons=addons,
        releases=ReleaseService(
            feed=releases or GitHubReleaseFeed(), installed_version=teachers_teammate.__version__
        ),
        data_flow=data_flow,
        setup=setup,
        documents=documents,
        comparison=comparison,
        compare_candidates=compare_candidates,
        export=ExportService(documents=documents, anonymization=anonymization),
        commands=commands,
        stored=_stored(parts, run, anonymization, run_checks),
        sending_answers=_sending_answers(),
        work_store=parts.work_store,
        settings=parts.settings,
        model_store=parts.model_store,
        sleep_blocker=parts.sleep_blocker,
        key_facts=key_facts,
    )


def _stored(
    parts: _Parts,
    run: RunService,
    anonymization: AnonymizationService,
    run_checks: RunChecks,
) -> StoredResults:
    """Return the stored results: what they take, and the one place that deletes them.

    *Delete stored results* has to reach every store a run filled, so the three forget
    functions come in as one list rather than one at a time.
    """
    return StoredResults(
        activity=run,
        work_store=parts.work_store,
        forget=(forget_texts, anonymization.forget_results, run_checks.forget_results),
        compare=compare_root,
        own_work=_own_work_beside_the_store,
    )


def _sending_answers() -> SendingAnswersService:
    """Return the "don't ask again" answers, kept in their file in the config root."""
    return SendingAnswersService(
        SendingAnswersFile(resolve_config_root() / SENDING_ANSWERS_FILE_NAME)
    )


def _parts(  # noqa: PLR0913  # the parts build_app_services passes on
    *,
    discovery: FileDiscovery | None,
    pipeline_factory: Callable[..., OCRPipeline] | None,
    state_repository_factory: Callable[[Path], StateRepository] | None,
    component_factory: PipelineComponentFactory | None,
    sleep_blocker: SleepBlocker | None,
    files: FileParts,
    work_store: TeacherWorkStore | None,
    hardware: HardwareProbe | None,
    ollama: OllamaParts,
) -> _Parts:
    """Return what the services are built from, each part built here or handed in."""
    online = LlmFactoryProviders()
    # One answer about whose computer a server is, for every service below.
    locate = ollama_server
    servers = ollama.service(locate)
    keys = ApiKeys(CredentialStore())
    return _Parts(
        keys=keys,
        online=online,
        discovery=discovery or FileDiscovery(),
        pipeline_factory=pipeline_factory or OCRPipeline,
        state_repository_factory=state_repository_factory or StateRepository,
        component_factory=component_factory
        or PipelineComponentFactory(build_llm=LlmBuilderWithKeys(keys.key_for)),
        work_store=work_store or TeacherWorkStore(resolve_data_folder("work")),
        model_store=files.models or ModelStore(),
        sleep_blocker=sleep_blocker or power.default_sleep_blocker(),
        servers=servers,
        hardware=hardware or SystemHardwareProbe(),
        addons=files.addons or PipAddons(),
        settings=files.settings or TomlSettingsFile(),
        names=SpacyModels(),
        samples=SampleStore(),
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
            parts.component_factory.build_page_preparer,
            save_steps=False,
            store=parts.model_store,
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
        samples=parts.samples,
        speed_test=SpeedTest(_speed_test_parts(parts, providers)),
        conditions=MeasuringConditions(now=now_stamp, on_battery=power.on_battery),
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
        build = EngineBuild(
            factory=parts.component_factory,
            model_store=parts.model_store,
            reporter=LoggingReporter(),
            locate=parts.locate,
            windows=windows_of(choices),
            ollama_url=choices.ollama_url,
            timeout=float(DEFAULTS["ocr_timeout"]),
        )
        return build.text_engines(
            OllamaClient(choices.ollama_url, cancel_event=stop_event),
            online=lambda provider, model: online(provider, model, choices.ollama_url),
            tmp_dir=tmp_dir,
            added=JobAdditions(stop_event=stop_event, figures=figures),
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
        locate=parts.locate,
    )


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
            read_settings=parts.settings.load,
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
    # One store per output folder, and the context windows a run uses: the queue, the Check tab
    # and the run all compute their cache keys with these two.
    state_store = functools.partial(state_store_for, repository=parts.state_repository_factory)
    windows = functools.partial(windows_for, recommendations=recommendations)

    def documents_for(config: Config) -> DocumentStore:
        # One JSON read per call, over the same cache and work store the run uses.
        return FileDocumentStore(state_store(config), parts.work_store)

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
            locate=parts.locate,
        ),
    )


def _run(
    parts: _Parts,
    providers: ProviderService,
    recommendations: ModelRecommendationService,
    anonymization: AnonymizationService,
    key_facts: KeyFacts,
) -> RunService:
    """Return the run itself: the service the adapters start a batch on."""
    state_store = functools.partial(state_store_for, repository=parts.state_repository_factory)
    return RunService(
        parts=RunParts(
            discovery=parts.discovery,
            pipeline_factory=parts.pipeline_factory,
            component_factory=parts.component_factory,
            sleep_blocker=parts.sleep_blocker,
            model_store=parts.model_store,
            key_facts=key_facts,
            work_store=parts.work_store,
            samples=parts.samples,
            client_factory=OllamaClient,
            locate=parts.locate,
            llm_online=functools.partial(
                llm_online, provider_info=providers.get_provider_info, locate=parts.locate
            ),
        ),
        recommendations=recommendations,
        anonymization=anonymization,
        task_text=TaskTextService(state_store_factory=state_store, work=parts.work_store),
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
    factory = replace(
        parts.component_factory, build_anonymizer=anonymization.build_cached_anonymizer
    )
    online = functools.partial(
        llm_online, provider_info=models.providers.get_provider_info, locate=parts.locate
    )

    unit_for = _proofreading_unit(parts, factory, online, models.recommendations)

    def key_of(config: Config) -> str:
        """Return the proofreading key a run with *config* would write on this computer."""
        return correction_key(
            config, windows_for(config, recommendations=models.recommendations), facts
        )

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
    factory: PipelineComponentFactory,
    online: Callable[[str, str, str], bool],
    recommendations: ModelRecommendationService,
) -> Callable[..., ProofreadingUnit]:
    """Return the builder of the unit a comparison proofreads one text with.

    It is built the way a run builds it: the same connections, the same context windows (the key
    computed here is the key a run writes) and the same proofreader, so what a comparison measures
    is what the teacher's run sends.
    """

    def unit_for(
        config: Config, *, reporter: Reporter, stop_event: threading.Event | None = None
    ) -> ProofreadingUnit:
        """Return the unit that proofreads one text with *config*, as a run's does."""
        collector = RunStatsCollector(config.ollama_url, parts.samples.add)
        # What the server reports about a request becomes a sample of this machine's speed, as a
        # run's does, so the AI models page learns every model the teacher tried.
        client = OllamaClient(
            config.ollama_url, cancel_event=stop_event, stats_sink=collector.record
        )
        builder = StageBuilder(
            config=config,
            factory=factory,
            model_store=parts.model_store,
            reporter=reporter,
            # The window a run with these settings would use: the key computed here is its key.
            hardware=recommendations.cached_hardware_profile(
                config.hardware_profile, config.ollama_url
            ),
            locate=parts.locate,
        )
        engines = builder.build_text_engines(
            client,
            online=lambda provider, model: online(provider, model, config.ollama_url),
            tmp_dir=None,
            added=JobAdditions(
                names=builder.build_anonymizer() if config.anonymization_enabled else None,
                sampler=StepSampler(collector),
            ),
        )
        return engines.proofreader(engines.proofread_spec(config))

    return unit_for


def _marks_root() -> Path:
    """Return the folder of the teacher's verdicts on compared changes.

    One name for the store and for the teacher's own work *Delete stored results* deletes only on
    request, so the two cannot part.
    """
    return resolve_data_folder("compare_marks")


def _own_work_beside_the_store() -> tuple[Path, ...]:
    """Return the folders of the teacher's own work that ``TeacherWorkStore`` does not hold.

    Their verdicts on compared changes, and ``benchmark``: run history no part of the app reads.
    """
    return (_marks_root(), resolve_data_root() / "benchmark")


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
    from ..infrastructure.diagnostics import start_if_requested  # noqa: PLC0415

    return start_if_requested(version)


def diagnostics_phase(line: str) -> None:
    """Record that the start reached *line*; does nothing unless the diagnostics are on."""
    from ..infrastructure.diagnostics import phase  # noqa: PLC0415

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
