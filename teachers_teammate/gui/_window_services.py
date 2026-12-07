"""What each window is handed: the services it asks, and nothing else.

A window and its controllers take one of these groups instead of ``AppServices``, so a test hands
a window exactly what it uses and the window cannot reach for a service it never asked for.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..application.ai_resources import (
    AddonService,
    OllamaServerService,
    ProviderModels,
    ProviderService,
    ReaderService,
    SetupService,
)
from ..application.anonymization import AnonymizationService
from ..application.compare_candidates import ComparisonCandidates
from ..application.data_flow import DataFlowService
from ..application.documents import DocumentCommands, DocumentQueries, ExportService
from ..application.engines import PagePreview
from ..application.model_comparison import ModelComparisonService
from ..application.ports import RunActivity
from ..application.releases import ReleaseService
from ..application.run import RunChecks, RunService
from ..application.sending_answers import SendingAnswersService
from ..application.settings import SettingsService
from ..application.stored_results import StoredResults
from ..settings_schema import LogDetail
from ._ai_services import AiServices


@dataclass(frozen=True)
class PageServices:
    """What the Settings window and the Setup Assistant are handed: the services their pages ask."""

    ai: AiServices
    """The AI services its pages list, their keys, and what a model is rated for."""
    reader: ReaderService
    """Text recognition: the engines, their models, and the reader's model files."""
    anonymization: AnonymizationService
    """Personal-info removal: the spaCy models, the anonymizer cache and its texts."""
    addons: AddonService
    """The optional packages: what is installed, and the installs the pages start."""
    ollama: OllamaServerService
    """The Ollama server: where it runs, its status and its models."""
    setup: SetupService
    """What the Setup Assistant asks the computer, and the settings file of a first start."""
    stored: StoredResults
    """The results kept for earlier runs: how much they take, and deleting them."""
    activity: RunActivity
    """Whether a run is going, which a page that writes asks before it starts."""


@dataclass(frozen=True)
class PanelServices:
    """What the batch panel asks of the app."""

    data_flow: DataFlowService
    """Where each step of a run takes place, and what every step would use."""
    run_checks: RunChecks
    """What a run and a single stage ask before they start."""
    providers: ProviderService
    """The LLM providers: what each is, and what it needs."""
    models: ProviderModels
    """The models each provider offers, and the list kept for an online one."""


@dataclass(frozen=True)
class RunStartServices:
    """What starting a run asks: the files, the queue, the checks and the writes."""

    run: RunService
    """The run: the files it is given and the summary it leaves."""
    run_checks: RunChecks
    """What a run and a single stage ask before they start."""
    documents: DocumentQueries
    """What the store says about a document."""
    commands: DocumentCommands
    """The writes: the teacher's texts and decisions."""
    data_flow: DataFlowService
    """Where each step of a run takes place, and what every step would use."""


@dataclass(frozen=True)
class WindowServices:
    """What the main window and its controllers ask of the app."""

    ai: AiServices
    """The AI services, their keys, where they run, and what a model is rated for."""
    pages: PageServices
    """What the Settings window and the Setup Assistant are handed."""
    run: RunService
    """The run: the files it is given, whether it is busy, and the summary it leaves."""
    run_checks: RunChecks
    """What a run and a single stage ask before they start."""
    documents: DocumentQueries
    """What the store says about a document."""
    commands: DocumentCommands
    """The writes: the teacher's texts and decisions."""
    export: ExportService
    """The Word file, the text file and the text for the clipboard."""
    comparison: ModelComparisonService
    """Comparing writing models on one document: its text, each answer, the differences."""
    compare_candidates: ComparisonCandidates
    """The writing models a comparison can ask, and what this computer makes of each."""
    page_preview: PagePreview
    """What the image preparation does to the first page of a file."""
    releases: ReleaseService
    """This project's releases: which one is newer than this build, if any."""
    sending_answers: SendingAnswersService
    """The "don't ask again" answers before a run that sends content away."""
    settings: SettingsService
    """The settings file a teacher saved: what it holds, and writing it back."""
    log_folder: Callable[[], Path]
    """The folder of the log, which Help → Open Log Folder shows."""
    log_detail: Callable[[LogDetail], object]
    """Makes the log hold the detail the settings file names, unless a flag of the start did."""


def panel_services(services: WindowServices) -> PanelServices:
    """Return what the batch panel asks, taken from the window's own groups."""
    return PanelServices(
        data_flow=services.ai.data_flow,
        run_checks=services.run_checks,
        providers=services.ai.providers,
        models=services.ai.models,
    )


def run_start_services(services: WindowServices) -> RunStartServices:
    """Return what starting a run asks, taken from the window's own groups."""
    return RunStartServices(
        run=services.run,
        run_checks=services.run_checks,
        documents=services.documents,
        commands=services.commands,
        data_flow=services.ai.data_flow,
    )
