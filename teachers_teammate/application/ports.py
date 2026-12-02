"""The collaborators a service branches on, as the narrowest shape it needs.

A service in this layer does not reach into ``infrastructure`` from a method body: what it needs
of a module comes in through its constructor, typed by one of these protocols.
``composition.py`` hands over the class of the running app; a test hands over a fake, instead of
patching a module path.

Each protocol names only what its callers ask.  The rest of that module — installs with their
own progress and errors, the machine facts of this process, the pure helpers on strings and
names — stays a module, and a service keeps importing it.

This module is a library of its own, below ``infrastructure`` (``teachers_teammate/BUILD``:
``ports_lib``), because an adapter names the ports it satisfies: the model port and the page ports
below are what the adapters of the text engines implement.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
import threading
from typing import TYPE_CHECKING, Any, Protocol

from ..domain.request_figures import RequestFigures

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import BaseModel

    from ..config import Config
    from ..domain.anonymization import AnonymizerConfig
    from ..domain.context_budget import ContextBudget
    from ..domain.credentials import KeyLocation
    from ..domain.document_state import StoredDocument
    from ..domain.document_texts import DocumentChange, DocumentTexts
    from ..domain.formatted_text import TextFormat
    from ..domain.hardware_profile import HardwareDetection, HardwareProfileSetting
    from ..domain.local_models import LocalModel
    from ..domain.model_catalog import ModelCategory, ModelUses
    from ..domain.model_fit import ModelRating
    from ..domain.model_listing import ModelListing
    from ..domain.ollama_discovery import DiscoveredServer
    from ..domain.ollama_snapshot import ServerSnapshot
    from ..domain.page_layout import PageReading
    from ..domain.page_preparation import PreparationRecipe, PreparedPage
    from ..domain.performance_estimate import TimeRange
    from ..domain.proofreading.compared_result import ComparedResult
    from ..domain.proofreading.option_marks import OptionMark
    from ..domain.proofreading.result import CorrectionOutcome, FailureKind, StepName
    from ..domain.proofreading.review import CorrectionReview
    from ..domain.stages import Stage
    from ..domain.system_facts import GpuInfo, GpuUsage, ServerActivity, SystemUsage
    from ..domain.teacher_work import TeacherWork
    from ..domain.text import Text
    from ..interfaces import AnonymizationMap, Anonymizer, Reporter
    from ..messages import Message
    from ..settings_schema import LoadedSettings


class OllamaServer(Protocol):
    """One Ollama server at an address: what it has, what it can do, and its models in memory.

    ``infrastructure/ollama_server_client.py`` realises it, one client per call: this port keeps
    nothing, so every ask sees what the server says now.  What the app remembers of a server —
    the answers, their age, what a model could do — is ``OllamaServerService``'s, which is what
    the rest of the app calls.  The address is an argument of every call, so no call works with
    a default address of this computer.
    """

    def snapshot(self, url: str, *, timeout: float | None = None) -> ServerSnapshot:
        """Return what the server at *url* has installed.

        *timeout* bounds the request (``None``: the client's own).  Blocking network call.
        """
        ...

    def capabilities(self, url: str, tag: str, *, timeout: float) -> frozenset[str] | None:
        """Return what *tag* can do at *url*, or ``None`` when the server cannot say."""
        ...

    def activity(self, url: str, model: str = "") -> ServerActivity:
        """Return what the server at *url* holds in memory."""
        ...

    def pull(
        self,
        url: str,
        tag: str,
        *,
        on_progress: Callable[[str, float, float], None] | None = None,
        stop: threading.Event | None = None,
    ) -> None:
        """Pull (download) *tag* from the server at *url*."""
        ...

    def unload(self, url: str, model: str) -> None:
        """Drop *model* out of the server's memory."""
        ...

    def warm_up(self, url: str, model: str, *, stop: threading.Event | None = None) -> float | None:
        """Load *model* at *url* with one tiny request and return how long loading took.

        ``None`` when the model was already in memory: its load time is then unknown, and a
        stored ``0`` would claim the model loads instantly.  Blocking network call.

        Raises:
            :exc:`~teachers_teammate.exceptions.OCRError`: the request failed.
            :exc:`~teachers_teammate.exceptions.RunStoppedError`: *stop* was set.
        """
        ...


class OllamaProgram(Protocol):
    """The Ollama program on this computer: whether it is there, and starting it.

    ``infrastructure/ollama_install.py`` realises it.  What a found program is offered for — a
    status line that starts it, a setup plan that warns about the disk its models go on — is
    ``OllamaServerService``'s policy.
    """

    def found(self) -> bool:
        """Return whether the Ollama program was found on this computer."""
        ...

    def can_start(self) -> bool:
        """Return whether the app can start it for the teacher on this platform.

        Windows and macOS, where the program is a tray app, an app bundle or a command that can
        serve, and WSL when the program found is the Windows tray app.
        """
        ...

    def start(self) -> None:
        """Start the program and return at once; it is detached, so it outlives the app.

        Does nothing when no program was found, or when the platform cannot start it (on Linux
        the server is a system service).  A program that was found but does not come up shows in
        the next status, which asks the address again.
        """
        ...

    def free_disk_gb(self) -> float | None:
        """Return the free space (GB) of the disk this computer's Ollama keeps its models on.

        ``None`` when no folder of that disk could be read.
        """
        ...


class ServerDiscovery(Protocol):
    """The Ollama servers this computer can see.

    ``infrastructure/ollama_discovery.py`` realises it.  It keeps nothing: what a hit means and
    which address is worth asking are the domain's rules.
    """

    def this_computer(self) -> list[DiscoveredServer]:
        """Return the servers that answer on this computer and on the Windows host of WSL."""
        ...

    def network(
        self,
        *,
        stop: threading.Event | None = None,
        on_found: Callable[[DiscoveredServer], None] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> list[DiscoveredServer]:
        """Ask the private network around this computer: blocking, and stoppable at any moment.

        Contacts up to 254 addresses per network card, so a caller runs it only on the teacher's
        request.  *on_found* is called once per hit and *on_progress* with ``(asked, total)``,
        both from worker threads.
        """
        ...


class OllamaClientFactory[C](Protocol):
    """Builds the Ollama client *C* of one address.

    *cancel_event* makes a waiting request abandonable, *timeout* bounds one that must answer,
    *stats_sink* is told what every chat request cost.  A service that only passes the client on
    takes it as ``object``: only the code that drives it knows its shape.
    """

    def __call__(
        self,
        url: str,
        *,
        cancel_event: threading.Event | None = None,
        timeout: float | None = None,
        stats_sink: Callable[[str, Any], None] | None = None,
    ) -> C: ...


class ProviderPlugins(Protocol):
    """The online AI services: asking one which models it serves.

    The counterpart of :class:`OllamaServer` for the vendors: ``LlmFactoryProviders`` implements
    it over the plug-in modules.  This is all the application asks an online service (a run
    builds its model through *ModelConnections*).  *api_key* is the key the app holds for that
    service (``""`` when it holds none), so the method reads no key of its own.  What a provider
    *is* needs no port: it is :data:`teachers_teammate.domain.providers.PROVIDERS`.
    """

    def models(self, provider: str, *, api_key: str) -> ModelListing:
        """Return the models of *provider*, and whether the list is live or built in."""
        ...


class Credentials(Protocol):
    """The API keys of the online AI services, as the parts that ask a service see them."""

    def key_for(self, provider: str) -> str | None:
        """Return the key *provider* sends to its service, or ``None`` when there is none."""
        ...


class LegacyKeyStore(Protocol):
    """The window store an earlier version kept a plain-text API key in.

    Read at each start for the providers' keys; a key found there is moved and the copy dropped.
    Nothing else reads it, and nothing writes to it.
    """

    def value(self, key: str, /) -> object:
        """Return what is stored under *key*, or ``None`` when nothing is."""
        ...

    def remove(self, key: str, /) -> None:
        """Forget what is stored under *key*."""
        ...


class SendingAnswers(Protocol):
    """The "don't ask again" answers before a run that sends content away: their fingerprints."""

    def remembered_fingerprints(self) -> frozenset[str]:
        """Return the remembered fingerprints (none when none can be read)."""
        ...

    def keep_fingerprints(self, fingerprints: Iterable[str]) -> None:
        """Keep exactly *fingerprints*.

        Raises:
            OSError: they could not be kept.
        """
        ...


class SettingsStore(Protocol):
    """The settings file a teacher saved."""

    def load(self, path: Path) -> LoadedSettings:
        """Return the settings *path* holds, and what was changed about them.

        Raises:
            ConfigFileParseError: the file cannot be read, or is not a settings file.
        """
        ...

    def save(self, path: Path, values: Mapping[str, object]) -> None:
        """Write *values* to *path* in one step.

        Raises:
            OSError: the file cannot be written.
        """
        ...

    def keep_broken_copy(self, path: Path) -> Path | None:
        """Copy the file at *path* beside itself and return the copy; ``None`` without a file.

        An existing copy is never replaced.

        Raises:
            OSError: the copy cannot be written.
        """
        ...


class SecretStore(Protocol):
    """Where the API keys are kept: the system's secret store, else the app's own key file."""

    def location(self) -> KeyLocation:
        """Return where a key saved now would be kept."""
        ...

    def get(self, env_key: str) -> str:
        """Return the stored key for *env_key* (``""`` when there is none)."""
        ...

    def set(self, env_key: str, value: str) -> KeyLocation:
        """Store *value* for *env_key* and return where it ended up.

        Raises:
            OSError: the key could not be kept anywhere.
        """
        ...

    def remove(self, env_key: str) -> None:
        """Forget the key for *env_key* wherever it is kept.

        Raises:
            OSError: a plain copy of the key could not be deleted.
        """
        ...

    def migrate(self, env_key: str, legacy: LegacyKeyStore | None = None) -> None:
        """Move a key *legacy* still holds where a key is kept now, then drop it there."""
        ...


class RunActivity(Protocol):
    """The run in progress, as the parts of the app that must wait for it see it.

    ``RunService`` implements it: anything that writes the files a run is writing asks first.
    """

    def busy(self) -> bool:
        """Return whether a run is going in this process."""
        ...


class InstalledModelFiles(Protocol):
    """What a reader and a page preparation ask of the model files: is a model there, and where.

    ``onnx/store.py:ModelStore`` realises it.
    """

    def is_installed(self, model: LocalModel) -> bool:
        """Return whether every file of *model* is there."""
        ...

    def file(self, model: LocalModel, name: str) -> Path:
        """Return the file *name* of *model*."""
        ...


class ModelFiles(Protocol):
    """The folder of downloaded model files, and the download into it.

    ``onnx/store.py:ModelStore`` realises it.  What a service asks of the files — are they there,
    does the app carry them itself, put them there — is the whole of this port.
    """

    def root(self) -> Path:
        """Return the folder the downloaded model files live in."""
        ...

    def missing(self, models: Iterable[LocalModel]) -> list[LocalModel]:
        """Return the models of *models* that are not installed."""
        ...

    def is_bundled(self, models: Iterable[LocalModel]) -> bool:
        """Return whether the app carries *models* itself, so they need no download."""
        ...

    def download(
        self,
        models: Iterable[LocalModel],
        *,
        on_progress: Callable[[int, int], None] | None = None,
        cancel: threading.Event | None = None,
    ) -> None:
        """Download what is missing of *models*, checking every file against its pin.

        Raises:
            ModelDownloadCancelledError: when *cancel* is set (no partial file is kept).
            ModelDownloadError: for any other failure, with a sentence a teacher can act on.
        """
        ...


class AddonPackages(Protocol):
    """The add-on packages folder: what it holds, and the installs into it.

    ``pip_addons.py:PipAddons`` realises it: the folder, the staged installs and the pip that
    fills them are one adapter, so a service asks about an add-on and installs one through the
    same object, and never starts a subprocess itself.
    """

    def packages_dir(self) -> Path:
        """Return the folder the add-on packages are installed into."""
        ...

    def outdated(self) -> bool:
        """Return whether an app update left add-ons that wait for *Update add-ons*."""
        ...

    def in_folder(self, distribution: str) -> bool:
        """Return whether *distribution* is installed as an add-on."""
        ...

    def restart_needed(self) -> bool:
        """Return whether an install waits for the next start (``packages.pending/``)."""
        ...

    def pending(self) -> list[str]:
        """Return the names of the packages that wait for the next start."""
        ...

    def waits_for_restart(self, distribution: str) -> bool:
        """Return whether *distribution* is installed but waits for the next start."""
        ...

    def importable(self, modules: Iterable[str]) -> frozenset[str]:
        """Return the dotted *modules* that can be imported now.

        The import caches are refreshed first: a package installed while the app runs is
        otherwise reported missing until the next start.
        """
        ...

    def install(self, addon: str, progress_cb: Callable[[str], None]) -> None:
        """Install *addon* into the packages folder with the bundled pip.

        Raises:
            AddonInstallError: with the sentence a teacher reads for the failed install.
        """
        ...

    def install_packages(self, packages: list[str], progress_cb: Callable[[str], None]) -> None:
        """Install arbitrary pip *packages* into the packages folder."""
        ...

    def update(self, progress_cb: Callable[[str], None]) -> None:
        """Install the add-ons again with the versions this build of the app carries.

        Slow (downloads): the caller runs it on a background thread, and only after the teacher
        asked for it.

        Raises:
            OSError: if the packages directory cannot be written.
            RuntimeError: if pip fails for an add-on, or this is not the installed app.
        """
        ...

    def license(self, package: str) -> str | None:
        """Return the license of an add-on's *package*, or ``None`` when no list knows it."""
        ...

    def clear_stale(self, addon: str) -> None:
        """Evict the import caches a failed import of *addon* left behind."""
        ...


class HardwareProbe(Protocol):
    """This computer: its graphics cards and the memory a model has to fit into."""

    def gpus(self) -> Sequence[GpuInfo]:
        """Return the graphics cards of this computer."""
        ...

    def apple_unified_memory_gb(self) -> float | None:
        """Return the shared memory of an Apple Silicon computer, or ``None``."""
        ...

    def system_memory_gb(self) -> float | None:
        """Return the main memory of this computer, or ``None`` when it cannot be read."""
        ...

    def available_memory_gb(self) -> float | None:
        """Return the main memory free right now, or ``None`` when it cannot be read."""
        ...

    def gpu_usage(self) -> GpuUsage | None:
        """Return how busy the first graphics card is, or ``None`` when it cannot be read."""
        ...

    def system_usage(self) -> SystemUsage | None:
        """Return the processor load and main memory in use, or ``None`` when unreadable."""
        ...


class NameModels(Protocol):
    """Name detection's spaCy models: which are installed, and loading one."""

    def installed(self) -> list[str]:
        """Return the sorted names of the installed spaCy models, or ``[]`` without spaCy."""
        ...

    def anonymizer(self, language: str, config: AnonymizerConfig | None = None) -> Anonymizer:
        """Return an anonymizer for *language*, loaded from the models *config* names."""
        ...


class ReleaseFeed(Protocol):
    """Where the newest published release of this project is read."""

    def latest(self) -> tuple[str, str]:
        """Return the ``(tag, url)`` of the newest release, or raise the failure of the ask."""
        ...


class RunSession(RunActivity, Protocol):
    """What a comparison does to the run: it counts as one while it asks a model."""

    def running(self) -> AbstractContextManager[None]:
        """Count the caller as a run for as long as the block lasts."""
        ...


class CompareResults(Protocol):
    """The stored answers of the comparison: one per text and model, on disk.

    ``CompareStore`` implements it.  A comparison reads what an earlier one stored, so a model
    the teacher tries again costs no request; the analysed result is never logged and never
    leaves the cache the retention already empties.
    """

    def results(self, text_sha: str) -> dict[str, ComparedResult]:
        """Return every stored answer about the text *text_sha*, by the name of its file.

        A model that answered twice has two entries: ``key`` and ``key~2``.
        """
        ...

    def load(self, text_sha: str, key: str, repeat: int = 0) -> ComparedResult | None:
        """Return the stored answer of the settings *key* and its run *repeat* about the text."""
        ...

    def save(self, result: ComparedResult) -> None:
        """Write *result*, replacing a stored answer of the same settings, text and run.

        Raises:
            OSError: the file cannot be written; the caller shows the model as failed.
        """
        ...


class MarkedDocument(Protocol):
    """What finding task text reads of one stored document, and nothing more.

    ``domain.document_state.DocumentState`` satisfies it; this layer sees only the fields the
    detection needs, so the cache's own type stays in the cache.
    """

    @property
    def source_hash(self) -> str:
        """Return the content hash of the document: the key of the teacher's work on it."""

    @property
    def reading(self) -> str:
        """Return the reading: the text as the reader left it."""

    @property
    def text_format(self) -> str:
        """Return the notation ``reading`` is written in."""

    @property
    def task_marks(self) -> tuple[str, ...]:
        """Return the passages the document is marked with."""


class TaskTextStore(Protocol):
    """The store of a queue's documents, as finding their printed text reads and writes it.

    ``infrastructure.state_repository.StateRepository`` implements it.
    """

    def load_valid(self, input_file: Path) -> MarkedDocument | None:
        """Return the stored document of *input_file*, and ``None`` when there is none."""

    def add_task_passages(self, input_file: Path, passages: Sequence[str]) -> bool:
        """Store *passages* with *input_file*; return whether any of them was new."""


class WorkLookup(Protocol):
    """The teacher's work, as finding task text reads it: their "not task" entries.

    ``infrastructure.teacher_work_store.TeacherWorkStore`` implements it.
    """

    def load(self, source_hash: str) -> TeacherWork | None:
        """Return the teacher's work on the document *source_hash*, or ``None`` without any."""


class DocumentStore(Protocol):
    """The one door to a document's stored texts: the cache's results and the teacher's work.

    ``infrastructure.document_store.FileDocumentStore`` implements it over a ``StateRepository``
    and a ``TeacherWorkStore``.  ``load`` is what a reader asks; ``change`` takes a document's
    texts, returns what the event left and stores both files it changed, so the events of
    ``domain/document_texts`` have one caller and the work store one lock order.
    """

    def load(self, source: Path, *, results_only: bool = False) -> StoredDocument | None:
        """Return what the two stores hold of *source*, or ``None`` when they hold nothing.

        A document the cache holds no result for is still one the teacher worked on: they typed
        its transcription before the pages were read, and the queue lists it for that.  Finding
        that work reads the whole file for its hash, so a reader that needs a result passes
        *results_only* and gets ``None`` for such a document.
        """

    def change(
        self, source: Path, change: Callable[[DocumentTexts], DocumentTexts | DocumentChange]
    ) -> DocumentChange | None:
        """Return what *change* left of *source*, and store the work and the cache it changed.

        *change* is one of the events of ``domain/document_texts``.  It runs on the texts of the
        work the store holds under its lock, so what it decides and what it writes see one state.
        The work is written first; the cache after it, from the difference of the answer.  A cache
        write that fails is logged there and its outcome says ``NOT_CARRIED``.

        Raises:
            OSError: the work cannot be written; the caller tells the teacher.
            WorkTooNewError: the work file is of a newer version; it is left as it is.
        """

    def forget_from_stage(self, source: Path, stage: Stage | str) -> bool:
        """Drop what an explicit re-run of *stage* takes, from the work and from the cache.

        The teacher confirmed losing their part of that stage, so it goes first and the cache
        after it: a reset that fails leaves the part gone, which is what the run then replaces.

        Returns:
            ``False`` when the teacher's work could not be dropped; nothing was reset then, so
            the document stays as it was.

        Raises:
            OSError: the cache could not be reset; the caller tells the teacher.
        """


class OptionMarks(Protocol):
    """The teacher's verdicts on compared changes: one file per text, in the data root.

    ``OptionMarkStore`` implements it.  A mark is the teacher's work and can never be made again,
    so it does not go into the cache with the answers it judges.
    """

    def marks(self, text_sha: str) -> tuple[OptionMark, ...]:
        """Return the verdicts about the text *text_sha*: none when nothing is stored."""
        ...

    def save(self, text_sha: str, marks: tuple[OptionMark, ...]) -> None:
        """Write *marks* as the verdicts about the text *text_sha*; none deletes the file.

        Raises:
            OSError: the file cannot be written; the caller tells the teacher.
        """
        ...


class ProofreadAnswer(Protocol):
    """One text's answer, as a comparison reads it: the texts, the review and what went wrong.

    ``workflow/proofread_text.py``'s outcome satisfies it, and this layer sees only this much of
    it: what a comparison says about an answer, and nothing about how it was made.  Its members
    are read-only, because the outcome is a value: nothing below writes into an answer.
    """

    @property
    def outcome(self) -> CorrectionOutcome:
        """The corrector's answer as it came back: the failure flags are read here."""
        ...

    @property
    def text(self) -> str:
        """The answer, with the real names back."""
        ...

    @property
    def review(self) -> CorrectionReview | None:
        """The explanations, with the real names back, or ``None`` when they were dropped."""
        ...

    @property
    def stored_warning(self) -> str:
        """What a stored result keeps of the answer: its warning and names left hidden."""
        ...

    @property
    def names_hidden(self) -> int:
        """How many places were hidden before the request; ``0`` when nothing was sent hidden."""
        ...


class ProofreadingUnit(Protocol):
    """One text, proofread: hide its names, answer, put the names back."""

    def __call__(
        self,
        text: str,
        text_format: TextFormat,
        *,
        name: str = "",
        passages: Sequence[str] = (),
        not_task: Sequence[str] = (),
        stop_requested: Callable[[], bool] | None = None,
    ) -> ProofreadAnswer:
        """Proofread *text* and return its answer with the names restored.

        A passage of *passages* is printed text, not the student's writing: it is not sent and
        comes back as it stands.  A line of *not_task* is proofread although a passage covers it.
        """
        ...


class ProofreadUnitBuilder(Protocol):
    """Builds the unit that proofreads one text with one model: a run's, or a comparison's."""

    def __call__(
        self, config: Config, *, reporter: Reporter, stop_event: threading.Event | None = None
    ) -> ProofreadingUnit:
        """Return the unit of *config*, writing its narrative and its warnings to *reporter*.

        Setting *stop_event* abandons the request that is waiting, which raises
        :exc:`~teachers_teammate.exceptions.RunStoppedError`.
        """
        ...


class ModelAdvice(Protocol):
    """What this computer makes of a model: the profile it is rated against, and the rating.

    ``ModelRecommendationService`` implements it.  A comparison reads the ratings it already
    worked out on the GUI thread, and classifies the models it lists only off that thread.
    """

    def cached_hardware_profile(
        self, setting: HardwareProfileSetting, ollama_url: str
    ) -> HardwareDetection | None:
        """Resolve *setting* without probing this computer, or ``None`` while it is unknown."""
        ...

    def classify_ollama_models(
        self, tags: Sequence[str], ollama_url: str, *, cached_only: bool = False
    ) -> dict[str, ModelUses | None]:
        """Return what each Ollama model tag may be used for, ``None`` when it is unknown."""
        ...

    def rate_for(
        self,
        tags: Sequence[str],
        task: ModelCategory,
        detection: HardwareDetection | None,
        setting: HardwareProfileSetting,
        ollama_url: str,
        *,
        cached_only: bool = False,
    ) -> list[ModelRating]:
        """Return a :class:`~teachers_teammate.domain.model_fit.ModelRating` per tag."""
        ...


class PageTimes(Protocol):
    """What this computer measured on a server: the seconds a page takes with a model.

    ``SpeedEstimateService`` implements it.  A comparison asks it for the models it lists, so a
    row says how long a text will take before the teacher starts it.
    """

    def page_times(
        self,
        tags: Sequence[str],
        category: ModelCategory,
        ollama_url: str,
        *,
        hardware: HardwareDetection | None = None,
        words: int = ...,
    ) -> dict[str, TimeRange]:
        """Return the measured seconds of *words* words of *tags*, keyed by tag.

        A model that was never measured is left out.
        """
        ...


class ProviderCatalogue(Protocol):
    """The models to choose from: what is installed or listed, and whether a key is there.

    ``ProviderService`` implements it.  ``get_cached_models`` is the list the app already holds,
    which a window reads; ``list_provider_models`` may ask the provider, off the GUI thread.
    """

    def list_providers(self) -> list[str]:
        """Return the available LLM providers."""
        ...

    def list_provider_models(self, provider: str, *, base_url: str = "") -> list[str]:
        """Return the models of *provider*, asking for them when the held list has expired."""
        ...

    def get_cached_models(self, provider: str, *, base_url: str = "") -> list[str] | None:
        """Return the model list of *provider* the app holds, or ``None`` when it holds none."""
        ...

    def provider_key_missing(self, provider: str) -> bool:
        """Return whether *provider* needs an API key the app has none of."""
        ...

    def missing_provider_package(self, provider: str) -> str | None:
        """Return the package *provider* needs but the app cannot import, else ``None``."""
        ...


# ── The text engines: the connection to a model, and the page ports ──────────


@dataclass(frozen=True)
class StepRequest:
    """One request of one step: the messages, the answer shape, and how to send it."""

    step: StepName
    system: str
    user: str
    schema: type[BaseModel] | None = None
    """The answer shape of a structured step; ``None`` asks for plain text."""
    temperature: float = 0.0
    think: bool | str = False
    options: tuple[tuple[str, float], ...] = ()
    """Sampling values besides the temperature (the step's profile); empty: the tag decides."""
    answer_factor: float = 1.0
    """How long the answer is compared with the request: the window check and the timeout."""
    answer_tokens: int | None = None
    """How many tokens the answer may take; ``None`` — as many as the request, which is the
    proofreading shape.  A content review passes a short fixed allowance."""
    deadline: float | None = None
    """How long the whole answer may take, in seconds; ``None`` lets it take the timeout's time.

    A run sends none: a model that keeps writing is bounded by the step's own timeout and the
    teacher's *stop now*.  An evaluation tool sets one, so a model that does not stop costs
    seconds instead of a wait.
    """
    timeout: float | None = None
    """How long to wait for the first token, in seconds; ``None`` takes the connection's own."""
    repairable: bool = True
    """Whether an answer that does not match the schema is worth one repair request."""


@dataclass(frozen=True)
class PortAnswer:
    """What one request returned: the answer, how it ended, and what it cost."""

    raw: str = ""
    """The answer text, as the model wrote it (empty when it wrote nothing usable)."""
    failure: FailureKind = ""
    cause: Message | None = None
    """Why a ``transport`` request never got an answer: the message the error was raised with.

    The connection does not word it.  The step that sent the request says what failed — the
    proofreading, the content review — so a failure is named by the one that knows what it was
    for, and a log line or a stored warning never carries a foreign error's own words.
    """
    error: str = ""
    """For ``invalid``, the reason to quote back to the model; for ``truncated``, why the answer
    is unusable; for ``transport``, the complete warning when the sender has one — a step an
    experiment deliberately did not send — and ``""`` when *cause* is to be worded."""
    parsed: object | None = None
    """The answer the provider already validated, when it did; the runner uses it as it is."""
    figures: RequestFigures = field(default_factory=RequestFigures)
    """What the request cost, as the server reported it.  An answer the server cut off at its
    limit carries that request's own counts — the server reported them.  One that never came
    back carries the seconds it waited and no counts."""


class ModelPort(Protocol):
    """One connection to a model, as the steps of an exchange see it."""

    def ask_text(self, req: StepRequest) -> PortAnswer:
        """Send *req* and return the plain-text answer."""
        ...

    def ask_structured(self, req: StepRequest) -> PortAnswer:
        """Send *req* and return the answer to its schema."""
        ...

    def window(self) -> ContextBudget | None:
        """Return the context window this port enforces, or ``None`` when the provider does."""
        ...


class ModelConnections(Protocol):
    """The connections to the models of one run or one comparison, opened per model and stage.

    The adapter carries what every connection of that run shares — the server's client, the stop
    that abandons a request, the sink its figures are collected in — so a step asks for its own
    connection instead of building one, and building one contacts no server.
    """

    def open(self, provider: str, model: str, *, window: int, temperature: float) -> ModelPort:
        """Return the connection to *model* on *provider*.

        *window* is the context window a local model is asked for and checked against; a provider
        that manages its own window ignores it.  *temperature* is the one this stage's requests
        use, so two stages that ask differently get two connections.
        """
        ...


class NameHider(Protocol):
    """The names of a text hidden before it is sent, and put back into the answer."""

    def anonymize(self, text: str) -> tuple[str, AnonymizationMap]:
        """Return *text* with its names replaced by placeholders, and the map back."""
        ...

    def restore(self, text: str, mapping: AnonymizationMap) -> str:
        """Return *text* with the placeholders of *mapping* replaced by the names again."""
        ...


class PagePreparer(Protocol):
    """The preparation of a page before it is read: one recipe, one image, one prepared page."""

    def prepare(self, image: Path, recipe: PreparationRecipe) -> PreparedPage:
        """Return the page to read and the steps that were applied to it."""
        ...


class PageReader(Protocol):
    """One reading engine: a prepared page in, the text it holds and where that text sits."""

    def read(self, image: Path, *, language: str) -> PageReading:
        """Return the page's text and the lines it stands on.

        ``language`` has no default: what a page is read as is the teacher's choice, and no
        engine may stand in for it.

        Raises:
            OCRError: the engine could not read the page.
        """
        ...


class NotationReader(Protocol):
    """One reading engine's notation: the pages as the app's text, an answer tidied for reading."""

    def pages(self, pages: Sequence[str], *, label_pages: bool = True) -> Text:
        """Return the cleaned output of *pages* as one canonical :class:`Text`.

        *label_pages* prefixes multi-page text with ``Page N:`` lines, the run's own format.
        """
        ...

    def normalize(self, answer: str, *, text_format: TextFormat, source: str) -> str:
        """Return a proofreading *answer* in the notation of the text *source* it answers.

        Cleaned of reasoning blocks, control tokens and a wrapping fence; a Markdown answer is
        written back canonically, and markup a model added to a plain *source* is dropped.
        """
        ...
