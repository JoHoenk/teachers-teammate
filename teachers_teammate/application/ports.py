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
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

from ..domain.ollama_discovery import WaitDetail
from ..domain.request_figures import RequestFigures
from ..domain.run_summary import FileOutcome, KeepAwakeState

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import BaseModel

    from ..config import Config, OcrConfig
    from ..domain.anonymization import AnonymizationMap, AnonymizerConfig
    from ..domain.context_budget import ContextBudget
    from ..domain.credentials import KeyLocation
    from ..domain.data_location import SentRecord
    from ..domain.document_state import (
        CorrectionRecord,
        DocumentState,
        OcrResult,
        PreviewRecord,
        StoredDocument,
    )
    from ..domain.document_texts import DocumentChange, DocumentTexts
    from ..domain.evaluation import EvaluationOutcome
    from ..domain.formatted_text import TextFormat
    from ..domain.hardware_profile import HardwareDetection, HardwareProfileSetting
    from ..domain.input_payload import InputPayload
    from ..domain.local_models import LocalModel
    from ..domain.model_catalog import ModelCategory, ModelUses
    from ..domain.model_fit import ModelRating
    from ..domain.model_listing import ModelListing
    from ..domain.ollama_discovery import DiscoveredServer
    from ..domain.ollama_snapshot import ServerSnapshot
    from ..domain.output_document import OutputDocument
    from ..domain.page_layout import PageReading
    from ..domain.page_preparation import PreparationRecipe, PreparedPage
    from ..domain.pdf_text_layer import PdfTextLayerMode
    from ..domain.performance_estimate import TimeRange
    from ..domain.proofreading.compared_result import ComparedResult
    from ..domain.proofreading.option_marks import OptionMark
    from ..domain.proofreading.result import CorrectionOutcome, FailureKind, StepName
    from ..domain.proofreading.review import CorrectionReview
    from ..domain.speed_records import RunSample, SampleKey
    from ..domain.stages import Stage
    from ..domain.storage import StorageRoot
    from ..domain.system_facts import GpuInfo, GpuUsage, ServerActivity, SystemUsage
    from ..domain.task_text import TaskTextFound
    from ..domain.teacher_work import TeacherWork
    from ..domain.text import Text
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
    """Builds the Ollama client *C* of one address: the app's one client factory.

    ``OllamaClient`` is the only implementation and the root hands the class itself to everything
    that asks, so no second protocol names a factory.  A caller names the part of the client it
    drives: :class:`RunClient` for a run, ``OllamaClient`` for the server adapter.  A run builds a
    client per start rather than taking one, because the stop event and the statistics sink it
    puts in the client are the run's own and exist only once it runs.

    *cancel_event* makes a waiting request abandonable, *timeout* bounds one that must answer,
    *stats_sink* is told what every chat request cost.
    """

    def __call__(
        self,
        url: str,
        *,
        cancel_event: threading.Event | None = None,
        timeout: float | None = None,
        stats_sink: Callable[[str, Any], None] | None = None,
    ) -> C: ...


class RunClient(Protocol):
    """The part of an Ollama client a run drives: the model check and the two sinks.

    ``infrastructure/ollama_client.py:OllamaClient`` implements it, built through
    ``OllamaClientFactory``.  A run asks the server whether the model that reads its pages is
    there; the two sinks say what a request is waiting for and when its answer began.
    """

    #: Told how a request waits: the server is loading a model, or busy with another one.
    detail_sink: Callable[[Any], None] | None
    #: Called when a request's first token arrives: the run's clock starts there.
    first_token_sink: Callable[[], None] | None

    def check_model(self, model_name: str, reporter: Reporter) -> None:
        """Raise when *model_name* is not on the server, and warn when it is not vision-capable."""


class RequestStats(Protocol):
    """What the server reported about one request: its tokens, its seconds, and why it ended.

    ``infrastructure/ollama_request.py:ChatStats`` implements it.  A run turns a step's reports
    into a speed sample; what the figures are *called* is the adapter's, and the app only reads
    them.
    """

    @property
    def prompt_eval_count(self) -> int:
        """Tokens of the request the server read."""
        ...

    @property
    def eval_count(self) -> int:
        """Tokens of the answer it wrote."""
        ...

    @property
    def load_duration(self) -> int:
        """Nanoseconds it spent loading the model; near zero when it was already in memory."""
        ...

    @property
    def prompt_eval_duration(self) -> int:
        """Nanoseconds it spent reading the request."""
        ...

    @property
    def eval_duration(self) -> int:
        """Nanoseconds it spent writing the answer."""
        ...

    @property
    def waited(self) -> bool:
        """The request waited behind another model, so ``load_duration`` counts that wait too."""
        ...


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

    def anonymizer(self, language: str, config: AnonymizerConfig | None = None) -> NameHider:
        """Return an anonymizer for *language*, loaded from the models *config* names."""
        ...

    def install(self, model: str, target: Path, progress: Callable[[str], None]) -> None:
        """Download *model* into *target*, reporting *progress* as it goes."""
        ...


#: Reads the newest published release of this project: its ``(tag, url)``, or the failure of the
#: ask.  One call with no policy around it, so it is a callable the root passes in.
NewestRelease = Callable[[], "tuple[str, str]"]

#: Asks the system to stay awake until the returned block ends, and yields whether it agreed.
KeepAwake = Callable[[str], AbstractContextManager[bool]]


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


class WorkLookup(Protocol):
    """The teacher's work: their "not task" entries, and the folder it is kept in.

    ``infrastructure.teacher_work_store.TeacherWorkStore`` implements it.  A run and the task-text
    pass read one document's work; a reader that changes it writes through here; *Delete stored
    results* asks for the folder, because the work is the one thing that only goes when the
    teacher says so by name.
    """

    @property
    def root(self) -> Path:
        """Return the folder this store keeps its files in."""
        ...

    def load(self, source_hash: str) -> TeacherWork | None:
        """Return the teacher's work on the document *source_hash*, or ``None`` without any."""

    def update(
        self, source_hash: str, name: str, change: Callable[[TeacherWork], TeacherWork]
    ) -> TeacherWork:
        """Apply *change* to the work of *source_hash* and store the result."""


class DocumentStore(Protocol):
    """The one door to a document's stored texts: the cache's results and the teacher's work.

    ``infrastructure.document_store.FileDocumentStore`` implements it over a ``DocumentCache``
    and a ``WorkLookup``.  ``load`` is what a reader asks; ``change`` takes a document's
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

    `application/engines/_proofread_text.py`'s outcome satisfies it, and this layer sees only this
    much of it: what a comparison says about an answer, and nothing about how it was made.  Its
    members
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


class Corrector(Protocol):
    """Proofreads and corrects extracted text.

    The app's implementation is
    :class:`~teachers_teammate.application.engines.ExchangeCorrector`, which runs an exchange over
    a model port; :class:`~teachers_teammate.application.engines.ChunkingCorrector` wraps it so a
    long text goes out in pieces.  A corrector that
    can only carry so much text per request says how much (:meth:`max_text_chars`); one that sends
    any length keeps the defaults.
    """

    def correct(
        self, transcription: str, language: str, *, text_format: TextFormat
    ) -> CorrectionOutcome:
        """Return the proofreading result: corrected text, review and warning.

        On success, :attr:`CorrectionOutcome.review` holds the per-change explanations and
        the unclear expressions; it is ``None`` in corrections-only mode.  A partial answer — a
        corrections-only fallback, a piece whose explanations are missing — is a result whose
        :attr:`CorrectionOutcome.warning` says so.  An answer that cannot be used is an outcome
        with :attr:`CorrectionOutcome.failed` set: the unchanged text and the reason.

        Raises:
            :exc:`~teachers_teammate.exceptions.StageError`: when a request never reached the
                model, so no proofread text exists.  The caller ends the file.

        Args:
            transcription: Text to proofread.
            language: Language of the text.
            text_format: Notation of *transcription*.  ``"markdown"`` text uses ``~~crossed out~~``
                and ``<sup>inserted</sup>`` marks that the implementation should explain
                to the model and keep intact.

        Returns:
            A :class:`~...domain.proofreading.result.CorrectionOutcome`.
        """
        ...

    def max_text_chars(
        self,
        language: str,  # noqa: ARG002  # interface parameter; unbounded by default
        *,
        text_format: TextFormat,  # noqa: ARG002  # interface parameter
    ) -> int | None:
        """Return how many characters of *language* text one request carries, ``None`` for any.

        ``None`` means the connection brings a window large enough for any text (an online
        provider), so nothing is split.
        """
        return None

    def pieces(
        self,
        text: str,  # noqa: ARG002  # interface parameter; one request by default
        language: str,  # noqa: ARG002  # interface parameter
        *,
        text_format: TextFormat,  # noqa: ARG002  # interface parameter
    ) -> int | None:
        """Return how many requests proofreading *text* takes, ``None`` when it goes out whole.

        The one place that counts, so the console line and the run cannot disagree; a corrector
        that splits answers with the number of non-blank pieces, because a blank one is not sent.
        """
        return None


class Evaluator(Protocol):
    """Assesses the quality of corrected OCR text.

    The app's implementation is
    :class:`~teachers_teammate.application.engines.PortEvaluator`, which asks over the run's
    connection to a model.
    """

    def evaluate(
        self, corrected: str, language: str, *, text_format: TextFormat
    ) -> EvaluationOutcome:
        """Return the review, with a warning when it could not be written or cover the whole text.

        A review that failed has no text and a warning: the file is saved all the same.

        Args:
            corrected: The corrected text to assess.
            language: Language of the text.
            text_format: Notation of *corrected* (see :class:`Corrector`).

        Returns:
            An :class:`~...domain.evaluation.EvaluationOutcome`.
        """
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


# ── The run's stores, its inputs and its outputs ─────────────────────────────


class DocumentCache(Protocol):
    """One output folder's stored documents: what a run stored for each file, and under what.

    ``infrastructure.state_repository.StateRepository`` implements it.  Every write returns the
    record as it is stored, so a caller works on the state the next step reads.  A run's steps
    write through it, and so does the window: the queue, the Check tab and the teacher's own
    writes reach a document's state through this one port.
    """

    def load_valid(self, input_file: Path) -> DocumentState | None:
        """Return the stored record of *input_file*, or ``None`` when it does not describe it."""
        ...

    def locked(self, input_file: Path) -> threading.RLock:
        """Return the lock every write of *input_file*'s record takes.

        Held around a read, a decision and its writes, it keeps a run from storing an answer in
        between.
        """
        ...

    def invalidate_from_stage(self, input_file: Path, stage: str) -> DocumentState | None:
        """Drop what an explicit re-run of *stage* replaces, and return the stored record."""
        ...

    def reset_correction(self, input_file: Path, state: DocumentState) -> DocumentState | None:
        """Reset the stored proofreading, as a fix that carried it over nothing leaves it.

        Returns:
            The stored state, or ``None`` when another answer was stored since *state* was read.
        """
        ...

    def carry_correction(
        self,
        input_file: Path,
        state: DocumentState,
        *,
        corrected: str,
        review: dict | None,
        source_hash: str,
    ) -> DocumentState | None:
        """Store a proofreading a reading fix carried over to the new transcription.

        Returns:
            The stored state, or ``None`` when another answer was stored since *state* was read.
        """
        ...

    def add_task_passages(self, input_file: Path, passages: Sequence[str]) -> bool:
        """Store *passages* with *input_file*; return whether any of them was new."""
        ...

    def load_or_create(self, input_file: Path, source_hash: str) -> DocumentState:
        """Return what is stored for *input_file*, or an empty record for it."""
        ...

    def reconcile(
        self,
        input_file: Path,
        state: DocumentState,
        *,
        source_hash: str,
        stale_stage: Stage | None,
        preview_config_hash: str,
    ) -> DocumentState:
        """Store *state* with the stage the current settings read again cleared from it."""
        ...

    def record_preview_artifact(
        self, input_file: Path, state: DocumentState, record: PreviewRecord
    ) -> DocumentState:
        """Store where the pages of *input_file*'s preview are, and under which recipe."""
        ...

    def record_ocr_result(
        self, input_file: Path, state: DocumentState, record: OcrResult
    ) -> DocumentState:
        """Store a reading of *input_file*, and drop what was made from the one before it."""
        ...

    def record_correction_result(
        self, input_file: Path, state: DocumentState, record: CorrectionRecord
    ) -> DocumentState:
        """Store a proofreading of *input_file*, and drop the review made from the one before."""
        ...

    def record_evaluation_result(
        self,
        input_file: Path,
        state: DocumentState,
        *,
        evaluation_text: str,
        eval_config_hash: str,
        evaluation_warning: str = "",
        sent: SentRecord | None = None,
    ) -> DocumentState:
        """Store a content review of *input_file*."""
        ...


class PreviewPages(Protocol):
    """The stored pages of one output folder: the preview a teacher sees, and the originals.

    ``infrastructure.preview_image_store.PreviewImageStore`` implements it.
    """

    def persist_preview_image(self, *, stem: str, source_path: Path) -> Path:
        """Store *source_path* as the preview of *stem* and return where it is.

        Raises:
            OSError: the page cannot be stored, a source that is gone included.
        """
        ...

    def persist_page_images(self, *, stem: str, sources: Sequence[Path]) -> list[Path]:
        """Store every prepared page of *stem* and return their paths, in page order.

        Raises:
            OSError: the first of *sources* cannot be stored.
        """
        ...

    def persist_original_images(self, *, stem: str, sources: Sequence[Path]) -> list[Path]:
        """Store the pages of *stem* as they were scanned, and return their paths.

        Raises:
            OSError: the first of *sources* cannot be stored.
        """
        ...

    def prune_original_images(self, stem: str, *, keep: Sequence[Path] = ()) -> None:
        """Delete the stored originals of *stem* that *keep* does not name."""
        ...

    def delete_preview_artifacts(
        self,
        preview_img: str,
        source_image: str,
        original_img: str = "",
        page_images: Sequence[str] = (),
        original_images: Sequence[str] = (),
    ) -> None:
        """Delete the preview files a state that was just cleared named."""
        ...

    def cleanup_intermediate_images(self, *, keep_prepared_pages: bool = False) -> None:
        """Delete the step snapshots and the rendered pages a run leaves behind."""
        ...


class OutputCache(NamedTuple):
    """One output folder's results: the stores, and the folder its pages are written into."""

    documents: DocumentCache
    pages: PreviewPages
    folder: Path
    """The folder the run keeps its intermediate images in, beside the stored pages."""


class ResultCache(Protocol):
    """The results a run stores: one cache per output folder, and where every one of them is.

    ``infrastructure.result_cache.ResultFolders`` implements it over ``StateRepository``,
    ``PreviewImageStore`` and the artifacts root.  The run asks for the folder it writes into; a
    reader asks for the same folder's documents and creates nothing; *Delete stored results* asks
    for the root, and empties every folder below it.
    """

    def for_output(self, output_dir: Path, *, debug: bool) -> OutputCache:
        """Return the cache of *output_dir*: its documents, their pages and the run's folder.

        *debug* keeps what each step of the image preparation made, for a run that was started
        to be looked at.  The folder is created here: a run is about to write into it.
        """
        ...

    def documents_of(self, output_dir: Path) -> DocumentCache:
        """Return the documents of *output_dir*, as a reader asks for them; creates nothing.

        A queue refresh reads on every refresh, so a folder that does not exist yet reads as
        empty rather than being made.
        """
        ...

    def storage(self) -> StorageRoot:
        """Return the storage root, and what selected it, for the run's banner.

        Raises:
            StorageResolutionError: this computer has no writable place for the cache.
        """
        ...

    def root(self) -> Path:
        """Return the folder every output folder's cache is kept under.

        Raises:
            StorageResolutionError: this computer has no writable place for the cache.
        """
        ...


class InputReader(Protocol):
    """The files a run reads: which ones a folder holds, and what one of them holds.

    ``infrastructure.input_files.InputFiles`` implements it over the file discovery, the input
    providers and the hash the cache keys a document by.  A page is counted and hashed without
    being read, and a PDF is asked whether it carries a text layer; both open the file, so a
    caller that is a window asks from a background thread.
    """

    def files(self, config: Config) -> list[Path]:
        """Return the input files of *config*, in the order the queue shows them."""
        ...

    def files_below(self, input_dir: Path, *, recursive: bool) -> list[Path]:
        """Return the input files below *input_dir*, without a run's settings."""
        ...

    def suffixes(self) -> frozenset[str]:
        """Return every input suffix the app accepts."""
        ...

    def load(self, file: Path, *, tmp_dir: Path, ocr: OcrConfig) -> InputPayload:
        """Read *file* into its pages or its text, writing the pages into *tmp_dir*.

        *ocr* is how a PDF is read: its resolution, and whether its embedded text may replace
        text recognition.
        """
        ...

    def page_count(self, file: Path) -> int | None:
        """Return how many pages *file* has, or ``None`` when it cannot be read."""
        ...

    def has_text_layer(self, file: Path, mode: PdfTextLayerMode) -> bool:
        """Return whether *file* would be read from its embedded text in *mode*."""
        ...

    def content_hash(self, file: Path) -> str:
        """Return the hash of *file*'s bytes: the key of the teacher's work on it."""
        ...

    def is_present(self, file: Path) -> bool:
        """Return whether *file* is still there: a run skips a file that was moved away."""
        ...

    def stamp(self, file: Path) -> tuple[int, int] | None:
        """Return *file*'s size and modification time in nanoseconds, or ``None`` if unreadable.

        A run keys its cached answers on the stamp of the file they were made from.
        """
        ...


class DocumentWriter(Protocol):
    """One output file: the Word document a teacher opens, or the text file they read.

    ``infrastructure.document_writer.OutputFiles`` implements it.
    """

    def write(self, document: OutputDocument) -> None:
        """Write *document* to its path.

        Raises:
            OSError: the file cannot be written.
        """
        ...

    def prepare_folder(self, folder: Path) -> None:
        """Create *folder*, so one that cannot be made is known before any work is done.

        Raises:
            OSError: the folder cannot be created.
        """
        ...


class Reporter(Protocol):
    """Sink for the run's narrative: its progress lines, its warnings and its errors."""

    def status(self, line: str) -> None:
        """Report a normal progress line."""

    def warn(self, line: str) -> None:
        """Report an advisory/warning line."""

    def error(self, line: str) -> None:
        """Report a line about something that went wrong."""


OnFileStartedFn = Callable[[str, str, int, int], None]  # (source_id, name, idx, total)
OnStageStartedFn = Callable[[str, str], None]  # (source_id, stage)
OnOcrDoneFn = Callable[[str, str], None]  # (source_id, name)
OnReadFirstFn = Callable[[str, str, int, int], None]  # (source_id, name, idx, total)
OnStageDetailFn = Callable[[str, WaitDetail], None]  # (source_id, what the server is doing)
OnFirstTokenFn = Callable[[str], None]  # (source_id)
OnFileDoneFn = Callable[[FileOutcome], None]


@dataclass(frozen=True)
class ProgressCallbacks:
    """Structured per-file progress hooks for adapters (GUI); every hook is optional.

    ``on_file_started(source_id, name, idx, total)`` fires at the start of each file.
    ``on_stage_started(source_id, stage)`` fires when a file enters a
    :class:`~teachers_teammate.domain.stages.ProgressStage` (not when that stage is served from
    the cache).
    ``on_ocr_done(source_id, name)`` fires after OCR, before correction.
    ``on_read_first(source_id, name, idx, total)`` fires when the reading pass, which reads the
    queue before anything is proofread, starts on a file; its turn later starts with
    ``on_file_started`` as usual.
    ``on_file_done(outcome)`` fires with a :class:`FileOutcome` after a file completes
    (saved, failed, skipped or stopped).
    ``on_keep_awake(state)`` fires once at the start of a run with a
    :class:`~teachers_teammate.domain.run_summary.KeepAwakeState`.
    ``on_stage_detail(source_id, detail)`` fires while a request to Ollama has no answer yet,
    with what the server is doing instead.  ``on_first_token(source_id)`` fires when the model
    begins answering, which is where the run's clock starts.
    """

    on_file_started: OnFileStartedFn | None = None
    on_stage_started: OnStageStartedFn | None = None
    on_ocr_done: OnOcrDoneFn | None = None
    on_read_first: OnReadFirstFn | None = None
    on_file_done: OnFileDoneFn | None = None
    on_keep_awake: Callable[[KeepAwakeState], None] | None = None
    on_stage_detail: OnStageDetailFn | None = None
    on_first_token: OnFirstTokenFn | None = None


class TaskTextMarker(Protocol):
    """Finds the printed text a run's documents share and stores it with each of them.

    ``application.run.TaskTextService`` implements it; the run calls it between its
    reading pass and the proofreading.
    """

    def mark_a_queue(self, config: Config, files: Sequence[Path]) -> TaskTextFound:
        """Store the printed text found in *files*, and say what was found."""
        ...


class SpeedStore(Protocol):
    """Where the samples of a real run go: one per page or document, per model and step.

    ``infrastructure.speed_store.SampleStore`` implements it, and it is the one store of the
    process: the estimates read what a run writes.
    """

    def add(self, key: SampleKey, sample: RunSample) -> None:
        """Record *sample* under *key*."""
        ...
