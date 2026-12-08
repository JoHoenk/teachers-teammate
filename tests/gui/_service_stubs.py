"""Shared offline stand-in for the hardware / model-recommendation service API.

The GUI test files each define a small app-service stub for the calls their
widgets make.  The hardware-profile and model-rating methods are identical
everywhere, so they live here once: mix :class:`RecommendationServiceStub` into
a stub class instead of re-implementing them.

:class:`FinishedThreadStub` is the same idea for a fake install thread: the few ``QThread``
methods the app calls on a thread it has started.

:func:`services_of` turns one such stub into the grouped ``AppServices`` a widget is given: each
group answers only the names its own class has, so a widget that asks the wrong one fails there.
"""

from __future__ import annotations

import annotationlib
from collections.abc import Callable, Iterable, Mapping, Sequence
import dataclasses
import inspect
from pathlib import Path
from teachers_teammate.domain.anonymization import AnonymizerConfig
from teachers_teammate.domain.stages import Stage
import tempfile
import threading
from types import FunctionType
from typing import TYPE_CHECKING, Any, cast, get_type_hints

from teachers_teammate.application.api_keys import ApiKeys
from teachers_teammate.application.ports import LegacyKeyStore, RunActivity
from teachers_teammate.domain.credentials import KeyLocation
from teachers_teammate.infrastructure.credential_store import CredentialStore
from teachers_teammate.composition import AppServices
from teachers_teammate.application.ai_resources import (
    ServiceOffers,
    SpeedChoices,
    SpeedSummary,
)
from teachers_teammate.application.ai_resources._advice import ContextChoice, context_choice
from teachers_teammate.application.data_flow import sent_location, text_goes_online
from teachers_teammate.config import Config
from teachers_teammate.settings_schema import DEFAULTS
from teachers_teammate.domain.data_location import (
    STAGE_ANONYMIZATION,
    DataFlow,
    DataFlowStage,
    DataLocation,
    SentRecord,
    StageLocation,
)
from teachers_teammate.domain.hardware_profile import (
    DetectionReason,
    HardwareDetection,
    HardwareProfile,
    concrete_profile,
)
from teachers_teammate.domain.model_catalog import (
    OLLAMA_CATALOG,
    ModelCategory,
    ModelUses,
    find_spec,
)
from teachers_teammate.domain.model_fit import ModelRating, catalog_uses, rate_model
from teachers_teammate.domain.model_listing import ModelListing
from teachers_teammate.domain.ollama_address import ServerPlace
from teachers_teammate.domain.ollama_snapshot import ServerSnapshot
from teachers_teammate.domain.performance_estimate import ProbeResult, TimeRange
from teachers_teammate.domain.providers import (
    ProviderInfo,
    default_model,
    display_name_of,
    is_self_hosted,
)

from tests._places import locate
from tests.conftest import make_api_keys

if TYPE_CHECKING:
    # The panel pulls Qt in, which the domain- and CLI-level tests' deps do not carry.
    from teachers_teammate.gui._ai_services import AiServices
    from teachers_teammate.gui._config_panel import ConfigPanel
    from teachers_teammate.gui._ocr_config_selector import OcrServices
    from teachers_teammate.gui._window_services import PanelServices
    from teachers_teammate.gui.setup._context import SetupContext


#: What the stubbed add-on update reports while it runs.
ADDON_UPDATE_PROGRESS = "installing the add-ons again"


class _CheckedCall:
    """A stub's answer, called through the real method's signature and forwarding the rest."""

    _answer: Callable[..., object]
    _signature: inspect.Signature
    _where: str

    def __init__(
        self, answer: Callable[..., object], signature: inspect.Signature, where: str
    ) -> None:
        self._answer = answer
        self._signature = signature
        self._where = where

    def __call__(self, *args: object, **kwargs: object) -> object:
        try:
            self._signature.bind(*args, **kwargs)
        except TypeError as exc:
            raise TypeError(f"{self._where}: {exc}") from exc
        return self._answer(*args, **kwargs)

    def __getattr__(self, name: str) -> object:
        return getattr(object.__getattribute__(self, "_answer"), name)

    def __repr__(self) -> str:
        return repr(object.__getattribute__(self, "_answer"))


def _annotated(service: type, name: str) -> bool:
    """Return whether *service* or a base declares *name* as an attribute of its instances."""
    return any(
        name in annotationlib.get_annotations(cls, format=annotationlib.Format.FORWARDREF)
        for cls in service.__mro__
    )


def _call_signature(member: object) -> inspect.Signature:
    """Return the signature of a call to *member* on an instance, without the instance itself."""
    function = member.__func__ if isinstance(member, (classmethod, staticmethod)) else member
    parameters = list(inspect.signature(function).parameters.values())  # ty: ignore[invalid-argument-type]
    if not isinstance(member, staticmethod):
        parameters = parameters[1:]
    return inspect.Signature(parameters)


class _Grouped:
    """One group of ``AppServices`` over a flat stub.

    The group answers only the names its real class has, so a widget that asks the wrong group
    fails here with the group's name instead of passing silently, and each call is bound against
    the real method's signature before the stub sees it, so a stub that drifted fails too.
    """

    _stub: object
    _group: str
    _service: type

    def __init__(self, stub: object, group: str, service: type) -> None:
        self._stub = stub
        self._group = group
        self._service = service

    def __getattr__(self, name: str) -> object:
        group = object.__getattribute__(self, "_group")
        service = object.__getattribute__(self, "_service")
        stub = object.__getattribute__(self, "_stub")
        try:
            member = inspect.getattr_static(service, name)
        except AttributeError:
            if not _annotated(service, name):
                raise AttributeError(
                    f"{group}.{name}: {service.__name__} has no such name. The widget asks the "
                    f"wrong group of AppServices, or the stub drifted from the class."
                ) from None
            return getattr(stub, name)
        answer = getattr(stub, name)
        if not isinstance(member, (FunctionType, classmethod, staticmethod)):
            return answer
        return _CheckedCall(answer, _call_signature(member), f"{group}.{name}")


def _service_classes() -> Mapping[str, type]:
    """Return the class of each group of ``AppServices``, by field name.

    One group is named there only for type checkers, so its class is imported here.
    """
    from teachers_teammate.domain.key_facts import KeyFacts  # noqa: PLC0415

    return get_type_hints(AppServices, localns={"KeyFacts": KeyFacts})


def services_of(stub: object) -> AppServices:
    """Hand one flat stub to a widget as the grouped services it asks for.

    The stubs answer for every service, so each group wraps the same object: a test keeps
    overriding the one method it cares about, and a new service needs no change here.
    """
    groups = _service_classes()
    services = object.__new__(AppServices)
    for field in dataclasses.fields(AppServices):
        if field.name != "offers":
            object.__setattr__(services, field.name, _Grouped(stub, field.name, groups[field.name]))
    # The offers are the real rule over the stub's providers, as the root builds them.
    object.__setattr__(
        services,
        "offers",
        ServiceOffers(
            providers=services.providers,
            # Asked when a list is built: a stub without a data flow fails only for a test that
            # reads one.
            locate_llm=lambda provider, model, url: services.data_flow.describe_llm_location(
                provider, model, url
            ),
        ),
    )
    return services


def ai_services_of(stub: object) -> AiServices:
    """Return the AI-service group a section or a hint line asks, over *stub*."""
    from teachers_teammate.gui.composition import ai_services  # noqa: PLC0415

    return ai_services(services_of(stub))


def ocr_services_of(stub: object) -> OcrServices:
    """Return the OCR-service group a picker or a scan-quality control asks, over *stub*."""
    from teachers_teammate.gui._ocr_config_selector import OcrServices  # noqa: PLC0415

    return OcrServices(ai=ai_services_of(stub), reader=services_of(stub).reader)


def run_activity_of(service: object) -> RunActivity:
    """Return the run-in-progress port a page asks over *service*: a flat stub or real services."""
    if isinstance(service, AppServices):
        return service.run
    return cast(RunActivity, _Grouped(service, "activity", RunActivity))


def setup_context(stub: object, settings: Mapping[str, object], **overrides: Any) -> SetupContext:
    """Return the context the Setup Assistant is opened with over *stub*.

    The keyword arguments override the context's own fields (``language``, ``first_start``…).
    """
    from teachers_teammate.gui.setup._context import SetupContext  # noqa: PLC0415

    services = services_of(stub)
    return SetupContext(
        settings=settings,
        ai=ai_services_of(stub),
        ollama=services.ollama,
        addons=services.addons,
        anonymization=services.anonymization,
        reader=services.reader,
        setup=services.setup,
        **overrides,
    )


def panel_services_of(stub: object) -> PanelServices:
    """Return what the batch panel asks of the app, over *stub*."""
    from teachers_teammate.gui._window_services import panel_services  # noqa: PLC0415
    from teachers_teammate.gui.composition import window_services  # noqa: PLC0415

    return panel_services(window_services(services_of(stub)))


def make_config_panel(service: object | None = None) -> ConfigPanel:
    """Return a config panel whose data flow and requirement checks ask *service*.

    Without one the panel asks :class:`LocalDataFlowStub`: every step runs on this computer and
    every requirement is met, so a test that cares about neither names neither.
    """
    from teachers_teammate.gui._config_panel import ConfigPanel  # noqa: PLC0415

    return ConfigPanel(panel_services_of(service if service is not None else LocalDataFlowStub()))


def stored_location(record: SentRecord) -> StageLocation:
    """Return where a stored result was made, as the domain rule does without any lookup.

    A widget test builds a table or a dialog on its own; the window hands it the data-flow
    service's answer instead, so the tooltip and the badge cannot disagree.
    """
    return sent_location(record, locate)


def context_choice_from(settings: Mapping[str, object], card_gb: float | None) -> ContextChoice:
    """Answer the context question with the real rule, as the application service does.

    The page must not promise a window the run does not use, so the stubs do not invent one.
    """
    return context_choice(
        proofreading_provider=str(
            settings.get("correction_provider") or DEFAULTS["correction_provider"]
        ),
        proofreading_model=str(settings.get("correction_model") or DEFAULTS["correction_model"]),
        review_provider=str(settings.get("evaluate_provider") or DEFAULTS["evaluate_provider"]),
        review_model=str(settings.get("evaluate_model") or DEFAULTS["evaluate_model"]),
        card_gb=card_gb,
    )


class LocalDataFlowStub:
    """Reports every step as running on this computer (the common, uneventful case).

    Also answers for the built-in reader's model files, which every GUI stub shares.
    """

    #: The remembered "don't ask again" answers, kept in memory instead of the file.
    sending_answer_fingerprints: frozenset[str] = frozenset()

    def remembered_fingerprints(self) -> frozenset[str]:
        """Mirror the store: the remembered answers' fingerprints."""
        return self.sending_answer_fingerprints

    def keep_fingerprints(self, fingerprints: Iterable[str]) -> None:
        """Mirror the store: keep exactly *fingerprints*."""
        self.sending_answer_fingerprints = frozenset(fingerprints)

    #: Whether the built-in reader's model files "are downloaded" (a test sets it per stub).
    reader_present: bool = True
    reader_progress: tuple[int, int] = (0, 0)
    reader_downloads: int = 0

    def reader_installed(self) -> bool:
        """Answer whether the reader's model files are downloaded."""
        return self.reader_present

    #: Whether the page models of the automatic preparation "are downloaded".
    page_models_present: bool = True
    page_models_downloads: int = 0

    def page_models_installed(self) -> bool:
        """Answer whether the page models are downloaded."""
        return self.page_models_present

    def download_page_models(self, on_progress=None, cancel=None) -> None:
        """Pretend to download: report once, then the files are there."""
        self.page_models_downloads += 1
        if on_progress:
            on_progress(1_000_000, 2_000_000)
            on_progress(2_000_000, 2_000_000)
        self.page_models_present = True

    def models_dir(self) -> Path:
        """Return a folder name for the dialogs to show."""
        return Path(tempfile.gettempdir()) / "teachers-teammate-models"

    def download_reader(self, on_progress=None, cancel=None) -> None:
        """Pretend to download: report once, then the files are there."""
        self.reader_downloads += 1
        if on_progress:
            on_progress(1_000_000, 2_000_000)
            on_progress(2_000_000, 2_000_000)
        self.reader_present = True

    def place(self, url: str) -> ServerPlace:
        """Answer as the real check does for the addresses the pages use."""
        return locate(url).place

    def addon_license(self, package: str) -> str | None:
        """No license list in a test: the tooltip stays empty."""
        _ = package
        return None

    def system_language(self) -> str | None:
        """No system locale in a test."""
        return None

    def read_gpu_usage(self):
        """No graphics card in a test."""
        return None

    def read_system_usage(self):
        """No live system stats in a test."""
        return None

    def describe_data_flow(self, config) -> DataFlow:
        _ = config
        here = StageLocation(DataLocation.THIS_COMPUTER, "Ollama")
        return DataFlow((DataFlowStage(Stage.OCR, here, "page images"),))

    def sent_location(self, record: SentRecord) -> StageLocation:
        """Answer that every stored result was made on this computer."""
        _ = record
        return StageLocation(DataLocation.THIS_COMPUTER, "Ollama")

    def describe_steps(self, config) -> DataFlow:
        """Every step as if it were ticked, all on this computer."""
        _ = config
        here = StageLocation(DataLocation.THIS_COMPUTER, "Ollama")
        return DataFlow(
            (
                DataFlowStage(Stage.OCR, here, "page images"),
                DataFlowStage(STAGE_ANONYMIZATION, here, "text", detail="Off"),
                DataFlowStage(Stage.CORRECTION, here, "text"),
                DataFlowStage(Stage.EVALUATION, here, "text"),
            )
        )

    def check_stage_requirements(self, config, stage: str) -> list:
        """Every requirement of *stage* is met in a test unless a stub says otherwise."""
        _ = config, stage
        return []

    def describe_ocr_location(self, engine: str, model: str, ollama_url: str) -> StageLocation:
        _ = model, ollama_url
        return StageLocation(DataLocation.THIS_COMPUTER, engine)

    def describe_ocr_refusal(self, engine: str, model: str, ollama_url: str) -> str:
        _ = engine, model, ollama_url
        return ""

    def describe_llm_location(self, provider: str, model: str, ollama_url: str) -> StageLocation:
        _ = model, ollama_url
        return StageLocation(DataLocation.THIS_COMPUTER, provider)

    #: What ``anonymizer_available`` answers (name detection can run).
    anonymizer_ready: bool = True

    def default_model(self, provider: str) -> str:
        """Answer like the real service: the model the provider runs with by default."""
        return default_model(provider)

    def effective_model(self, provider: str, model: str) -> str:
        """Answer like the real service: an empty model means the provider's default."""
        return model.strip() or self.default_model(provider)

    def sends_text_online(self, settings: Mapping[str, object]) -> bool:
        """Answer with the real rule, over this stub's own location and default models."""
        return text_goes_online(settings, self.describe_llm_location, self.effective_model)

    def anonymizer_available(self, language: str, config: AnonymizerConfig | None = None) -> bool:
        _ = (language, config)
        return self.anonymizer_ready

    def list_providers(self) -> list[str]:
        """Name no providers; the fakes that show providers override this."""
        return []

    def get_provider_info(self, provider: str) -> ProviderInfo:
        """Provider metadata; the fakes that are asked about providers override this."""
        return ProviderInfo(name=provider, display_name=provider, default_model=f"{provider}-model")

    def display_name(self, provider: str) -> str:
        """Mirror the real service: the name a teacher reads, or the provider id."""
        return display_name_of(provider, self.get_provider_info(provider))

    def env_key(self, provider: str) -> str:
        """Mirror the real service: the variable the provider reads its key from."""
        info = self.get_provider_info(provider)
        return info.env_key if info is not None else ""

    def provider_needs_key(self, provider: str) -> bool:
        """Mirror the real service: whether the provider cannot answer without a key."""
        info = self.get_provider_info(provider)
        return info is not None and info.needs_api_key

    def key_page(self, env_key: str) -> str:
        """Mirror the real service: the first provider's key page for *env_key*."""
        for provider in self.list_providers():
            info = self.get_provider_info(provider)
            if info is not None and info.env_key == env_key and info.key_url:
                return info.key_url
        return ""

    def package_services(self, pip: str) -> list[str]:
        """Mirror the real service: the names of the providers that declare the package *pip*."""
        return [
            self.display_name(provider)
            for provider in self.list_providers()
            if (info := self.get_provider_info(provider)) is not None
            and info.package is not None
            and info.package.pip == pip
        ]

    def provider_key_missing(self, provider: str) -> bool:
        """Mirror the real service: a key is missing when the provider needs one and none is set."""
        if not self.provider_needs_key(provider):
            return False
        return not self.key(self.env_key(provider))

    # api keys ────────────────────────────────────────────────────────────────
    # The app's keys, which the Settings window edits and the providers are given.  A test
    # that needs a key stored sets it through ``key``/``remember``, as the window does.
    api_keys: ApiKeys | None = None

    def key(self, env_key: str) -> str:
        """Mirror the app: the key it holds for *env_key*, else the environment's."""
        return self._api_keys().key(env_key)

    def remember(self, env_key: str, value: str | None) -> None:
        """Mirror the app: hold *value* for *env_key*, or hold nothing when it is ``None``."""
        self._api_keys().remember(env_key, value)

    def held(self, env_key: str) -> str | None:
        """Mirror the app: what it holds for *env_key* (``None`` = nothing of its own)."""
        return self._api_keys().held(env_key)

    def set_outside_app(self, env_key: str) -> bool:
        """Mirror the app: whether the key was exported before the app started."""
        return self._api_keys().set_outside_app(env_key)

    def save(self, env_key: str, value: str) -> KeyLocation:
        """Mirror the app: keep *value* for *env_key* in the store, wherever that puts it."""
        return self._api_keys().save(env_key, value)

    def forget(self, env_key: str) -> None:
        """Mirror the app: forget the key for *env_key* wherever it is kept."""
        self._api_keys().forget(env_key)

    def location(self) -> KeyLocation:
        """Mirror the app: where a key saved now would be kept."""
        return self._api_keys().location()

    def load_stored(self, env_keys: Iterable[str], legacy: LegacyKeyStore | None = None) -> None:
        """Mirror the app: hand the stored keys to what the app holds."""
        self._api_keys().load_stored(env_keys, legacy)

    def _api_keys(self) -> ApiKeys:
        if self.api_keys is None:
            self.api_keys = make_api_keys(CredentialStore())
        return self.api_keys

    # ── speed test and time estimates (the panel on the AI models page) ───────
    def choices(self, settings: Mapping[str, object]) -> SpeedChoices:
        """Answer with the real rule: the models a run would use for these settings."""
        return SpeedChoices.from_settings(settings, effective_model=self.effective_model)

    def choices_for_config(self, config: Config) -> SpeedChoices:
        """Answer with the real rule: the models of the steps the run switches on."""
        return SpeedChoices.from_config(config, effective_model=self.effective_model)

    def speed_summary(
        self,
        choices: SpeedChoices,
        *,
        hardware: HardwareDetection | None = None,
    ) -> SpeedSummary:
        """Answer with nothing measured: a stub has no store to read."""
        _ = choices, hardware
        return SpeedSummary()

    def snapshot(self, url: str, *, max_age: float = 0.0) -> ServerSnapshot:
        """Answer with an empty server: a stub has none to ask."""
        _ = url, max_age
        return ServerSnapshot()

    def page_times(
        self,
        tags: Sequence[str],
        category: ModelCategory,
        ollama_url: str,
        *,
        hardware: HardwareDetection | None = None,
    ) -> dict[str, TimeRange]:
        """Answer with nothing measured: a stub has no store to read."""
        _ = tags, category, ollama_url, hardware
        return {}

    def test_speed(
        self,
        choices: SpeedChoices,
        *,
        hardware: HardwareDetection | None = None,
        cancel_event: threading.Event | None = None,
        on_progress=None,
    ) -> ProbeResult:
        """Refuse: a stub has no server to measure."""
        _ = choices, hardware, cancel_event, on_progress
        raise RuntimeError("a stub has no server to measure")


class RecommendationServiceStub(LocalDataFlowStub):
    """Deterministic ``detect_hardware`` / classification / rating methods.

    ``detection`` is what automatic detection returns (an 8 GB graphics card by
    default); catalogued models classify from the catalog, others as unknown.
    """

    detection: HardwareDetection = HardwareDetection(
        profile=HardwareProfile.CARD_8GB,
        reason=DetectionReason.GPU_DETECTED,
        gpu_name="Test GPU",
        memory_gb=8.0,
    )

    #: Memory of "this computer" reported with a chosen profile (``None`` = unknown).
    system_memory_gb: float | None = None

    #: How much slower this computer is than the reference machine (``None`` = not measured).
    machine_factor: float | None = None

    #: Main memory free right now, as the "My computer" line reads it (``None`` = unreadable).
    free_memory_gb: float | None = None

    def __init__(self) -> None:
        self.detect_calls: list[tuple[str, bool]] = []
        self.injected_packages_dir = False  # the packages folder was put on sys.path
        self.outdated_addons = False  # an app update left add-ons that wait for an update
        self.addon_updates = 0  # how often update_addons ran

    # providers ──────────────────────────────────────────────────────────────
    # Defaults for the model-list and package calls the AI-service dialogs make; a stub that
    # has models to offer overrides ``list_provider_models`` / ``get_cached_models``.
    def list_provider_models(self, provider: str, *, base_url: str = "") -> list[str]:
        _ = provider, base_url
        return []

    def get_cached_models(self, provider: str, *, base_url: str = "") -> list[str] | None:
        _ = provider, base_url
        return None

    def list_provider_models_checked(self, provider: str, *, base_url: str = "") -> ModelListing:
        return ModelListing(list(self.list_provider_models(provider, base_url=base_url)))

    def get_cached_listing(self, provider: str, *, base_url: str = "") -> ModelListing | None:
        cached = self.get_cached_models(provider, base_url=base_url)
        return ModelListing(list(cached)) if cached is not None else None

    def models_to_pick(
        self, provider: str, *, base_url: str, report: Callable[[int], None]
    ) -> ModelListing:
        """Answer as the real service does: the list, then what each local model can do."""
        listing = self.list_provider_models_checked(provider, base_url=base_url)
        if not is_self_hosted(provider):
            return listing
        report(len(listing.models))
        self.classify_ollama_models(listing.models, base_url)
        return listing

    def cached_models_to_pick(self, provider: str, *, base_url: str) -> ModelListing | None:
        """Answer as the real service does: a local server's list is never shown from a cache."""
        if is_self_hosted(provider):
            return None
        return self.get_cached_listing(provider, base_url=base_url)

    def missing_provider_package(self, provider: str) -> str | None:
        _ = provider
        return None

    def list_provider_packages(self) -> dict[str, tuple[str, str]]:
        return {}

    def addons_outdated(self) -> bool:
        return self.outdated_addons

    def update_addons(self, progress_cb) -> None:
        self.addon_updates += 1
        progress_cb(ADDON_UPDATE_PROGRESS)
        self.outdated_addons = False

    # hardware ───────────────────────────────────────────────────────────────
    def detect_hardware(self, ollama_url: str, *, refresh: bool = False) -> HardwareDetection:
        self.detect_calls.append((ollama_url, refresh))
        return self.detection

    def resolve_hardware_profile(self, setting: str, ollama_url: str) -> HardwareDetection:
        profile = concrete_profile(setting)
        if profile is not None:
            return HardwareDetection(
                profile=profile,
                reason=DetectionReason.MANUAL,
                system_memory_gb=self.system_memory_gb,
            )
        return self.detect_hardware(ollama_url)

    def cached_hardware_profile(self, setting: str, ollama_url: str) -> HardwareDetection | None:
        """Answer as the real service does once it has probed: this stub never probes."""
        return self.resolve_hardware_profile(setting, ollama_url)

    def available_memory_gb(self) -> float | None:
        """Answer with the free memory a test set, or ``None``."""
        return self.free_memory_gb

    # catalog / classification / ratings ──────────────────────────────────────
    def ollama_catalog(self) -> tuple:
        return OLLAMA_CATALOG

    def classify_ollama_models(
        self, tags: list[str], ollama_url: str, *, cached_only: bool = False
    ) -> dict[str, ModelUses | None]:
        _ = ollama_url, cached_only
        result: dict[str, ModelUses | None] = {}
        for tag in tags:
            spec = find_spec(tag)
            result[tag] = catalog_uses(spec) if spec is not None else None
        return result

    def rate_for(self, tags, task, detection, setting, ollama_url, *, cached_only: bool = False):
        from teachers_teammate.domain.hardware_profile import active_profile  # noqa: PLC0415

        return self.rate_ollama_models(
            tags,
            task,
            active_profile(detection, setting),
            ollama_url,
            cached_only=cached_only,
            system_memory_gb=detection.system_memory_gb if detection is not None else None,
            card_gb=detection.card_gb if detection is not None else None,
        )

    def rate_ollama_models(
        self,
        tags: list[str],
        task: ModelCategory,
        profile: HardwareProfile,
        ollama_url: str,
        *,
        cached_only: bool = False,
        system_memory_gb: float | None = None,
        card_gb: float | None = None,
        machine_factor: float | None = None,
    ) -> list[ModelRating]:
        classification = self.classify_ollama_models(tags, ollama_url, cached_only=cached_only)
        factor = self.machine_factor if machine_factor is None else machine_factor
        return [
            rate_model(
                tag,
                task,
                profile,
                detected_uses=classification.get(tag),
                system_memory_gb=system_memory_gb,
                card_gb=card_gb,
                machine_factor=factor,
            )
            for tag in tags
        ]

    # ── add-on packages (install rounds) ─────────────────────────────────────
    def addon_packages_dir(self) -> Path:
        return Path(tempfile.gettempdir()) / "teachers-teammate-addons"

    def make_importable(self) -> None:
        self.injected_packages_dir = True


class FinishedThreadStub:
    """The ``QThread`` methods the app calls on a thread it started, for a fake that is done.

    The app holds every :class:`~teachers_teammate.gui._long_job.LongJobThread` it starts until
    it ends and asks it whether it is finished, so a fake ``QObject`` that does its work inside
    ``start()`` needs these three.  Mix it in before ``QObject``; a fake that must look like a
    thread that is still running overrides them.
    """

    def isRunning(self) -> bool:  # Qt's spelling
        """Return ``False``: the fake's work was done inside ``start()``."""
        return False

    def isFinished(self) -> bool:  # Qt's spelling
        """Return ``True``, so the thread is dropped from the parked ones at the next start."""
        return True

    def wait(self, _timeout: int = 0) -> bool:  # Qt's spelling
        """Return ``True`` at once: there is nothing to wait for."""
        return True
