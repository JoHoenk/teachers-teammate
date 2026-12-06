"""Hardware detection and Ollama model recommendations.

Owns every cache behind the "which model suits this computer" feature so that
nobody else has to remember to invalidate them:

* the **local hardware probe** (``nvidia-smi`` / ``rocm-smi`` / Apple memory) runs
  at most once per process — it describes *this* computer and does not depend on
  the Ollama URL, so editing the URL never re-probes.

What a model can do is not kept here: the service that owns the server holds it, per
digest, so a tag pulled again is asked again.

All methods are thread-safe; the slow ones (probe, classification over the
network) are meant to run in a background thread — see ``cached_only`` for the
variants that are safe to call from the GUI thread.

The context choice lives here too: whether the ``proofreading_context`` setting changes
anything on this computer, and what ``"auto"`` resolves to right now.  It is a pure
decision over the settings and the graphics card, so the Settings page cannot promise a
window the run does not use.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
from dataclasses import dataclass
import logging
import threading
from urllib.parse import urlparse

from ...config import Config
from ...domain.context_budget import BASE_NUM_CTX, CONTEXT_STEPS, RunWindows, stage_windows
from ...domain.hardware_profile import (
    DetectionReason,
    HardwareDetection,
    HardwareProfile,
    HardwareProfileSetting,
    LocalHardware,
    active_profile,
    choose_profile,
    concrete_profile,
)
from ...domain.model_catalog import (
    OLLAMA_CATALOG,
    ModelCategory,
    ModelUses,
    OllamaModelSpec,
    find_spec,
)
from ...domain.model_fit import (
    ModelRating,
    best_model,
    catalog_uses,
    rate_model,
    uses_from_capabilities,
)
from ...domain.model_listing import ModelListing
from ...domain.model_tags import normalize_tag
from ...domain.ollama_address import ServerLocator, ServerPlace, normalize_ollama_url
from ...domain.providers import is_self_hosted
from ...domain.system_facts import GpuInfo, GpuUsage, SystemUsage
from ...exceptions import OllamaUnreachableError
from ...run_rules import resolve_run_windows
from ...settings_schema import DEFAULTS
from ..ports import HardwareProbe
from ._providers import ProviderService
from ._servers import OllamaServerService

_logger = logging.getLogger(__name__)

#: How long the classification waits for one ``show()`` answer.  The names it asks
#: about are already installed, so a healthy server answers at once; a short limit
#: keeps a hung server from blocking a dialog (or closing the app) for long.
_CLASSIFY_TIMEOUT_S = 3.0


@dataclasses.dataclass(frozen=True)
class _LocalProbe:
    """Raw result of one probe of this computer."""

    gpus: tuple[GpuInfo, ...]
    apple_unified_memory_gb: float | None
    system_memory_gb: float | None = None

    def as_local_hardware(self) -> LocalHardware:
        return LocalHardware(
            gpus=tuple(
                (gpu.name, (gpu.vram_mb / 1024) if gpu.vram_mb is not None else None)
                for gpu in self.gpus
            ),
            apple_unified_memory_gb=self.apple_unified_memory_gb,
            system_memory_gb=self.system_memory_gb,
        )


class ModelRecommendationService:
    """Hardware profile detection, model classification and model ratings."""

    def __init__(
        self,
        *,
        effective_model: Callable[[str, str], str],
        machine_factor: Callable[[str, ModelCategory], float | None] | None = None,
        hardware: HardwareProbe,
        ollama: OllamaServerService,
        providers: ProviderService,
        locate: ServerLocator,
    ) -> None:
        """Create the service.

        Args:
            effective_model: ``(provider, model)`` → the model a run would use;
                :meth:`context_choice` needs it to promise the window a run really
                uses.
            machine_factor: ``(ollama_url, category)`` → how much slower this
                computer is than the reference machine, for the speed a rating
                of :meth:`rate_ollama_models` may carry.
            hardware: What this computer is: its graphics cards and its memory.  The
                probe runs once per process, however often the URL changes.
            ollama: The server the models live on: what a model the catalogue does not know
                can do.
            providers: The services and their model lists, which a picker fills itself with
                (:meth:`models_to_pick`).
            locate: Whose computer an Ollama address is, so a server elsewhere is not sized
                against the memory of this one.
        """
        self._effective_model = effective_model
        self._ollama = ollama
        self._providers = providers
        self._locate = locate
        self._machine_factor_of = machine_factor or (lambda _url, _category: None)
        self._hardware = hardware
        self._probe: _LocalProbe | None = None
        self._probe_lock = threading.Lock()
        self._system_memory: tuple[float | None] | None = None  # read once, a 1-tuple when read

    # ── this computer ──────────────────────────────────────────────────────

    def _ensure_probe(self, *, refresh: bool = False) -> _LocalProbe:
        # Serialised on its own lock: a probe can take seconds and must not block
        # classification lookups; concurrent callers wait for the one probe.
        with self._probe_lock:
            if self._probe is None or refresh:
                self._probe = _LocalProbe(
                    gpus=tuple(self._hardware.gpus()),
                    apple_unified_memory_gb=self._hardware.apple_unified_memory_gb(),
                    system_memory_gb=self._hardware.system_memory_gb(),
                )
                _logger.info("Probed this computer: %s", self._probe)
            return self._probe

    def local_hardware(self, *, refresh: bool = False) -> LocalHardware:
        """Return the raw hardware of this computer (probed once per process)."""
        return self._ensure_probe(refresh=refresh).as_local_hardware()

    def available_memory_gb(self) -> float | None:
        """Return the main memory free right now in GB, or ``None`` when it cannot be read.

        Read when the "My computer" line is drawn, never stored: it changes all the time and no
        model suggestion depends on it.  It is a quick query, but the GUI still asks for it on a
        background task, like every other probe of this computer.
        """
        return self._hardware.available_memory_gb()

    def read_gpu_usage(self) -> GpuUsage | None:
        """Return how busy the first graphics card is right now, or ``None`` when unreadable."""
        return self._hardware.gpu_usage()

    def read_system_usage(self) -> SystemUsage | None:
        """Return the processor load and main memory in use right now, or ``None`` when unreadable.

        Quick enough for the GUI thread; the processor share is measured since the previous call.
        """
        return self._hardware.system_usage()

    def detect_hardware(self, ollama_url: str, *, refresh: bool = False) -> HardwareDetection:
        """Return the hardware detection for the machine that runs Ollama.

        A remote *ollama_url* never probes this computer.  A local one uses the
        process-wide probe, so calling this for every keystroke in the URL field
        costs nothing; ``refresh=True`` probes again ("Detect again").
        """
        url = normalize_ollama_url(ollama_url)
        if self._locate(url).place is not ServerPlace.THIS_COMPUTER:
            return choose_profile(
                gpus=(),
                apple_unified_memory_gb=None,
                ollama_is_remote=True,
                host=urlparse(url).hostname or url,
            )
        local = self.local_hardware(refresh=refresh)
        detection = choose_profile(
            gpus=local.gpus,
            apple_unified_memory_gb=local.apple_unified_memory_gb,
            ollama_is_remote=False,
            system_memory_gb=local.system_memory_gb,
        )
        _logger.info("Hardware profile for %s: %s", url, detection)
        return detection

    def resolve_hardware_profile(
        self, setting: HardwareProfileSetting, ollama_url: str
    ) -> HardwareDetection:
        """Resolve the ``hardware_profile`` *setting* into a concrete detection.

        A profile chosen by hand is returned as a MANUAL choice without any detection.
        ``"auto"`` — and, defensively, any unknown value — runs detection for *ollama_url*.
        """
        profile = concrete_profile(setting)
        if profile is not None:
            return HardwareDetection(
                profile=profile,
                reason=DetectionReason.MANUAL,
                system_memory_gb=self._local_system_memory_gb(ollama_url),
            )
        return self.detect_hardware(ollama_url)

    def windows_for(self, config: Config) -> RunWindows:
        """Return the context windows a run with *config* uses on this computer.

        The same resolution the run itself uses, so a cache key computed elsewhere matches the
        one the run writes — once this computer has been probed.  It never probes itself: the GUI
        asks for the expected cache keys on its own thread, and the probe runs ``nvidia-smi`` and
        the ROCm tools.  While the computer is still unknown the base window is returned; a
        caller that needs the card-derived window calls :meth:`detect_hardware` in the background
        first and asks again (:meth:`cached_hardware_profile` says whether that is needed).
        """
        return resolve_run_windows(
            config,
            self.cached_hardware_profile(config.hardware_profile, config.ollama_url),
        )

    def cached_hardware_profile(
        self, setting: HardwareProfileSetting, ollama_url: str
    ) -> HardwareDetection | None:
        """Resolve *setting* without ever probing this computer.

        A concrete profile resolves as :meth:`resolve_hardware_profile` does (it reads only the
        system memory, which is quick).  ``"auto"`` with a remote URL resolves as usual (no
        probe).  ``"auto"`` with a local URL returns ``None`` while this process has not probed
        yet: the probe runs ``nvidia-smi`` and the ROCm tools, which must never happen on the GUI
        thread, so the caller asks a background task instead.
        """
        if concrete_profile(setting) is not None:
            return self.resolve_hardware_profile(setting, ollama_url)
        url = normalize_ollama_url(ollama_url)
        if self._locate(url).place is not ServerPlace.THIS_COMPUTER:
            return self.detect_hardware(url)
        if self._probe is None:
            return None
        return self.detect_hardware(url)

    def _local_system_memory_gb(self, ollama_url: str) -> float | None:
        """Return this computer's memory when Ollama runs here, else ``None`` (it is unknown).

        A chosen profile needs no hardware probe, but a model that does not fit on the
        card is still rated by the memory the computer has, so that is read separately and
        once: it is a quick query, unlike the graphics probe.
        """
        if self._locate(ollama_url).place is not ServerPlace.THIS_COMPUTER:
            return None
        if self._hardware.apple_unified_memory_gb() is not None:
            return None  # the graphics share is carved out of this memory: no second helping
        if self._system_memory is None:
            self._system_memory = (self._hardware.system_memory_gb(),)
        return self._system_memory[0]

    # ── catalog ────────────────────────────────────────────────────────────

    def ollama_catalog(self) -> tuple[OllamaModelSpec, ...]:
        """Return the curated Ollama model catalog."""
        return OLLAMA_CATALOG

    def first_run_model_settings(
        self,
        profile: HardwareProfile,
        *,
        system_memory_gb: float | None = None,
        card_gb: float | None = None,
    ) -> dict[str, str]:
        """Return the first-start model settings (BEST picks) for this computer."""
        general = best_model("general", profile, system_memory_gb=system_memory_gb, card_gb=card_gb)
        return {
            "ocr_model": best_model(
                "ocr", profile, system_memory_gb=system_memory_gb, card_gb=card_gb
            ),
            "correction_model": general,
            "evaluate_model": general,
        }

    def context_choice(
        self, settings: Mapping[str, object], card_gb: float | None
    ) -> ContextChoice:
        """Return what the context setting changes on this computer, and what ``"auto"`` gives.

        The same rule the run uses (:func:`~teachers_teammate.domain.context_budget.run_windows`),
        so the Settings page cannot promise a window the run does not use.  *card_gb* comes from
        a detection the caller already has: this does no I/O, so it is safe on the GUI thread.
        """
        proofreading_provider = str(
            settings.get("correction_provider") or DEFAULTS["correction_provider"]
        )
        review_provider = str(settings.get("evaluate_provider") or DEFAULTS["evaluate_provider"])
        return context_choice(
            proofreading_provider=proofreading_provider,
            proofreading_model=self._effective_model(
                proofreading_provider, str(settings.get("correction_model") or "")
            ),
            review_provider=review_provider,
            review_model=self._effective_model(
                review_provider, str(settings.get("evaluate_model") or "")
            ),
            card_gb=card_gb,
        )

    # ── classification & ratings ───────────────────────────────────────────

    def classify_ollama_models(
        self, tags: Sequence[str], ollama_url: str, *, cached_only: bool = False
    ) -> dict[str, ModelUses | None]:
        """Return the uses (reading and/or writing) of each Ollama model tag.

        The catalog decides first; only unknown tags are asked to the server via
        ``show().capabilities``: a model that can read images may be used for
        reading *and* writing, a text-only model for writing only.  What a model was
        asked once is kept by the service that owns the server, per digest, so a tag
        pulled again is asked again.  After the first connection failure the remaining
        tags are not asked, so an unreachable server costs one timeout, not one
        per model.

        Args:
            tags: Model tags to classify.
            ollama_url: Server the tags live on.
            cached_only: Never contact the server — unknown tags map to ``None``.
                Use this from the GUI thread.
        """
        url = normalize_ollama_url(ollama_url)
        result: dict[str, ModelUses | None] = {}
        unknown: list[str] = []
        for tag in tags:
            spec = find_spec(tag)
            if spec is not None:
                result[tag] = catalog_uses(spec)
            else:
                unknown.append(tag)
        if not unknown:
            return result

        reachable = True
        for tag in unknown:
            uses: ModelUses | None = None
            if reachable:
                try:
                    capabilities = self._ollama.capabilities(
                        url,
                        normalize_tag(tag),
                        timeout=_CLASSIFY_TIMEOUT_S,
                        cached_only=cached_only,
                    )
                except OllamaUnreachableError:
                    reachable = False
                else:
                    if capabilities is not None:
                        uses = uses_from_capabilities(capabilities)
            result[tag] = uses
        return result

    def models_to_pick(
        self, provider: str, *, base_url: str, report: Callable[[int], None]
    ) -> ModelListing:
        """Return the model list of *provider* as a picker fills itself with it.

        The list is read from the service; a server the teacher runs is asked what each model it
        returned can do, which costs one request per model, so *report* is handed their number
        before that starts.  Meant for a background thread: the classification may wait for a
        server.
        """
        listing = self._providers.list_provider_models_checked(provider, base_url=base_url)
        if not is_self_hosted(provider):
            return listing
        report(len(listing.models))
        self.classify_ollama_models(listing.models, base_url)
        return listing

    def cached_models_to_pick(self, provider: str, *, base_url: str) -> ModelListing | None:
        """Return the list a picker can show at once, or ``None`` where one is to be fetched.

        A server the teacher runs has no cached list: its models change whenever one is pulled or
        removed, and asking costs nothing next to classifying what comes back.
        """
        if is_self_hosted(provider):
            return None
        return self._providers.get_cached_listing(provider, base_url=base_url)

    def rate_ollama_models(
        self,
        tags: Sequence[str],
        task: ModelCategory,
        profile: HardwareProfile,
        ollama_url: str,
        *,
        cached_only: bool = False,
        system_memory_gb: float | None = None,
        card_gb: float | None = None,
        machine_factor: float | None = None,
    ) -> list[ModelRating]:
        """Return a :class:`ModelRating` per tag — the single rating path for widgets.

        Pass ``cached_only=True`` from the GUI thread (after a background thread
        has classified the tags); the default may contact the server for tags
        that are not catalogued.  *system_memory_gb* is the memory of the computer that
        runs the models (``HardwareDetection.system_memory_gb``): with it, a model too big
        for the graphics card but within reach of that memory is rated slow, not too large.
        *card_gb* is the graphics memory models can use there (``HardwareDetection.card_gb``);
        ``None`` assumes the size the profile stands for.  *machine_factor* is how much slower
        this computer is than the reference machine, for the speed a model is expected to
        reach; ``None`` asks the owner of the measurements, and a caller that gets nothing
        leaves every rating without one.
        """
        factor = (
            machine_factor
            if machine_factor is not None
            else self._machine_factor_of(ollama_url, task)
        )
        classification = self.classify_ollama_models(tags, ollama_url, cached_only=cached_only)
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
        """Return a rating per tag on the computer *detection* describes, as *setting* reads it.

        The profile, the computer's memory and its card come from *detection*; a profile the
        teacher chose by hand decides over it.
        """
        return self.rate_ollama_models(
            tags,
            task,
            active_profile(detection, setting),
            ollama_url,
            cached_only=cached_only,
            system_memory_gb=detection.system_memory_gb if detection is not None else None,
            card_gb=detection.card_gb if detection is not None else None,
        )


@dataclass(frozen=True)
class ContextChoice:
    """What the context setting changes on this computer, and the windows ``"auto"`` gives."""

    applies: bool
    """Whether any value of the setting changes a window."""

    auto_review: int
    """The window the content review gets with ``"auto"``."""

    auto_proofreading: int
    """The window proofreading gets with ``"auto"``."""


def context_choice(
    *,
    proofreading_provider: str,
    proofreading_model: str,
    review_provider: str,
    review_model: str,
    card_gb: float | None,
) -> ContextChoice:
    """Return what the context setting changes, and the windows ``"auto"`` gives.

    *card_gb* is the graphics memory of a detection the caller already has; ``None`` means there
    is no card to grow into (a computer without one, a remote server, a hand-picked profile).
    Nothing here does I/O.

    The content review is assumed to run: whether it does is a checkbox in the main window, not
    a setting, so the page cannot know.  Where it does not run, the setting changes nothing and
    the tooltip says so.
    """

    def windows(setting: str) -> RunWindows:
        return stage_windows(
            setting,
            proofreading_model=proofreading_model,
            evaluation_model=review_model,
            proofreading_local=is_self_hosted(proofreading_provider),
            evaluation_local=is_self_hosted(review_provider),
            evaluation_runs=True,
            card_gb=card_gb,
        )

    auto = windows("auto")
    largest = windows(str(CONTEXT_STEPS[-1]))
    smallest = windows(str(BASE_NUM_CTX))
    return ContextChoice(
        applies=(largest.proofreading, largest.evaluation)
        != (smallest.proofreading, smallest.evaluation),
        auto_review=auto.evaluation,
        auto_proofreading=auto.proofreading,
    )
