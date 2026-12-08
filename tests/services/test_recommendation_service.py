"""What the hardware probe, the model classification and the ratings answer.

The service owns three caches (the process-lifetime probe, the classifications per server, the
server facts behind the speed estimates are elsewhere) — these tests pin what it tells the GUI:
which profile this computer gets, which models fit on it, and what changes when a pull finished.
"""

from __future__ import annotations

from collections.abc import Mapping
import logging

import pytest
from tests.fakes.fake_hardware_probe import FakeHardwareProbe, as_hardware_probe
from tests.fakes.fake_ollama_server import FakeOllamaServer, service_over, snapshot_of

from .._places import locate
from teachers_teammate.application.ai_resources import (
    ModelRecommendationService,
    ProviderModels,
)
from tests.conftest import make_api_keys
from tests.fakes.fake_provider_plugins import FakeProviderPlugins
from tests.fakes.fake_secret_store import FakeSecretStore
from teachers_teammate.domain.hardware_profile import (
    DetectionReason,
    HARDWARE_PROFILES,
    HardwareDetection,
    HardwareProfile,
    HardwareProfileSetting,
    profile_setting,
)
from teachers_teammate.domain.model_catalog import ModelCategory, ModelUses
from teachers_teammate.domain.model_listing import ModelListing
from teachers_teammate.domain.ollama_snapshot import ServerSnapshot
from teachers_teammate.domain.model_fit import best_model
from teachers_teammate.domain.providers import default_model
from teachers_teammate.domain.system_facts import GpuInfo
from teachers_teammate.messages import detail

_URL = "http://127.0.0.1:11434"
_REMOTE_URL = "http://192.168.1.50:11434"


def _effective_model(provider: str, model: str) -> str:
    """Resolve a model the way the provider service does: a named one, else the default."""
    return model or default_model(provider)


def _models(server: FakeOllamaServer, online: FakeProviderPlugins | None = None) -> ProviderModels:
    """Return the provider models over the same scripted server, as the app wires them."""
    return ProviderModels(
        ollama=service_over(server),
        credentials=make_api_keys(FakeSecretStore()),
        online=online or FakeProviderPlugins(),
    )


def _service(
    *,
    machine_factor: float | None = None,
    server: FakeOllamaServer | None = None,
    hardware: FakeHardwareProbe | None = None,
) -> ModelRecommendationService:
    """Return the service, wired as the app wires it, on a scripted computer and server."""
    scripted = server if server is not None else FakeOllamaServer()
    return _service_over(scripted, hardware=hardware, machine_factor=machine_factor)


def _service_over(
    scripted: FakeOllamaServer,
    *,
    models: ProviderModels | None = None,
    machine_factor: float | None = None,
    hardware: FakeHardwareProbe | None = None,
) -> ModelRecommendationService:
    """Return the service over *scripted*, with the models of the same server by default."""
    return ModelRecommendationService(
        effective_model=_effective_model,
        machine_factor=(
            (lambda _url, _category: machine_factor) if machine_factor is not None else None
        ),
        hardware=as_hardware_probe(hardware if hardware is not None else FakeHardwareProbe()),
        ollama=service_over(scripted),
        models=models or _models(scripted),
        locate=locate,
    )


# ── this computer ───────────────────────────────────────────────────────────


@pytest.mark.criterion("Hardware_Profile_Override_I_Can_Change_It")
def test_resolve_hardware_profile_manual_setting_skips_detection(monkeypatch) -> None:
    """
    Given  a concrete hardware_profile setting ("16gb")
    When   resolve_hardware_profile is called
    Then   a MANUAL detection is returned and no detection runs
    """
    service = _service()
    calls: list[str] = []
    monkeypatch.setattr(service, "detect_hardware", lambda url, **_kw: calls.append(url))
    detection = service.resolve_hardware_profile(HardwareProfileSetting.CARD_16GB, _URL)
    assert detection.profile == "16gb"
    assert detection.reason is DetectionReason.MANUAL
    assert calls == []


@pytest.mark.criterion("Model_Recommendation_By_Hardware_Computer_Has_A_Type")
def test_detect_hardware_probes_this_computer_once(monkeypatch) -> None:
    """
    Given  a computer with one 8 GB card
    When   detect_hardware is called repeatedly, also with differently written URLs
    Then   the probe runs once (process-lifetime probe); refresh probes again
    """
    probe = FakeHardwareProbe(cards=[GpuInfo("nvidia", "RTX 4060", 8188)])
    service = _service(hardware=probe)
    first = service.detect_hardware(_URL)
    second = service.detect_hardware(_URL)
    # Editing the URL (trailing slash, host spelling) must not probe again.
    third = service.detect_hardware("http://localhost:11434/")
    assert first.profile == "8gb"
    assert first.reason is DetectionReason.GPU_DETECTED
    assert second == first
    assert third == first
    assert [ask for ask in probe.asked if ask == "gpus"] == ["gpus"]

    refreshed = service.detect_hardware(_URL, refresh=True)
    assert isinstance(refreshed, HardwareDetection)
    assert [ask for ask in probe.asked if ask == "gpus"] == ["gpus", "gpus"]


@pytest.mark.criterion("Hardware_Profile_Override_Ollama_Elsewhere_Assumes_8_Gb")
def test_detect_hardware_remote_url_skips_local_gpus(monkeypatch) -> None:
    """
    Given  an Ollama URL pointing at another computer
    When   detect_hardware is called
    Then   the REMOTE profile is returned without probing this computer
    """
    probe = FakeHardwareProbe(cards=[GpuInfo("nvidia", "RTX 4060", 8188)])

    detection = _service(hardware=probe).detect_hardware(_REMOTE_URL)
    assert probe.asked == []
    assert detection.profile == "8gb"
    assert detection.reason is DetectionReason.REMOTE_SERVER
    assert detection.host == "192.168.1.50"
    assert detection.gpu_name is None


def test_resolve_hardware_profile_unknown_setting_treated_as_auto(monkeypatch) -> None:
    """
    Given  an invalid hardware_profile setting value
    When   resolve_hardware_profile is called
    Then   the value is treated as "auto" and detection runs
    """
    probe = FakeHardwareProbe(cards=[GpuInfo("nvidia", "RTX 4060", 8188)])

    detection = _service(hardware=probe).resolve_hardware_profile(profile_setting("bogus"), _URL)
    assert detection.profile == "8gb"
    assert detection.reason is DetectionReason.GPU_DETECTED


@pytest.mark.criterion("Model_Recommendation_By_Hardware_Computer_Has_A_Type")
@pytest.mark.criterion("Model_Recommendation_By_Hardware_Marks_What_Does_Not_Fit")
def test_detect_hardware_reports_the_computers_memory_from_the_probe(monkeypatch) -> None:
    """
    Given  a computer with a 16 GB card and 32 GB of memory
    When   detect_hardware is called for the local server
    Then   the detection carries both, and a model too big for the card is rated slow with it
    """
    probe = FakeHardwareProbe(cards=[GpuInfo("nvidia", "RTX 3080", 16384)], system_gb=32.0)
    service = _service(hardware=probe)

    detection = service.detect_hardware(_URL)

    assert (detection.profile, detection.memory_gb, detection.system_memory_gb) == (
        HardwareProfile.CARD_16GB,
        16.0,
        32.0,
    )
    rating = service.rate_ollama_models(
        ["gpt-oss:20b"], "general", HardwareProfile.CARD_8GB, _URL, system_memory_gb=32.0
    )[0]
    assert rating.suitability.value == "slow"


def test_rating_for_a_detection_follows_it_unless_a_profile_was_chosen(monkeypatch) -> None:
    """
    Given  a detected computer with a 16 GB card and 32 GB of memory
    When   a model is rated for that detection, with the profile left to the app and chosen by hand
    Then   the first rating is the detection's own, the second follows the chosen profile
    """
    probe = FakeHardwareProbe(cards=[GpuInfo("nvidia", "RTX 3080", 16384)], system_gb=32.0)
    service = _service(hardware=probe)
    detection = service.detect_hardware(_URL)
    tags = ["gpt-oss:20b"]

    automatic = service.rate_for(tags, "general", detection, HardwareProfileSetting.AUTO, _URL)
    chosen = service.rate_for(tags, "general", detection, HardwareProfileSetting.CPU, _URL)

    assert automatic == service.rate_ollama_models(
        tags,
        "general",
        detection.profile,
        _URL,
        system_memory_gb=detection.system_memory_gb,
        card_gb=detection.card_gb,
    )
    assert chosen == service.rate_ollama_models(
        tags,
        "general",
        HardwareProfile.CPU,
        _URL,
        system_memory_gb=detection.system_memory_gb,
        card_gb=detection.card_gb,
    )


def test_a_chosen_profile_carries_the_memory_only_for_a_local_server(monkeypatch) -> None:
    """
    Given  a chosen profile ("8gb") and a computer with 32 GB of memory
    When   it is resolved for the local server and for a server on another computer
    Then   the local one reports the memory without probing the graphics card; the remote one
           reports none (that memory belongs to another computer)
    """
    probe = FakeHardwareProbe(cards=[GpuInfo("nvidia", "RTX 4060", 8188)], system_gb=32.0)
    service = _service(hardware=probe)

    local = service.resolve_hardware_profile(HardwareProfileSetting.CARD_8GB, _URL)
    remote = service.resolve_hardware_profile(HardwareProfileSetting.CARD_8GB, _REMOTE_URL)

    assert local.system_memory_gb == 32.0
    assert remote.system_memory_gb is None
    assert "gpus" not in probe.asked  # a chosen profile never probes the graphics card


def test_a_chosen_profile_on_apple_silicon_carries_no_separate_memory(monkeypatch) -> None:
    """
    Given  an Apple Silicon computer (its graphics share is part of the shared memory)
    When   a profile is chosen by hand for the local server
    Then   no separate memory figure is reported, so a model is not offloaded into memory
           the profile already counts
    """
    probe = FakeHardwareProbe(apple_gb=16.0, system_gb=16.0)

    detection = _service(hardware=probe).resolve_hardware_profile(
        HardwareProfileSetting.CARD_8GB, _URL
    )

    assert detection.system_memory_gb is None


def test_hardware_detection_is_logged(monkeypatch, caplog) -> None:
    """
    Given  a probe of this computer
    When   detect_hardware is called
    Then   the probe and the resulting profile are logged, so a wrong suggestion can be traced
    """
    probe = FakeHardwareProbe(cards=[GpuInfo("nvidia", "RTX 3080", None)], system_gb=16.0)

    with caplog.at_level(logging.INFO):
        _service(hardware=probe).detect_hardware(_URL)

    text = caplog.text
    assert "Probed this computer" in text and "RTX 3080" in text
    assert "Hardware profile" in text and "gpu_memory_unknown" in text


def test_the_local_hardware_is_served_from_the_shared_probe(monkeypatch) -> None:
    """
    Given  hardware detection that already probed this computer
    When   the local hardware is asked for afterwards
    Then   the machine is not probed a second time
    """
    probe = FakeHardwareProbe(cards=[GpuInfo("nvidia", "RTX 4060", 8188)])
    service = _service(hardware=probe)
    service.detect_hardware(_URL)
    hardware = service.local_hardware()
    assert [name for name, _gb in hardware.gpus] == ["RTX 4060"]
    assert [ask for ask in probe.asked if ask == "gpus"] == ["gpus"]


def test_the_free_memory_and_the_live_load_are_read_on_demand(monkeypatch) -> None:
    """
    Given  a computer whose free memory, graphics load and processor load the probe can read
    When   the "My computer" line and the System Monitor ask for them
    Then   the figures are read fresh, never taken from the detection cache
    """
    from teachers_teammate.domain.system_facts import GpuUsage, SystemUsage  # noqa: PLC0415

    system = SystemUsage(cpu_percent=12.0, ram_percent=50.0, ram_used_gb=8.0, ram_total_gb=16.0)
    probe = FakeHardwareProbe(free_gb=6.5, card_usage=GpuUsage(37), usage=system)
    service = _service(hardware=probe)

    assert service.available_memory_gb() == 6.5
    assert service.read_gpu_usage() == GpuUsage(37)
    assert service.read_system_usage() == system


# ── classification and ratings ──────────────────────────────────────────────


def test_classify_ollama_models_uses_the_catalog_and_asks_about_unknown_tags() -> None:
    """
    Given  a mix of catalogued and custom model tags
    When   classify_ollama_models is called
    Then   catalogued tags resolve from the catalog and only the custom ones are asked of the
           service that owns the server, which is where a capability answer is kept
    """
    server = FakeOllamaServer(
        capabilities=lambda tag: frozenset({"vision"}) if "vl" in tag else frozenset({"completion"})
    )
    service = _service(server=server)

    tags = ["qwen3-vl:8b", "my-custom-vl:latest", "my-custom-text:latest"]
    result = service.classify_ollama_models(tags, _URL)

    assert result["qwen3-vl:8b"] == frozenset({"ocr"})
    # A model that can read images may be used for reading AND writing.
    assert result["my-custom-vl:latest"] == frozenset({"ocr", "general"})
    assert result["my-custom-text:latest"] == frozenset({"general"})
    assert sorted(server.asked) == ["my-custom-text:latest", "my-custom-vl:latest"]


def test_unreachable_server_is_asked_once_not_per_model() -> None:
    """
    Given  several custom models and a server that cannot be reached
    When   they are classified
    Then   the server is contacted only for the first model (one timeout, not one per
           model), every model maps to None, and a later call asks again
    """
    from teachers_teammate.exceptions import OllamaUnreachableError  # noqa: PLC0415

    def down(_tag: str) -> frozenset[str] | None:
        raise OllamaUnreachableError(detail("down"))

    server = FakeOllamaServer(capabilities=down)
    service = _service(server=server)
    asked, timeouts = server.asked, server.capability_timeouts
    tags = ["a:latest", "b:latest", "c:latest"]
    assert service.classify_ollama_models(tags, _URL) == dict.fromkeys(tags)
    assert asked == ["a:latest"]
    assert timeouts and all(0 < t <= 5 for t in timeouts)  # a short, bounded wait

    service.classify_ollama_models(tags, _URL)
    assert asked == ["a:latest", "a:latest"]  # nothing was cached


def test_cached_only_classification_never_contacts_the_server() -> None:
    """
    Given  a custom model that is not classified yet
    When   classify_ollama_models is called with cached_only=True
    Then   the server is not contacted and the model maps to None
    """
    service = _service()  # its server raises whenever it is asked

    result = service.classify_ollama_models(
        ["qwen3-vl:8b", "custom:latest"], "http://x:1", cached_only=True
    )
    assert result == {"qwen3-vl:8b": frozenset({"ocr"}), "custom:latest": None}


def test_rate_ollama_models_rates_catalog_and_custom_models() -> None:
    """
    Given  a catalogued model and a custom vision model on the server
    When   rate_ollama_models is called for the reading task on 8 GB
    Then   the catalog model is BEST with its memory/note and the custom one is
           a WORKS model for reading (the single rating path of the widgets)
    """
    from teachers_teammate.domain.model_fit import Suitability  # noqa: PLC0415

    service = _service(server=FakeOllamaServer(capabilities=lambda _tag: frozenset({"vision"})))
    ratings = service.rate_ollama_models(
        ["qwen3-vl:8b", "my-vision:latest"], "ocr", HardwareProfile.CARD_8GB, _URL
    )
    best, custom = ratings
    assert best.suitability is Suitability.GOOD  # BEST on 8 GB is the default reading model
    assert best.memory_gb == 7.0
    assert best.note
    assert custom.suitability is Suitability.WORKS
    assert custom.model_uses == frozenset({"ocr", "general"})
    assert custom.memory_gb is None


def test_a_rating_carries_how_much_slower_this_computer_is() -> None:
    """
    Given  two services, one of them on a computer that is half as fast as the reference machine
    When   the widgets rate a catalogued writing model
    Then   the fast one's rating carries no speed guess and the slow one's carries the band,
           so the widget never promises the reference machine's speed here
    """
    from teachers_teammate.domain.performance_estimate import SpeedBand, SpeedSource  # noqa: PLC0415

    unknown = _service().rate_ollama_models(
        ["gemma4:e4b"], "general", HardwareProfile.CARD_8GB, _URL
    )[0]
    measured = _service(machine_factor=0.5).rate_ollama_models(
        ["gemma4:e4b"], "general", HardwareProfile.CARD_8GB, _URL
    )[0]

    assert unknown.speed is None  # nothing measured on this server: no guess
    assert measured.speed is SpeedBand.OK
    assert measured.speed_source is SpeedSource.EXPECTED


# ── first start ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("profile", HARDWARE_PROFILES)
@pytest.mark.criterion("Recommended_Models_On_First_Start_Pre_Selects_And_Lists")
def test_first_run_model_settings_return_best_models(profile: HardwareProfile) -> None:
    """
    Given  a hardware profile
    When   first_run_model_settings is called
    Then   ocr_model is the BEST reading model and correction/evaluate are the
           BEST writing model for that profile
    """
    settings = _service().first_run_model_settings(profile)
    assert settings["ocr_model"] == best_model("ocr", profile)
    assert settings["correction_model"] == best_model("general", profile)
    assert settings["evaluate_model"] == best_model("general", profile)


def test_first_run_model_settings_respect_the_main_memory() -> None:
    """
    Given  a computer in the 8gb profile with 10 GB of main memory, so the tier's 9.5 GB quality
           model does not fit next to the system's reserve
    When   first_run_model_settings is called with those figures
    Then   the writing steps get the tier's speed alternative, gemma4:e2b
    """
    settings = _service().first_run_model_settings(HardwareProfile.CARD_8GB, system_memory_gb=10.0)
    assert settings["correction_model"] == "gemma4:e2b"
    assert settings["evaluate_model"] == "gemma4:e2b"


# ── the context choice ──────────────────────────────────────────────────────


def test_the_context_choice_resolves_the_models_a_run_would_use() -> None:
    """
    Given  settings that leave both models empty
    When   context_choice is asked what "auto" gives
    Then   the resolved models decide it (an empty field is the default model, not "none")
    """
    asked: list[tuple[str, str]] = []

    def effective_model(provider: str, model: str) -> str:
        asked.append((provider, model))
        return model or default_model(provider)

    server = FakeOllamaServer()
    service = ModelRecommendationService(
        effective_model=effective_model,
        hardware=as_hardware_probe(FakeHardwareProbe()),
        ollama=service_over(server),
        models=_models(server),
        locate=locate,
    )
    settings: Mapping[str, object] = {
        "correction_provider": "ollama",
        "correction_model": "",
        "evaluate_provider": "ollama",
        "evaluate_model": "",
        "proofreading_context": "auto",
    }

    choice = service.context_choice(settings, card_gb=8.0)

    assert asked == [("ollama", ""), ("ollama", "")]  # both steps, each on the default model
    assert choice.auto_proofreading > 0 and choice.auto_review > 0


# ── the list a picker fills itself with ─────────────────────────────────────


def test_a_server_the_teacher_runs_is_listed_then_classified_and_never_cached() -> None:
    """
    Given  a server with one catalogued and one custom model
    When   a picker asks for the models of the self-hosted service
    Then   the number of models is reported before they are classified, the custom one is asked
           of the server, and there is no list to show from a cache even right after
    """
    server = FakeOllamaServer(
        answer=snapshot_of("0.9.0", {"qwen3-vl:8b": "a", "custom:latest": "b"}),
        capabilities=lambda _tag: frozenset({"completion"}),
    )
    service = _service(server=server)
    reported: list[int] = []

    listing = service.models_to_pick("ollama", base_url=_URL, report=reported.append)

    assert listing.models == ["qwen3-vl:8b", "custom:latest"]
    assert reported == [2]
    assert server.asked == ["custom:latest"]
    assert service.cached_models_to_pick("ollama", base_url=_URL) is None


def test_a_server_that_cannot_be_asked_says_so_and_nothing_is_classified() -> None:
    """
    Given  a server that is unreachable
    When   a picker asks for the models of the self-hosted service
    Then   the list is the failed one, with its reason, and no model is asked about
    """
    server = FakeOllamaServer(answer=ServerSnapshot(unreachable=detail("down")))
    service = _service(server=server)

    listing = service.models_to_pick("ollama", base_url=_URL, report=lambda _count: None)

    assert (listing.source, listing.models) == ("failed", [])
    assert server.asked == []


def test_an_online_service_is_listed_at_once_and_remembered() -> None:
    """
    Given  an online service whose list is live
    When   a picker asks for it twice
    Then   nothing is classified or reported, the vendor is asked once, and the second ask finds
           the list in the cache
    """
    server = FakeOllamaServer()
    online = FakeProviderPlugins(lambda *_a, **_k: ModelListing(["gpt-a", "gpt-b"]))
    service = _service_over(server, models=_models(server, online))
    reported: list[int] = []

    assert service.cached_models_to_pick("openai", base_url=_URL) is None
    first = service.models_to_pick("openai", base_url=_URL, report=reported.append)
    cached = service.cached_models_to_pick("openai", base_url=_URL)

    assert first.models == ["gpt-a", "gpt-b"]
    assert reported == []
    assert server.asked == []
    assert cached is not None and cached.models == ["gpt-a", "gpt-b"]
    assert len(online.asked) == 1


@pytest.mark.criterion("Model_Recommendation_By_Hardware_Computer_Has_A_Type")
@pytest.mark.parametrize(
    ("cards", "expected"),
    [
        ([], "cpu"),
        ([GpuInfo("nvidia", "RTX 4060", 8188)], "8gb"),
        ([GpuInfo("nvidia", "RTX 4090", 24564)], "16gb"),
    ],
)
def test_the_graphics_card_decides_the_type_of_the_computer(
    cards: list[GpuInfo], expected: str
) -> None:
    """
    Given  a computer without a graphics card, with a small one, and with a large one
    When   the app looks at its hardware
    Then   it is one of three types
    """
    detection = _service(hardware=FakeHardwareProbe(cards=cards)).detect_hardware(_URL)

    assert detection.profile == expected
