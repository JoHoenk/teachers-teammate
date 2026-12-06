"""What the AI-service list offers: which services, where each runs, and what it still needs.

The list under "AI service" is the same wherever it appears, so the rule behind it is a service's
and not a widget's.  These tests read it without Qt and without a window.
"""

from __future__ import annotations

from teachers_teammate.application.ai_resources import ProviderService, ServiceOffers, ServicePlace
from teachers_teammate.application.data_flow import llm_location
from teachers_teammate.domain.providers import PROVIDERS
from tests.conftest import make_api_keys
from tests.fakes.fake_ollama_server import FakeOllamaServer, service_over
from tests.fakes.fake_provider_plugins import FakeProviderPlugins
from tests.fakes.fake_secret_store import FakeSecretStore

from .._places import locate

_URL = "http://127.0.0.1:11434"
_OTHER_COMPUTER_URL = "http://192.168.1.50:11434"


def _nothing(_names) -> frozenset[str]:
    """Return an import path on which no provider package is installed."""
    return frozenset()


def _providers(*, store: FakeSecretStore | None = None, importable=frozenset) -> ProviderService:
    """Return the provider service as the app wires it, over a scripted server and key store."""
    return ProviderService(
        ollama=service_over(FakeOllamaServer()),
        credentials=make_api_keys(store or FakeSecretStore(), environment=lambda _name: None),
        online=FakeProviderPlugins(),
        importable=importable,
    )


def _offers(providers: ProviderService) -> ServiceOffers:
    """Return the offers over *providers*, classified as the app classifies them."""
    return ServiceOffers(
        providers=providers,
        locate_llm=lambda provider, model, url: llm_location(
            provider, model, url, providers.get_provider_info, locate
        ),
    )


def _by_provider(groups) -> dict[str, object]:
    """Return every offer, by the provider it is."""
    return {offer.provider: offer for group in groups for offer in group}


def test_every_service_is_offered_once_in_the_group_of_the_place_it_runs() -> None:
    """
    Given  the providers the app declares, every package installed and no key
    When   the offers are grouped
    Then   each service appears once, in the order own server · EU · everything else, sorted by
           name inside its group, and no service misses a package
    """
    groups = _offers(_providers()).grouped(_URL)

    assert sorted(_by_provider(groups)) == sorted(PROVIDERS)
    assert [[offer.provider for offer in group] for group in groups] == [
        ["ollama"],
        ["mistral_eu"],
        ["anthropic", "cohere", "google", "mistral", "openai"],
    ]
    names = [[offer.name for offer in group] for group in groups]
    assert names == [sorted(group, key=str.lower) for group in names]
    assert [offer for group in groups for offer in group if offer.needs_package] == []


def test_the_address_of_the_server_decides_whose_computer_the_service_runs_on() -> None:
    """
    Given  the address on this computer, and one on a local network
    When   the offers are grouped for each
    Then   the service the teacher runs is on this computer, then on another one
    """
    own = _offers(_providers()).grouped(_URL)[0]
    elsewhere = _offers(_providers()).grouped(_OTHER_COMPUTER_URL)[0]

    assert [offer.place for offer in own] == [ServicePlace.THIS_COMPUTER]
    assert [offer.place for offer in elsewhere] == [ServicePlace.ANOTHER_COMPUTER]


def test_a_service_says_which_of_a_package_and_a_key_it_misses() -> None:
    """
    Given  a computer where no provider package can be imported and no key is set
    When   the offers are grouped
    Then   every service that declares a package misses it, the one that needs a key misses it
           too, and the service the teacher runs misses neither
    """
    offers = _by_provider(_offers(_providers(importable=_nothing)).grouped(_URL))

    assert sorted(name for name, offer in offers.items() if offer.needs_package) == sorted(
        name for name, info in PROVIDERS.items() if info.package
    )
    assert offers["openai"].needs_key is True
    assert offers["ollama"].needs_package is False
    assert offers["ollama"].needs_key is False


def test_a_key_the_app_holds_is_not_a_mark() -> None:
    """
    Given  no provider package, and the key of one service in the store
    When   the offers are grouped
    Then   that service says only that its package is missing
    """
    store = FakeSecretStore()
    store.set("OPENAI_API_KEY", "sk-x")

    offers = _by_provider(_offers(_providers(store=store, importable=_nothing)).grouped(_URL))

    assert offers["openai"].needs_package is True
    assert offers["openai"].needs_key is False


def test_a_place_that_cannot_download_a_model_leaves_the_local_service_out() -> None:
    """
    Given  the providers the app declares
    When   the offers are grouped for a place that offers online services only
    Then   the service the teacher runs is not offered, and the online ones keep their groups
    """
    online_only = _offers(_providers()).grouped(_URL, self_hosted=False)
    everywhere = _offers(_providers()).grouped(_URL)

    assert online_only[0] == ()
    assert list(online_only[1:]) == list(everywhere[1:])


def test_the_package_scan_is_kept_until_it_is_asked_for_again() -> None:
    """
    Given  a counting scan of the import path
    When   the offers are grouped twice, then once after an install
    Then   the scan runs once per package for the first answer, is kept for the second, and runs
           again on the third
    """
    scans: list[tuple[str, ...]] = []

    def importable(names) -> frozenset[str]:
        scans.append(tuple(names))
        return frozenset()

    offers = _offers(_providers(importable=importable))
    offers.grouped(_URL)
    first = len(scans)
    offers.grouped(_URL)
    offers.grouped(_URL, rescan_packages=True)

    assert first == len([info for info in PROVIDERS.values() if info.package])
    assert len(scans) == 2 * first
