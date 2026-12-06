"""Which AI services a picker lists, and where each of them runs.

The list under "AI service" is the same wherever it appears: every provider the app declares,
grouped by where it processes the text — a server the teacher runs, then the EU, then everything
else — each marked with what it still needs.  That is a rule about the app's providers, not about
a widget, so it is answered here; the widget only picks the words for it.

The package scan behind the "not installed" mark reads the import path, so the answer is kept
until an install may have changed it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
import threading

from ...domain.data_location import DataLocation, DataRegion, StageLocation
from ._providers import ProviderService


class ServicePlace(StrEnum):
    """Where an AI service processes the text, as the list groups and writes it."""

    THIS_COMPUTER = "this_computer"
    ANOTHER_COMPUTER = "another_computer"
    ONLINE = "online"
    """The teacher's own server on a public host: the text crosses the internet to reach it."""
    EU = "eu"
    OUTSIDE_EU = "outside_eu"
    """Outside the EU also covers a vendor that does not say where it processes the text."""


@dataclass(frozen=True)
class ServiceOffer:
    """One AI service as a picker offers it: its name, its place, and what it still needs."""

    provider: str
    name: str
    place: ServicePlace
    needs_package: bool
    needs_key: bool


#: The place of a service the teacher runs, from what its server answered.
_SELF_HOSTED_PLACES = {
    DataLocation.THIS_COMPUTER: ServicePlace.THIS_COMPUTER,
    DataLocation.OTHER_COMPUTER: ServicePlace.ANOTHER_COMPUTER,
    DataLocation.ONLINE: ServicePlace.ONLINE,
}


class ServiceOffers:
    """The AI services a picker offers, grouped by where they run."""

    def __init__(
        self, *, providers: ProviderService, locate_llm: Callable[[str, str, str], StageLocation]
    ) -> None:
        """Create the service.

        Args:
            providers: The providers the app declares: their names, their keys, their packages.
            locate_llm: ``(provider, model, ollama_url)`` → where that step runs; the same
                classification the hint line under the list reads, so mark and hint agree.
        """
        self._providers = providers
        self._locate_llm = locate_llm
        self._packages: dict[str, str | None] = {}
        #: The list is asked for from the GUI today, but nothing ties a caller to one thread.
        self._package_lock = threading.Lock()

    def grouped(
        self, ollama_url: str, *, self_hosted: bool = True, rescan_packages: bool = False
    ) -> tuple[tuple[ServiceOffer, ...], ...]:
        """Return every AI service, grouped by where it runs, each with what it still needs.

        Order: the services the teacher runs (this computer, or the one server set in Settings), then the
        online services in the EU, then every other online service.  Inside a group they are
        sorted by name.  ``self_hosted=False`` leaves the local ones out: a place that offers only
        online services (the Setup Assistant's proofreading page) must not offer a model it
        cannot download there.  *rescan_packages* looks for the providers' packages again, which
        is what an install makes necessary.
        """
        packages = self._packages_of(rescan=rescan_packages)
        own: list[ServiceOffer] = []
        eu: list[ServiceOffer] = []
        other: list[ServiceOffer] = []
        for provider in self._providers.list_providers():
            info = self._providers.get_provider_info(provider)
            location = self._locate_llm(provider, "", ollama_url)
            if info is not None and info.self_hosted:
                if not self_hosted:
                    continue
                bucket, place = own, _SELF_HOSTED_PLACES[location.location]
            elif location.data_region is DataRegion.EU:
                bucket, place = eu, ServicePlace.EU
            else:
                bucket, place = other, ServicePlace.OUTSIDE_EU
            bucket.append(
                ServiceOffer(
                    provider=provider,
                    name=self._providers.display_name(provider),
                    place=place,
                    needs_package=bool(packages.get(provider)),
                    needs_key=self._providers.provider_key_missing(provider),
                )
            )
        return tuple(
            tuple(sorted(group, key=lambda offer: offer.name.lower())) for group in (own, eu, other)
        )

    def _packages_of(self, *, rescan: bool) -> dict[str, str | None]:
        """Return ``{provider: pip name of the package it misses, or None}``, scanned when asked."""
        with self._package_lock:
            if rescan or not self._packages:
                self._packages = {
                    provider: self._providers.missing_provider_package(provider)
                    for provider in self._providers.list_providers()
                }
            return dict(self._packages)
