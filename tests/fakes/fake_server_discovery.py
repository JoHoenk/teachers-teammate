"""The server search as a test scripts it: what each search finds, and which ones were asked.

``ServerDiscovery`` keeps nothing: it asks this computer, and — only when the teacher asked for it
— the network around it.  A test hands one of these to
:class:`~teachers_teammate.application.ai_resources._servers.OllamaServerService`, so the service's rule
that the network is searched only on request stays the real one, and no address is contacted.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import threading

from teachers_teammate.application.ports import ServerDiscovery
from teachers_teammate.domain.ollama_discovery import DiscoveredServer


class FakeServerDiscovery:
    """The servers a test's app can see: the hits it was scripted with, the searches it recorded."""

    def __init__(
        self,
        *,
        here: Sequence[DiscoveredServer] = (),
        on_network: Sequence[DiscoveredServer] = (),
    ) -> None:
        #: What ``this_computer`` finds.
        self.here = list(here)
        #: What ``network`` finds.
        self.on_network = list(on_network)
        #: How often this computer was searched.
        self.computer_searches = 0
        #: Each network search, with the event it could have been stopped by.
        self.network_searches: list[threading.Event | None] = []

    def this_computer(self) -> list[DiscoveredServer]:
        """Return the scripted servers of this computer, counting the search."""
        self.computer_searches += 1
        return list(self.here)

    def network(
        self,
        *,
        stop: threading.Event | None = None,
        on_found: Callable[[DiscoveredServer], None] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> list[DiscoveredServer]:
        """Return the scripted network hits, reporting each as a search that asks them does."""
        self.network_searches.append(stop)
        for server in self.on_network:
            if on_found is not None:
                on_found(server)
        if on_progress is not None:
            on_progress(len(self.on_network), len(self.on_network))
        return list(self.on_network)


def as_server_discovery(discovery: FakeServerDiscovery) -> ServerDiscovery:
    """Return *discovery* as the port, so the type checker holds it to it."""
    return discovery
