"""The Ollama server: what it answered, what it can do, its status and its pulls.

One place asks the server anything, so the address a teacher typed is used everywhere and never
replaced by a default of this computer.  What the server answered is kept here too: its version
and what it has installed are one answer, and a pull or a restart changes all of it at once.
The asking itself is three ports' — ``OllamaServer`` for the address, ``OllamaProgram`` for the
program on this computer, ``ServerDiscovery`` for the servers around it — each of which keeps
nothing, so a test fakes one call and gets this service's memory and policy.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import threading
import time
from typing import TYPE_CHECKING

from ...domain.ollama_address import (
    ServerLocator,
    ServerPlace,
    normalize_ollama_url,
)
from ...domain.ollama_discovery import (
    STATUS_TIMEOUT_S,
    DiscoveredServer,
    DiscoveryScope,
    OllamaState,
    WaitDetail,
    WaitKind,
    ollama_state,
)
from ...domain.ollama_snapshot import SNAPSHOT_TTL_S, ServerSnapshot
from ...domain.system_facts import ServerActivity, generating
from ...exceptions import OllamaUnreachableError
from ...messages import cannot_reach

if TYPE_CHECKING:
    from ..ports import OllamaProgram, OllamaServer, ServerDiscovery


@dataclass(frozen=True)
class OllamaStatus:
    """What the app knows about Ollama at an address, and what it can do about it."""

    state: OllamaState
    #: Whose computer the address is on: the line words it and sets how often it asks.
    place: ServerPlace
    #: The server's version (``""`` when it did not answer).
    version: str = ""
    #: How many models it has downloaded (``None`` when it did not answer).
    model_count: int | None = None
    #: The app can start it from here (only ``NOT_RUNNING`` on Windows and macOS).
    can_start: bool = False


class OllamaServerService:
    """Asks the Ollama server at the configured address what it has and what it is doing.

    It also remembers the answer: which models are installed, their digests and the server's
    version are one snapshot, taken again when it is older than ``SNAPSHOT_TTL_S``, when it
    listed no model, or when something changed the server (a pull).  What is in memory
    (``/api/ps``) is never kept.
    """

    def __init__(
        self,
        *,
        server: OllamaServer,
        program: OllamaProgram,
        discovery: ServerDiscovery,
        clock: Callable[[], float] = time.monotonic,
        locate: ServerLocator,
    ) -> None:
        """Create the service over the three ports it asks.

        Args:
            server: Asks one address what it has, what a model can do and what is in memory.
                The composition hands over the app's one adapter; a test hands over a fake and
                gets this service's memory and policy, not the server's replacements.
            program: Says whether the Ollama program is on this computer, and starts it.  Looked
                for only when no server answered, so a running server costs no file system look.
            discovery: Finds the servers on this computer and, on request, on the network.
            clock: What the age of a snapshot is measured with; a test replaces it.
            locate: Says whose computer an address is; the composition hands over the one that
                reads this computer's names.
        """
        self._server = server
        self._program = program
        self._discovery = discovery
        self._clock = clock
        self._locate = locate
        # One lock around the dicts, never held during a request: the GUI thread reads what is
        # held while a background thread asks the server.
        self._lock = threading.Lock()
        self._snapshots: dict[str, tuple[float, ServerSnapshot]] = {}
        # Counts the forgets per address: an answer asked for before a forget is not kept.
        self._generations: dict[str, int] = {}
        self._capabilities: dict[tuple[str, str], frozenset[str]] = {}
        # The ``expires_at`` of the previous look at ``/api/ps``, per address: what tells a
        # generating model from an idle one.  Only the wording of a note reads it.
        self._expiries: dict[str, dict[str, str]] = {}

    # ── what the server answered ───────────────────────────────────────────

    def snapshot(
        self, url: str, *, max_age: float = SNAPSHOT_TTL_S, timeout: float | None = None
    ) -> ServerSnapshot:
        """Return what the server at *url* has, asking it when the held answer is too old.

        Blocking network call: run it on a background thread.  ``max_age=0`` always asks;
        *timeout* bounds the request (``None``: the client's own).  The latest answer is always
        held, but one that lists no model — nothing downloaded, or no connection — is asked
        again on the next look, so a model pulled in a terminal or a server started a moment
        later is noticed.
        """
        key = normalize_ollama_url(url)
        held = self._held(key, max_age)
        if held is not None and held.models:
            return held
        with self._lock:
            generation = self._generations.get(key, 0)
        snapshot = self._server.snapshot(key, timeout=timeout)
        with self._lock:
            if self._generations.get(key, 0) == generation:
                self._snapshots[key] = (self._clock(), snapshot)
        return snapshot

    def cached_snapshot(self, url: str, *, max_age: float | None = None) -> ServerSnapshot | None:
        """Return the latest answer held for *url* without asking the server, or ``None``.

        ``None`` means the app has not asked the server yet, or what it holds is older than
        *max_age* (``None``: any age).  The answer may be an unreachable one: that is how a
        reader tells "the server is gone" from "not asked yet".  Safe on the GUI thread.
        """
        return self._held(normalize_ollama_url(url), max_age)

    def forget(self, url: str) -> None:
        """Forget what the app knows about the server at *url*.

        For a pull (also one that failed or was stopped: it installed part of a model) and for
        a server that was restarted.  What a model can do is kept: a digest does not change
        meaning.
        """
        key = normalize_ollama_url(url)
        with self._lock:
            self._snapshots.pop(key, None)
            self._generations[key] = self._generations.get(key, 0) + 1

    def generation(self, url: str) -> int:
        """Return how often the answer of *url* was forgotten; read it before asking.

        Hand it back to :meth:`hold`, which keeps an answer only when nothing was forgotten in
        between.
        """
        key = normalize_ollama_url(url)
        with self._lock:
            return self._generations.get(key, 0)

    def hold(self, url: str, snapshot: ServerSnapshot, *, generation: int) -> None:
        """Keep *snapshot* as the latest answer of *url*, unless it was forgotten since.

        For AI resources only — the status look and the speed test, which ask the server
        themselves: what they saw and what the app knows then come from one answer.
        *generation* is what :meth:`generation` said before the request went out, so a pull or
        a restart meanwhile wins over this answer.  No window or command calls it.
        """
        key = normalize_ollama_url(url)
        with self._lock:
            if self._generations.get(key, 0) != generation:
                return
            self._snapshots[key] = (self._clock(), snapshot)

    def _held(self, key: str, max_age: float | None) -> ServerSnapshot | None:
        """Return the snapshot held for *key* if it is younger than *max_age* (``None``: any)."""
        with self._lock:
            entry = self._snapshots.get(key)
        if entry is None:
            return None
        return entry[1] if max_age is None or self._clock() - entry[0] < max_age else None

    def capabilities(
        self, url: str, tag: str, *, timeout: float, cached_only: bool = False
    ) -> frozenset[str] | None:
        """Return what *tag* can do on the server at *url*, or ``None`` when it cannot say.

        Held per digest of the tag: a tag is a name that can be re-pointed, so what an earlier
        pull of it could do says nothing about this one.  A tag the server reports no digest
        for is asked every time, and an unknown answer is never held.

        Raises:
            :exc:`~teachers_teammate.exceptions.OllamaUnreachableError`: *url* is unreachable,
                so a caller asking about several tags can stop asking.
        """
        key = normalize_ollama_url(url)
        if cached_only:
            snapshot = self.cached_snapshot(key)
        else:
            snapshot = self.snapshot(key, timeout=timeout)
            if snapshot.unreachable is not None:
                raise OllamaUnreachableError(cannot_reach(key, snapshot.unreachable))
        digest = "" if snapshot is None else snapshot.digest_of(tag)
        if digest:
            with self._lock:
                known = self._capabilities.get((key, digest))
            if known is not None:
                return known
        if cached_only:
            return None
        capabilities = self._server.capabilities(key, tag, timeout=timeout)
        if capabilities is not None and digest:
            with self._lock:
                self._capabilities[(key, digest)] = capabilities
        return capabilities

    def discover_ollama_servers(
        self,
        scope: DiscoveryScope = DiscoveryScope.THIS_COMPUTER,
        *,
        stop_event: threading.Event | None = None,
        on_found: Callable[[DiscoveredServer], None] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> list[DiscoveredServer]:
        """Return the Ollama servers that answer, searching as far as *scope* says.

        ``THIS_COMPUTER`` asks this computer and, inside WSL, the Windows computer behind it:
        a few addresses, quick and quiet.  ``NETWORK`` also asks the private network around
        this computer (up to 254 addresses per network card): the caller must only ask for it
        when the person did.  Blocking network calls: run it on a background thread.  Changes
        no setting; *on_found* / *on_progress* are called from worker threads.
        """
        found = self._discovery.this_computer()
        if on_found is not None:
            for server in found:
                on_found(server)
        if scope is DiscoveryScope.NETWORK:
            known = {server.url for server in found}
            found += [
                server
                for server in self._discovery.network(
                    stop=stop_event, on_found=on_found, on_progress=on_progress
                )
                if server.url not in known
            ]
        return found

    def ollama_status(self, url: str) -> OllamaStatus:
        """Return whether Ollama answers at *url*, and what the app can do about it.

        Asks the server now, with the status line's own timeout.  A whole answer (models and
        version) also becomes the snapshot the rest of the app reads; one that is not — no
        connection, or no version in time — leaves the held snapshot as it is, so a slow look
        never wipes what a run would use.  The program is looked for only when nothing
        answered.  Blocking network call: run it on a background thread.
        """
        normalized = normalize_ollama_url(url)
        generation = self.generation(normalized)
        snapshot = self._server.snapshot(normalized, timeout=STATUS_TIMEOUT_S)
        answered = snapshot.unreachable is None
        if answered and snapshot.version:
            self.hold(normalized, snapshot, generation=generation)
        server = self._locate(normalized)
        state = ollama_state(
            answered=answered,
            local_address=server.is_this_computer,
            program_found=False if answered else self._program.found(),
        )
        return OllamaStatus(
            state=state,
            place=server.place,
            version=snapshot.version if answered else "",
            model_count=len(snapshot.models) if answered else None,
            can_start=state is OllamaState.NOT_RUNNING and self._program.can_start(),
        )

    def list_ollama_model_sizes(self, url: str) -> dict[str, int]:
        """Return ``{model_name: size_bytes}`` for models installed in Ollama."""
        return self.snapshot(url).sizes()

    def activity(self, url: str, model: str = "") -> ServerActivity:
        """Return what the server at *url* holds in memory, and whether *model* is there.

        Never raises: an unreachable server reports nothing loaded and nothing busy.  A model
        whose expiry moved since the previous look is generating; that is this service's memory,
        not the port's, so a fresh adapter still tells a busy model from an idle one.
        """
        key = normalize_ollama_url(url)
        answer = self._server.activity(key, model)
        if not answer.reachable:
            return answer
        with self._lock:
            busy = generating(self._expiries.get(key, {}), answer.loaded)
            self._expiries[key] = {item.name: item.expires_at for item in answer.loaded}
        return replace(answer, busy=busy)

    def unload(self, url: str, model: str) -> None:
        """Drop *model* out of the server's memory at *url*, so it costs no memory any more."""
        self._server.unload(url, model)

    def warm_up(
        self, url: str, model: str, *, num_ctx: int, stop: threading.Event | None = None
    ) -> float | None:
        """Load *model* at *url* and return how long loading took; ``None`` when it was loaded.

        The speed test asks this before a step measures it: a model that is not in memory yet
        pays its load inside the first request, and a measurement that counted it would report
        a speed no file of a run reaches.
        """
        return self._server.warm_up(normalize_ollama_url(url), model, num_ctx=num_ctx, stop=stop)

    def wait_for(self, url: str, model: str) -> WaitDetail:
        """Return why *model* has to wait for another one at *url*, or nothing.

        A note, not a refusal: another model is in memory and busy, so the server finishes it
        and loads *model* before the first answer.
        """
        activity = self.activity(url, model)
        if activity.has(model):
            return WaitDetail()
        other = activity.busy_other_than(model) or next(iter(activity.loaded_names()), "")
        if not other:
            return WaitDetail()
        return WaitDetail(WaitKind.QUEUED, model, other)

    def pull_ollama_model(
        self,
        url: str,
        model_name: str,
        progress_cb: Callable[[str, float, float], None] | None = None,
        abort_event: threading.Event | None = None,
    ) -> None:
        """Pull (download) *model_name* from Ollama at *url*.

        The server is forgotten afterwards, whatever came of the pull: a pull that failed or
        was stopped can still have installed part of it.
        """
        try:
            self._server.pull(url, model_name, on_progress=progress_cb, stop=abort_event)
        finally:
            self.forget(url)

    def program_found(self) -> bool:
        """Return whether the Ollama program is installed on this computer."""
        return self._program.found()

    def can_start(self) -> bool:
        """Return whether the app can start Ollama from here (Windows and macOS only)."""
        return self._program.can_start()

    def start_ollama(self) -> None:
        """Start the Ollama program on this computer (background thread only).

        Does nothing when no program was found, or when the platform has no way to start it
        (on Linux the server is a system service).
        """
        self._program.start()

    def free_disk_gb(self) -> float | None:
        """Return the free space (GB) of the disk this computer's Ollama keeps its models on.

        Only meaningful for a server on this computer: a download lands on the disk the program
        writes to.  ``None``: no folder of that disk could be read.
        """
        return self._program.free_disk_gb()

    def place(self, url: str) -> ServerPlace:
        """Return where the server at *url* is: this computer, the Windows host, or elsewhere."""
        return self._locate(url).place
