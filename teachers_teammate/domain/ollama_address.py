"""An Ollama address read the same way everywhere: its form, its host, and whose computer it is.

Pure: what an address is made of, given as strings and as lookups handed in by the caller.  Which
names this computer answers to — its host name, its addresses, the Windows host behind a WSL
session — is read by :mod:`~teachers_teammate.infrastructure.ollama_host`; that module passes the
lookups to :func:`locate_server` and hands the answer on as a :data:`ServerLocator`.  The cheap
cases are answered without ever calling them.

Every classification of a step on Ollama (the badge, the refusal of online text recognition, the
number of tries) starts from one :class:`ServerAddress`, so they cannot disagree about an address.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from enum import StrEnum
from urllib.parse import urlparse

from .ollama_discovery import DEFAULT_SERVER_URL, ServerKind, classify_host, is_private_host


def normalize_ollama_url(url: str) -> str:
    """Return a normalized Ollama base URL.

    Accepts bare host:port inputs (for example ``127.0.0.1:11434``) and prepends ``http://`` so
    HTTP clients can use it directly.
    """
    cleaned = (url or "").strip()
    if not cleaned:
        return DEFAULT_SERVER_URL
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    return cleaned.rstrip("/")


def ollama_host(url: str) -> str:
    """Return the host name of the Ollama server at *url* (the default server when empty)."""
    normalized = normalize_ollama_url(url)
    return urlparse(normalized).hostname or normalized


class ServerPlace(StrEnum):
    """Where the computer that runs an Ollama server is, from nearest to furthest."""

    THIS_COMPUTER = "this_computer"
    #: The Windows computer that hosts a WSL session the app runs inside.  Physically it is the
    #: same computer, only the Linux side cannot reach its Ollama as ``127.0.0.1``.
    WINDOWS_HOST = "windows_host"
    #: Another computer on the teacher's own network: a school server, a colleague's machine.
    PRIVATE_NETWORK = "private_network"
    #: A server on the internet, so the data crosses it to get there.
    PUBLIC = "public"

    @property
    def is_this_computer(self) -> bool:
        """The computer the app runs on — the Windows computer that hosts a WSL session too."""
        return self in (ServerPlace.THIS_COMPUTER, ServerPlace.WINDOWS_HOST)


@dataclass(frozen=True)
class ServerAddress:
    """The server at an Ollama URL: its host, and whose computer that host is."""

    host: str
    place: ServerPlace

    @property
    def is_this_computer(self) -> bool:
        """The server runs on this computer — or on the Windows computer behind a WSL session."""
        return self.place.is_this_computer

    @property
    def is_private(self) -> bool:
        """The host is on a network the teacher controls: loopback, a private address, a LAN name.

        The host's own rule (:func:`~teachers_teammate.domain.ollama_discovery.is_private_host`),
        not the place: a computer that is only reachable under a name or address on the internet
        is not on a private network, and the refusal of text recognition says so.
        """
        return is_private_host(self.host)


#: Reads an Ollama URL and answers where that server is.  The composition passes the real one;
#: a test passes an address it scripts for the place it is about.
ServerLocator = Callable[[str], "ServerAddress"]


def locate_server(
    url: str,
    *,
    own_addresses: Callable[[], Collection[str]],
    windows_hosts: Callable[[], Collection[str]],
) -> ServerAddress:
    """Return where the Ollama server at *url* is.

    :attr:`ServerPlace.THIS_COMPUTER` for ``localhost``, the whole loopback range
    (``127.0.0.0/8``, ``::1``), ``0.0.0.0`` and — when *own_addresses* names them — this
    computer's own host name or address, so the machine's LAN IP counts as this computer too.
    :attr:`ServerPlace.WINDOWS_HOST` for the Windows computer behind a WSL session, which
    *windows_hosts* names: it is the same physical computer, so nothing sent to it leaves the
    teacher's computer.  Anything else is :attr:`ServerPlace.PRIVATE_NETWORK` when the teacher's
    own network reaches it (``192.168.1.5``, ``nas.local``) and :attr:`ServerPlace.PUBLIC`
    otherwise.

    Both lookups are called only when the cheap checks did not answer, so the usual address costs
    nothing.  A name no list holds is never looked up: the address itself is not resolved (that
    would tell a name server where it is).
    """
    host = ollama_host(url)
    return ServerAddress(host=host, place=_place(host, own_addresses, windows_hosts))


def _place(
    host: str,
    own_addresses: Callable[[], Collection[str]],
    windows_hosts: Callable[[], Collection[str]],
) -> ServerPlace:
    """Return whose computer *host* is, asking the lookups only when the cheap check cannot say."""
    if classify_host(host) is ServerKind.THIS_COMPUTER:
        return ServerPlace.THIS_COMPUTER
    kind = classify_host(host, own_addresses=own_addresses(), windows_hosts=windows_hosts())
    if kind is ServerKind.THIS_COMPUTER:
        return ServerPlace.THIS_COMPUTER
    if kind is ServerKind.WINDOWS_HOST:
        return ServerPlace.WINDOWS_HOST
    return ServerPlace.PRIVATE_NETWORK if is_private_host(host) else ServerPlace.PUBLIC


def models_include(model_name: str, available: Collection[str]) -> bool:
    """Return whether *model_name* is present in *available*.

    Matches an exact name (``"llama3:8b"``) and also a bare base name (``"llama3"``) against any
    installed tag, since Ollama model identifiers carry an optional ``:tag`` suffix that callers
    may omit.
    """
    if not model_name:
        return False
    model_base = model_name.split(":", maxsplit=1)[0]
    return any(m == model_name or m.split(":", maxsplit=1)[0] == model_base for m in available)
