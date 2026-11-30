"""How the app reads an Ollama address: its normal form, its host, and whose computer it is.

Pure rules, so the test hands in the names this computer answers to instead of reading them.
"""

from __future__ import annotations

import pytest

from teachers_teammate.domain.ollama_address import (
    ServerPlace,
    locate_server,
    models_include,
    normalize_ollama_url,
    ollama_host,
)

# ── normalize_ollama_url ───────────────────────────────────────────────────


def test_normalize_ollama_url_prepends_scheme_to_bare_host_port() -> None:
    """
    Given  a bare host:port string with no scheme
    When   normalize_ollama_url() is called
    Then   http:// is prepended and the result has no trailing slash
    """
    assert normalize_ollama_url("127.0.0.1:11434") == "http://127.0.0.1:11434"


def test_normalize_ollama_url_returns_default_for_empty_string() -> None:
    """
    Given  an empty string
    When   normalize_ollama_url() is called
    Then   the default URL "http://127.0.0.1:11434" is returned
    """
    assert normalize_ollama_url("") == "http://127.0.0.1:11434"


def test_normalize_ollama_url_strips_trailing_slash() -> None:
    """
    Given  a fully-qualified URL with a trailing slash
    When   normalize_ollama_url() is called
    Then   the trailing slash is removed
    """
    assert normalize_ollama_url("http://localhost:11434/") == "http://localhost:11434"


def test_normalize_ollama_url_leaves_well_formed_url_unchanged() -> None:
    """
    Given  a URL that already has a scheme and no trailing slash
    When   normalize_ollama_url() is called
    Then   the URL is returned as-is
    """
    url = "http://192.168.1.10:11434"
    assert normalize_ollama_url(url) == url


# ── ollama_host ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("url", "host"),
    [
        ("http://192.168.1.5:11434", "192.168.1.5"),
        ("192.168.1.5:11434", "192.168.1.5"),
        ("https://ollama.example.com/", "ollama.example.com"),
        ("http://[::1]:11434", "::1"),
        ("", "127.0.0.1"),
    ],
)
def test_ollama_host_names_the_server_a_url_points_at(url: str, host: str) -> None:
    """
    Given  an Ollama URL in any of the forms the app accepts
    When   ollama_host() reads it
    Then   the host name is returned, and an empty URL gives this computer
    """
    assert ollama_host(url) == host


# ── locate_server ──────────────────────────────────────────────────────────


@pytest.mark.use_case("Hardware_Profile_Override")
@pytest.mark.parametrize(
    ("url", "place"),
    [
        ("http://localhost:11434", ServerPlace.THIS_COMPUTER),
        ("127.0.0.1:11434", ServerPlace.THIS_COMPUTER),
        ("http://127.0.0.1:11434", ServerPlace.THIS_COMPUTER),
        ("http://127.8.8.8:11434", ServerPlace.THIS_COMPUTER),  # whole 127.0.0.0/8 range
        ("http://[::1]:11434", ServerPlace.THIS_COMPUTER),
        ("http://0.0.0.0:11434", ServerPlace.THIS_COMPUTER),
        ("", ServerPlace.THIS_COMPUTER),  # the default URL is this computer
        ("http://192.168.1.50:11434", ServerPlace.PRIVATE_NETWORK),
        ("myserver.lan:11434", ServerPlace.PRIVATE_NETWORK),
        ("http://203.0.113.7:11434", ServerPlace.PUBLIC),
        ("http://ollama.example.com", ServerPlace.PUBLIC),
        ("http://127.example.com:11434", ServerPlace.PUBLIC),  # a NAME that starts with "127."
    ],
)
def test_locate_server_says_whose_computer_the_address_is(url: str, place: ServerPlace) -> None:
    """
    Given  an Ollama server URL (and no own addresses handed in)
    When   locate_server() reads it
    Then   loopback (and the default URL) is this computer, a private address or LAN name is the
           teacher's own network, and anything else is on the internet
    """
    assert locate_server(url, own_addresses=tuple, windows_hosts=tuple).place is place


@pytest.mark.parametrize(
    "url", ["", "localhost:11434", "http://127.0.0.1:11434", "http://[::1]:11434"]
)
def test_locate_server_answers_loopback_without_looking_up_own_names(url: str) -> None:
    """
    Given  a lookup of the computer's own names that must never run
    When   locate_server() is called with the default or a loopback URL
    Then   it answers "this computer" without that (possibly slow) lookup
    """

    def forbidden() -> frozenset[str]:
        raise AssertionError("own names looked up for a loopback URL")

    assert locate_server(url, own_addresses=forbidden, windows_hosts=forbidden).place is (
        ServerPlace.THIS_COMPUTER
    )


@pytest.mark.use_case("Hardware_Profile_Override")
@pytest.mark.parametrize(
    ("url", "place"),
    [
        ("http://studio-pc:11434", ServerPlace.THIS_COMPUTER),  # this computer's host name
        ("http://STUDIO-PC.local:11434", ServerPlace.THIS_COMPUTER),  # case does not matter
        ("http://10.0.0.7:11434", ServerPlace.THIS_COMPUTER),  # this computer's own LAN address
        ("http://10.0.0.8:11434", ServerPlace.PRIVATE_NETWORK),  # another PC on the same network
    ],
)
def test_locate_server_recognises_the_computers_own_names(url: str, place: ServerPlace) -> None:
    """
    Given  a computer that knows itself as "studio-pc", "studio-pc.local" and 10.0.0.7
    When   the Ollama URL names one of these
    Then   the server runs on this computer, so nothing sent to it leaves it
    """

    def names() -> frozenset[str]:
        return frozenset({"studio-pc", "studio-pc.local", "10.0.0.7"})

    assert locate_server(url, own_addresses=names, windows_hosts=tuple).place is place


def test_a_computer_reachable_only_by_a_public_name_is_not_on_a_private_network() -> None:
    """
    Given  a server that is this computer, named by a name on the internet
    When   locate_server() reads it
    Then   it is this computer, but not an address on a network the teacher controls — the
           refusal of online text recognition still refuses that page
    """

    def names() -> frozenset[str]:
        return frozenset({"studio.example.com"})

    address = locate_server(
        "http://studio.example.com:11434", own_addresses=names, windows_hosts=tuple
    )
    assert address.place is ServerPlace.THIS_COMPUTER
    assert address.is_this_computer is True
    assert address.is_private is False


@pytest.mark.use_case("Hardware_Profile_Override")
@pytest.mark.parametrize(
    ("windows_hosts", "place", "is_this_computer"),
    [
        (frozenset({"172.28.0.1"}), ServerPlace.WINDOWS_HOST, True),  # the Windows PC behind WSL
        (frozenset(), ServerPlace.PRIVATE_NETWORK, False),  # only a name it was not told
    ],
)
def test_the_windows_host_of_wsl_is_this_computer(
    windows_hosts: frozenset[str], place: ServerPlace, is_this_computer: bool
) -> None:
    """
    Given  the address of the Windows computer behind this WSL session
    When   locate_server() is asked with and without that host
    Then   it is the same physical computer when it was told the host, and only a server on the
           network when it was not
    """
    address = locate_server(
        "http://172.28.0.1:11434",
        own_addresses=tuple,
        windows_hosts=lambda: windows_hosts,
    )
    assert address.place is place
    assert address.is_this_computer is is_this_computer


# ── models_include ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("model", "installed", "expected"),
    [
        ("llama3:8b", ["llama3:8b", "qwen3:4b"], True),
        ("llama3", ["llama3:8b"], True),  # a bare base name matches any tag of it
        ("llama3", ["llama3.1:8b"], False),  # a longer name is another model
        ("qwen3:4b", [], False),
        ("", ["llama3:8b"], False),
    ],
)
def test_models_include_matches_the_name_or_its_base(
    model: str, installed: list[str], expected: bool
) -> None:
    """
    Given  an installed model list
    When   a configured model is looked for
    Then   an exact tag and a bare base name are found, and nothing else is
    """
    assert models_include(model, installed) is expected
