"""The network guard, against itself: what it refuses and what it lets through.

Every test runs under the autouse guard of ``conftest.py``.  These two cases say that the guard
is the one holding the line — a non-loopback address is refused with the host in the message —
and that it is not so strict that the suite's own stand-in server stops answering.
"""

from __future__ import annotations

import socket

import pytest

from tests.fakes.fake_ollama import FakeOllama


def test_a_connect_to_another_host_is_refused_and_names_it() -> None:
    """
    Given  the network guard every test runs under
    When   a connection to a host outside the loopback interface is opened
    Then   it is refused, and the message names the host that was asked for
    """
    with pytest.raises(OSError, match=r"example\.com"):
        socket.create_connection(("example.com", 80), timeout=1)


def test_the_suite_will_not_connect_out_even_around_create_connection() -> None:
    """
    Given  the network guard every test runs under
    When   a socket is connected to an address outside the loopback interface directly
    Then   it is refused there too, so no library reaches past the guard
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        with pytest.raises(OSError, match=r"93\.184\.216\.34"):
            sock.connect(("93.184.216.34", 80))


def test_the_stand_in_server_is_reached_on_loopback() -> None:
    """
    Given  a stand-in Ollama server, which listens on the loopback interface
    When   the suite connects to it, as every test of the app's client does
    Then   the guard lets the connection through
    """
    with FakeOllama() as server:
        host, port = server.url.removeprefix("http://").rsplit(":", 1)

        with socket.create_connection((host, int(port)), timeout=5):
            pass
