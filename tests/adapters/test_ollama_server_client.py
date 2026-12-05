"""Unit tests of the Ollama server adapter: one ask, one client, nothing kept.

The port keeps no state, so the adapter builds a client for every call.  What is asked of the
server is ``tests/fakes/fake_ollama.py``, which speaks the API on this computer; what the app
remembers between two asks is the service's, ``tests/services/test_ollama_server_service.py``.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from teachers_teammate.exceptions import OCRError
from teachers_teammate.infrastructure.ollama_client import OllamaClient
from teachers_teammate.infrastructure.ollama_server_client import OllamaServerClient
from tests.fakes.fake_ollama import UNREACHABLE_URL, FakeOllama


def _adapter() -> OllamaServerClient:
    """Return the adapter as the composition builds it: over the app's one client."""
    return OllamaServerClient(OllamaClient)


@pytest.fixture(name="fake")
def _fake() -> Iterator[FakeOllama]:
    """The shared fake Ollama server, stopped when the test is over."""
    with FakeOllama() as server:
        yield server


def test_a_snapshot_lists_the_models_and_the_version(fake: FakeOllama) -> None:
    """
    Given  a server with two models installed
    When   the adapter asks what it has
    Then   the answer holds both tags, the version, and no complaint
    """
    fake.install("qwen3:8b")
    fake.install("gemma3:12b")

    snapshot = _adapter().snapshot(fake.url)

    assert snapshot.tags == ["qwen3:8b", "gemma3:12b"]
    assert (snapshot.version, snapshot.unreachable) == (fake.version, None)


def test_every_snapshot_asks_the_server_again(fake: FakeOllama) -> None:
    """
    Given  a server that answered once
    When   the adapter asks twice, with a model pulled in between
    Then   the second answer holds the new model: the adapter remembers nothing itself
    """
    fake.install("qwen3:8b")
    client = _adapter()

    client.snapshot(fake.url)
    fake.install("gemma3:12b")

    assert client.snapshot(fake.url).tags == ["qwen3:8b", "gemma3:12b"]
    assert fake.paths().count("/api/tags") == 2


def test_a_server_that_cannot_be_asked_says_so_in_the_answer() -> None:
    """
    Given  an address where nothing answers
    When   the adapter asks what the server has
    Then   it answers instead of raising, saying it could not connect and listing no model
    """
    snapshot = _adapter().snapshot(UNREACHABLE_URL, timeout=1)

    assert snapshot.tags == []
    assert snapshot.unreachable is not None


def test_a_timeout_reaches_the_request(fake: FakeOllama) -> None:
    """
    Given  a server that answers
    When   the adapter is given a short timeout
    Then   the request goes out with it and the answer still arrives
    """
    fake.install("qwen3:8b")

    assert _adapter().snapshot(fake.url, timeout=5).tags == ["qwen3:8b"]


def test_capabilities_say_what_a_model_can_do(fake: FakeOllama) -> None:
    """
    Given  a server holding a model that can read images
    When   the adapter asks what that tag can do
    Then   the answer holds both capabilities, from one ``/api/show``
    """
    fake.install("qwen3:8b", ("completion", "vision"))

    assert _adapter().capabilities(fake.url, "qwen3:8b", timeout=5) == frozenset(
        {"completion", "vision"}
    )


def test_capabilities_of_an_unknown_tag_say_nothing(fake: FakeOllama) -> None:
    """
    Given  a server that has never heard of the tag
    When   the adapter asks what it can do
    Then   the answer is nothing rather than an error, so a caller can move on
    """
    assert _adapter().capabilities(fake.url, "absent:1b", timeout=5) is None


def test_activity_reports_what_is_in_memory(fake: FakeOllama) -> None:
    """
    Given  a server holding a model in memory
    When   the adapter asks what it is holding
    Then   the model is listed as loaded, and nothing is called busy without a previous look
    """
    fake.install("qwen3.5:9b")
    fake.loaded("qwen3.5:9b")

    activity = _adapter().activity(fake.url)

    assert activity.reachable
    assert activity.loaded_names() == ("qwen3.5:9b",)
    assert activity.busy == ()


def test_activity_of_a_server_that_is_gone_is_unreachable(fake: FakeOllama) -> None:
    """
    Given  a server that was stopped
    When   the adapter asks what is in memory
    Then   it says it is not reachable, and raises nothing
    """
    fake.close()

    assert _adapter().activity(fake.url).reachable is False


def test_a_pull_installs_the_model_and_reports_its_progress(fake: FakeOllama) -> None:
    """
    Given  a server without the model
    When   the adapter pulls it
    Then   the tag is installed and every progress step is passed on
    """
    seen: list[str] = []

    _adapter().pull(
        fake.url, "gemma3:12b", on_progress=lambda status, _done, _total: seen.append(status)
    )

    assert fake.installed() == ["gemma3:12b"]
    assert seen and seen[-1] == "success"


def test_a_pull_the_server_refuses_raises(fake: FakeOllama) -> None:
    """
    Given  a server that answers a tag's pull with an error
    When   the adapter pulls it
    Then   the failure comes out as an error the caller can show, not as a silent no-op
    """
    fake.fail_pull.add("broken:latest")

    with pytest.raises(OCRError):
        _adapter().pull(fake.url, "broken:latest")


def test_unload_drops_the_model_from_the_servers_memory(fake: FakeOllama) -> None:
    """
    Given  a server holding a model in memory
    When   the adapter unloads it
    Then   the server was asked to drop it and holds nothing any more
    """
    fake.install("qwen3.5:9b")
    fake.loaded("qwen3.5:9b")

    _adapter().unload(fake.url, "qwen3.5:9b")

    assert fake.unloaded == ["qwen3.5:9b"]
    assert fake.ps() == []
