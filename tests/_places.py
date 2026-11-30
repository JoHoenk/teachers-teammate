"""Where the Ollama server of a test is, so a test's services all answer the same.

A service is built with the locator the app hands it; a test hands :func:`locate`, which reads no
name of the computer the test runs on.  A test that is about a place passes its own callable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from teachers_teammate.domain.ollama_address import ServerAddress


def locate(url: str) -> ServerAddress:
    """Return where the server at *url* is, without asking this computer for its own names.

    The rule is imported on the call: the suite's fixtures are loaded by the tests that read the
    repository as text too, and those hold no dependency on the package.
    """
    from teachers_teammate.domain.ollama_address import locate_server  # noqa: PLC0415

    return locate_server(url, own_addresses=tuple, windows_hosts=tuple)
