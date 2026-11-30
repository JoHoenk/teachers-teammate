"""The memory agent on a free loopback port, for the tests that talk to it over HTTP."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import threading

from tools.evaluation.run import gpu_agent


@contextmanager
def serving(agent, token=None) -> Iterator[str]:
    """Run *agent* on a free loopback port and yield its base URL."""
    server = gpu_agent.AgentServer(("127.0.0.1", 0), agent, token)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
