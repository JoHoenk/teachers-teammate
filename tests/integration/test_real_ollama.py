"""The app against a real Ollama server: the one test that talks to the network.

Every other test of this suite replaces the server (``tests/fakes/fake_ollama.py``), because no
test may reach outside the machine.  This one does, on purpose and never in a merge gate: the
weekly ``Real Ollama`` job installs a pinned server, and the two variables below name it and the
model it is to hold.  Without them this file skips, which is what makes it harmless everywhere
else.

What is asserted is only what any model satisfies: the server answers, it lists the model, the
model is pulled through the app's own client, and one text file is proofread from the command
line with an exit code of 0 and a Word file to show for it.  Nothing about the wording — a model
of 135 million parameters is a specimen, not a standard.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from teachers_teammate.infrastructure.ollama_client import OllamaClient

#: The address of the server the job installed; without it this file skips.
SERVER_ENV = "TEACHERS_TEAMMATE_OLLAMA_URL"

#: The model the job pulls, small enough for one weekly download.
MODEL_ENV = "TEACHERS_TEAMMATE_OLLAMA_MODEL"
DEFAULT_MODEL = "smollm2:135m"

#: How long one command line may take to proofread one short text file.
CLI_S = 900.0

skip_without_server = pytest.mark.skipif(
    not os.environ.get(SERVER_ENV),
    reason=f"{SERVER_ENV} names no Ollama server",
)

pytestmark = [pytest.mark.needs_ollama, skip_without_server]


def _url() -> str:
    """Return the address of the server this run may ask."""
    return os.environ.get(SERVER_ENV, "")


def _model() -> str:
    """Return the tag of the model this run pulls."""
    return os.environ.get(MODEL_ENV, "") or DEFAULT_MODEL


def _environment(root: Path) -> dict[str, str]:
    """Return what the command line runs with: its own roots, and this interpreter's path."""
    return {
        **os.environ,
        # Every root of the app — settings, data, cache — inside the test's folder.
        "TEACHERS_TEAMMATE_TMPDIR": str(root / "store"),
        # A command line opens no window, so no display is needed for this one.
        "QT_QPA_PLATFORM": "offscreen",
        # In a checkout the package is installed; under Bazel it comes from the runfiles.
        "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry),
    }


@pytest.fixture(scope="module")
def server() -> OllamaClient:
    """Return the client of the real server, with the job's model pulled through it."""
    client = OllamaClient(_url())
    client.pull(_model())
    return client


def test_the_server_answers_and_lists_its_models() -> None:
    """
    Given  a server the weekly job started, asked before anything is pulled
    When   its snapshot is read
    Then   it answers rather than reporting itself unreachable, and lists what it holds
    """
    snapshot = OllamaClient(_url()).snapshot()
    listed = OllamaClient(_url()).list_models()

    assert snapshot.unreachable is None, snapshot.unreachable
    assert isinstance(listed, list)


def test_the_model_is_pulled_and_then_listed(server: OllamaClient) -> None:
    """
    Given  the server, with the job's small model pulled through the app's own client
    When   the models it holds are listed
    Then   the pull is there under the tag it was asked for
    """
    assert _model() in server.list_models()


def test_a_text_file_is_proofread_from_the_command_line(
    tmp_path: Path, server: OllamaClient
) -> None:
    """
    Given  one text file and a folder for the results, and a real server behind the model
    When   the command line proofreads that file
    Then   it exits 0 and leaves a Word file in the results folder
    """
    inputs = tmp_path / "in"
    inputs.mkdir()
    (inputs / "Zettel.txt").write_text("Ein Satz über den Montag.\n", encoding="utf-8")
    out = tmp_path / "out"

    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "teachers_teammate",
            "-i",
            str(inputs),
            "-o",
            str(out),
            "--no-recognition",
            "--docx",
            "--correction",
            "--correction-provider",
            "ollama",
            "--correction-model",
            _model(),
            "--ollama-url",
            server.base_url,
        ],
        env=_environment(tmp_path),
        capture_output=True,
        text=True,
        timeout=CLI_S,
        check=False,
    )

    written = [path.name for path in out.glob("*.docx")] if out.is_dir() else []
    assert done.returncode == 0, f"{done.stdout}\n{done.stderr}"
    assert written, f"the run left no Word file in {out}: {done.stdout}\n{done.stderr}"
