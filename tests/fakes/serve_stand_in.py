"""Serve the proofreading stand-in for a bundle walk, and say where it listens.

A bundle's walk runs inside the signed app, so the model it proofreads with cannot be a test's
:class:`~tests.fakes.fake_ollama.FakeOllama` in the same process: it has to be a server of its own.
This script is that server.  It starts :class:`FakeOllama` with a model that proofreads every text
it is sent (:class:`~tests.fakes.fake_ollama.ProofreadingAnswers`) and writes the address and the
two model tags to a file before it answers anything.

The models are the walk's own (:data:`tests.e2e._stand_in.STAND_IN_MODELS`) and so are the word,
the explanation and the report the answers carry, so nothing here can drift from what a journey
checks.  Only the answer schema of the app is imported, so a venv that has the app's dependencies
runs it.

Run from the repository root, with a command after ``--`` it serves for as long as that command
runs and exits with its status (the build job's walk):

    python -m tests.fakes.serve_stand_in stand-in.json --journey teacher -- python walk.py

Without a command it serves until its stdin closes (a caller that keeps working beside it, as
``tests/e2e/cli_walk.py`` does).  The file it writes is what ``walkthrough.py --proofreading
<file>`` reads:

    {"url": "http://127.0.0.1:41234", "model": "…", "compare_model": "…"}

Not in the bundle and not digested: a bundle runs only the files its build recorded
(``tools/build/run_scripts.py``), and this one is the other side of that conversation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from tests.e2e._stand_in import STAND_IN_EMPTY, STAND_IN_MODELS, STOP_WORD, ProofreadingSetup
from tests.fakes.fake_ollama import FakeOllama, ProofreadingAnswers


def serve(
    model: str, compare_model: str, *, installed: bool = True
) -> tuple[FakeOllama, ProofreadingSetup]:
    """Start a stand-in serving *model* and *compare_model*; return it and what to point the walk at.

    Without *installed* it holds neither: the app pulls one, as the setup journey's does.
    """
    server = FakeOllama()
    if installed:
        server.install(model)
        server.install(compare_model)
    # The walk's own word: a document holding it takes the server away, in the middle of a run.
    server.stop_on(STOP_WORD)
    setup = ProofreadingSetup(url=server.url, model=model, compare_model=compare_model)
    server.answer_chats(answers_for(setup))
    return server, setup


def answers_for(setup: ProofreadingSetup) -> ProofreadingAnswers:
    """Return the answers the stand-in gives for *setup*: the walk's own word, explanation and report."""
    return ProofreadingAnswers(
        last_word=setup.word,
        last_words=((setup.compare_model, setup.compare_word),),
        explanation=setup.explanation,
        category=setup.category,
        report=setup.report,
    )


def described(setup: ProofreadingSetup) -> dict[str, str]:
    """Return what the file says: the address the walk asks, and the two models it names."""
    return {"url": setup.url, "model": setup.model, "compare_model": setup.compare_model}


def main(argv: list[str]) -> int:
    """Serve, write what the walk needs, and return the command's exit status (0 without one)."""
    split = argv.index("--") if "--" in argv else len(argv)
    own, command = argv[:split], argv[split + 1 :]
    parser = argparse.ArgumentParser(prog="serve_stand_in", description=__doc__.splitlines()[0])
    parser.add_argument(
        "out", type=Path, help="the file the walk reads the address and models from"
    )
    parser.add_argument(
        "--journey",
        choices=sorted(STAND_IN_MODELS),
        default="teacher",
        help="the journey the walk runs, whose models the stand-in serves (default: teacher)",
    )
    options = parser.parse_args(own)
    model, compare_model = STAND_IN_MODELS[options.journey]
    server, setup = serve(model, compare_model, installed=options.journey not in STAND_IN_EMPTY)
    try:
        options.out.parent.mkdir(parents=True, exist_ok=True)
        # Whole or not at all: a caller polls for the file and reads it the moment it is there.
        partial = options.out.with_name(options.out.name + ".part")
        partial.write_text(json.dumps(described(setup)) + "\n", encoding="utf-8")
        partial.replace(options.out)
        if not command:
            sys.stdin.read()
            return 0
        try:
            return subprocess.run(command, check=False).returncode
        except OSError as exc:
            sys.stderr.write(f"serve_stand_in: cannot run {command[0]}: {exc}\n")
            return 127
    finally:
        server.close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
