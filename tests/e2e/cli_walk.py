"""What the installed wheel's command line does with a folder of texts.

`build_wheel.yml` installs the wheel into a clean environment and starts what it installed; this
script then runs that command line on two text files, which is the one path of the app no unit test
takes end to end: the real entry point, the real settings file, the real run and the real Word
file.  It is not a test of the app's modules — it is a user of the installed program.

    python tests/e2e/cli_walk.py --exe "$RUNNER_TEMP/wheel-venv/bin/teachers-teammate"

Three runs, each with its own expectation:

1. two texts, proofread against a stand-in, `--docx -o out`: exit 0, and one Word file per text
   holding the word the stand-in writes (`Headless_CLI_Batch`).
2. a model in `ocr.toml` and another one on the command line: the stand-in received the option's
   model, which is what "the command line wins over the file" means.
3. an address nobody answers: exit 1, and stderr names that address and what to do — with no
   output folder written.

The proofreading server is the stand-in the bundle walks use (`tests/fakes/serve_stand_in.py`), in
a process of its own: this script imports nothing of the app, and the program it runs is the
installed one, in an environment of its own.  The repository reaches the stand-in only, which reads
the app's answer schema from it; nothing of the repository stands in for the installed package.

What it may import is the standard library and python-docx, the two a machine with the wheel
installed has.  It exits 0 when every run behaved, and 1 with a line saying what differed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]

#: The word the stand-in writes in place of the last word of every text it proofreads
#: (``tests/e2e/_stand_in.py:PROOFREADING_WORD``), which is what a Word file has to hold.
WORD = "Zielwort"

#: An address on the loopback interface at which nothing listens.
UNANSWERED = "http://127.0.0.1:9"

#: What the app says about a server that refused the connection, and the line that says the fix.
REFUSED = "Cannot connect to Ollama at"
FIX = "Start Ollama"

#: How long the stand-in may take to write its file.
START_S = 60.0

#: How long one run may take: the reader is off, so a run is two short texts and an answer.
RUN_S = 300.0


class Wrong(Exception):
    """A run did not do what the table above says it does."""


def docx_text(path: Path) -> str:
    """Return every line of *path*, paragraphs and table cells alike (the layout is a setting)."""
    from docx import Document  # noqa: PLC0415  # only a run that wrote a Word file reads one

    def of(container: object) -> list[str]:
        lines = [paragraph.text for paragraph in container.paragraphs]
        for table in container.tables:
            for row in table.rows:
                for cell in row.cells:
                    lines.extend(of(cell))
        return lines

    return "\n".join(of(Document(str(path))))


class StandIn:
    """The proofreading stand-in in a process of its own, and what it received."""

    def __init__(self, folder: Path) -> None:
        self._file = folder / "stand-in.json"
        self.log = folder / "stand-in.log"
        path = os.pathsep.join(
            entry for entry in (str(ROOT), os.environ.get("PYTHONPATH")) if entry
        )
        with self.log.open("w", encoding="utf-8") as log:
            self._process = subprocess.Popen(
                [sys.executable, "-m", "tests.fakes.serve_stand_in", str(self._file)],
                cwd=str(ROOT),
                env={**os.environ, "PYTHONPATH": path},
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )

    def __enter__(self) -> StandIn:
        deadline = time.monotonic() + START_S
        while not self._file.is_file() and time.monotonic() < deadline:
            if self._process.poll() is not None:
                self._stop()
                raise Wrong(
                    f"the stand-in stopped at once (exit {self._process.returncode}): {self.said_so()}"
                )
            time.sleep(0.2)
        if not self._file.is_file():
            self._stop()
            raise Wrong(f"the stand-in wrote no {self._file} in {START_S:g} s: {self.said_so()}")
        return self

    def said_so(self) -> str:
        """Return the end of what the stand-in printed, which is where a crash says why."""
        try:
            return self.log.read_text(encoding="utf-8", errors="replace").strip()[-1500:]
        except OSError:
            return "(no log)"

    def __exit__(self, *_exc: object) -> None:
        self._stop()

    def _stop(self) -> None:
        """Close the stand-in's stdin, which is how it is told to end, and wait for it."""
        if self._process.stdin is not None:
            self._process.stdin.close()
        try:
            self._process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=15)

    @property
    def said(self) -> dict[str, str]:
        """What the stand-in wrote: the address it listens at, and the models it serves."""
        return json.loads(self._file.read_text(encoding="utf-8"))

    def received(self) -> list[dict[str, str]]:
        """Return the chat requests the app made and the stand-in answered."""
        with urllib.request.urlopen(f"{self.said['url']}/_received", timeout=30) as answer:
            return list(json.loads(answer.read().decode("utf-8"))["received"])


def run(
    exe: Path, arguments: list[str], *, folder: Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Run the installed command line with *arguments* and return what it did."""
    return subprocess.run(
        [str(exe), *arguments],
        cwd=str(folder),
        env=env,
        capture_output=True,
        text=True,
        timeout=RUN_S,
        check=False,
    )


def environment(root: Path) -> dict[str, str]:
    """Return what the installed app runs with: its own roots, and no key of a real account."""
    return {
        **os.environ,
        # Every root of the app — settings, data, cache — inside the folder of this walk, which also
        # keeps the keychain out of it.
        "TEACHERS_TEAMMATE_TMPDIR": str(root),
        # The build machine's display is of no use to a command line, and no window is opened.
        "QT_QPA_PLATFORM": "offscreen",
    }


def texts(folder: Path) -> Path:
    """Write the two documents and return their folder."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "Erste Datei.txt").write_text("Ein Satz über Montag.\n", encoding="utf-8")
    (folder / "Zweite Datei.txt").write_text("Noch ein Satz über Dienstag.\n", encoding="utf-8")
    return folder


def proofreading(server: dict[str, str], url: str = "") -> list[str]:
    """Return the flags that proofread the two texts against the stand-in at *url*."""
    return [
        "--no-recognition",
        "--correction",
        "--correction-provider",
        "ollama",
        "--correction-model",
        server["model"],
        "--ollama-url",
        url or server["url"],
    ]


def the_word_files_are_written(exe: Path, root: Path, server: StandIn, env: dict[str, str]) -> None:
    """Two texts, proofread, into Word files: exit 0 and one file per text with the model's word."""
    inputs = texts(root / "run1" / "in")
    out = root / "run1" / "out"
    done = run(
        exe,
        [
            "-i",
            str(inputs),
            "-o",
            str(out),
            "--docx",
            *proofreading(server.said),
        ],
        folder=root / "run1",
        env=env,
    )
    if done.returncode != 0:
        raise Wrong(f"the first run exited {done.returncode}: {done.stderr.strip()}")
    written = sorted(path.name for path in out.glob("*.docx"))
    if len(written) != 2:
        raise Wrong(f"the first run wrote {written} into {out}")
    for name in written:
        said = docx_text(out / name)
        if WORD not in said:
            raise Wrong(f"{name} does not hold the model's word {WORD!r}: {said[:200]!r}")


def the_option_wins_over_the_file(
    exe: Path, root: Path, server: StandIn, env: dict[str, str]
) -> None:
    """A model in ``ocr.toml`` and another on the command line: the stand-in sees the option's.

    The file names *the other* model the stand-in serves, so a run that read the file would ask
    for that one and this step would see it.
    """
    folder = root / "run2"
    inputs = texts(folder / "in")
    settings = folder / "ocr.toml"
    settings.write_text(
        "".join(
            [
                "correction_enabled = true\n",
                'correction_provider = "ollama"\n',
                f'correction_model = "{server.said["compare_model"]}"\n',
                f'ollama_url = "{server.said["url"]}"\n',
                "recognition_enabled = false\n",
            ]
        ),
        encoding="utf-8",
    )
    before = len(server.received())
    done = run(
        exe,
        [
            "--config",
            str(settings),
            "-i",
            str(inputs),
            "-o",
            str(folder / "out"),
            "--docx",
            *proofreading(server.said),
        ],
        folder=folder,
        env=env,
    )
    if done.returncode != 0:
        raise Wrong(f"the second run exited {done.returncode}: {done.stderr.strip()}")
    asked = {one["model"] for one in server.received()[before:]}
    if asked != {server.said["model"]}:
        raise Wrong(f"the stand-in was asked as {sorted(asked)}, not for the option's model")


def the_unanswered_server_is_named(
    exe: Path, root: Path, server: StandIn, env: dict[str, str]
) -> None:
    """An address nobody answers: exit 1, stderr names the address and the fix, no file written."""
    folder = root / "run3"
    inputs = texts(folder / "in")
    out = folder / "out2"
    done = run(
        exe,
        [
            "-i",
            str(inputs),
            "-o",
            str(out),
            "--docx",
            *proofreading(server.said, UNANSWERED),
        ],
        folder=folder,
        env=env,
    )
    if done.returncode != 1:
        raise Wrong(f"the third run exited {done.returncode}, not 1: {done.stderr.strip()}")
    missing = [said for said in (REFUSED, UNANSWERED, FIX) if said not in done.stderr]
    if missing:
        raise Wrong(f"stderr does not name {missing}: {done.stderr.strip()}")
    written = sorted(path.name for path in out.glob("*")) if out.is_dir() else []
    if written:
        raise Wrong(f"the third run wrote {written} into {out}")


def main(argv: list[str]) -> int:
    """Run the three runs against the installed *exe* and say what differed."""
    parser = argparse.ArgumentParser(prog="cli_walk", description=__doc__.splitlines()[0])
    parser.add_argument("--exe", type=Path, required=True, help="the installed command line")
    parser.add_argument("--work", type=Path, default=None, help="the folder to run in")
    options = parser.parse_args(argv)
    exe = options.exe.expanduser().resolve()
    if not exe.is_file():
        raise SystemExit(f"there is no command line at {exe}")
    given = options.work.expanduser().resolve() if options.work else None
    root = given or Path(tempfile.mkdtemp(prefix="cli-walk-")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    env = environment(root)
    try:
        with StandIn(root) as server:
            for step in (
                the_word_files_are_written,
                the_option_wins_over_the_file,
                the_unanswered_server_is_named,
            ):
                step(exe, root, server, env)
                print(f"ok  {step.__name__}")  # noqa: T201  # what the job reads
    except Wrong as wrong:
        print(f"not ok  {wrong}", file=sys.stderr)  # noqa: T201  # what the job reads
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
