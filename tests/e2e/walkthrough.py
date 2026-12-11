"""The journeys of the app: a walkthrough that plays teacher in the real main window.

The app runs this file with ``--_run_script <this.py> <result.json>``
(:func:`~teachers_teammate.frozen_modes.run_script`), so it needs no test build and a changed
script runs against a downloaded bundle.  ``tests/gui/test_gui_main_walkthrough.py`` imports the
same file and runs the same entry on Bazel's real model files.

What the walk shares with its journeys is :mod:`tests.e2e._walk`: the guards, the settle, the wait
and the base class.  A journey brings its own settings, documents and steps —
:mod:`tests.e2e._journey_teacher` plays a teacher, :mod:`tests.e2e._journey_upgrade` opens the data
an earlier version left (``--after-upgrade <root>``), :mod:`tests.e2e._journey_privacy` reads what a
run of a cloud model is asked and answered, :mod:`tests.e2e._journey_maintenance` keeps the work a
teacher did on a correction and clears what is stored, :mod:`tests.e2e._journey_worksheets` leaves a
worksheet's printed text alone, :mod:`tests.e2e._journey_keys` saves and removes the key of an
online service, :mod:`tests.e2e._journey_setup` sets the app up at a first start — and this
file holds the entry: the arguments,
the one folder the app reads, the result file and ``--journey``, the name of the walk to run.  The
result says which journey it was, so a job that uploads it names what it walked.

The window is driven from :mod:`tests.e2e._drivers`, which a bundle mounts beside this file:
the runner makes this file's folder importable for the digests its build recorded and nothing
else (``teachers_teammate.frozen_modes.run_script``), so no folder is added to ``sys.path``.

The walk builds the window the app builds, clicks what a teacher clicks, types what a teacher
types, and then checks what a teacher would see: the rows of the queue, the Check tab, the stored
texts, the Word files on disk and the summary of every run.  Nothing is shown and nothing is
asked: the boxes and pickers are answered (:func:`~teachers_teammate.gui._dialogs.answering`), one
temporary folder holds the cache, the settings and the data root, and no API key is read or
written.

The result is one JSON file, written when a step fails too, because a windowed build on Windows has
no console.  The exit code is 0 only when every step passed.

``--proofreading <file>`` points the run at a proofreading server of its own
(``tests/fakes/serve_stand_in.py``), which a bundle needs because no test's stand-in shares the
walk's process there.  The file names the address and the two models, and nothing else: the word
and the explanation the answers carry stay this walk's (:class:`ProofreadingSetup`).

What this file may import is the list in ``tests/harness/test_walkthrough_imports.py``: it runs
inside the bundle, which carries the app's own modules, Qt, Pillow and python-docx, and no test
framework.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

from teachers_teammate import __version__
from teachers_teammate.composition import AppServices, build_app_services
from teachers_teammate.gui._qsettings import app_settings
from teachers_teammate.gui._settings_file import APP_VERSION_KEY

try:  # Bazel and a checkout hold this folder's modules as the package tests.e2e
    from tests.e2e._journey_keys import KeysWalk
    from tests.e2e._journey_maintenance import MaintenanceWalk
    from tests.e2e._journey_names import NamesWalk
    from tests.e2e._journey_privacy import PrivacyWalk
    from tests.e2e._journey_setup import SetupWalk
    from tests.e2e._journey_teacher import TeacherWalk
    from tests.e2e._journey_upgrade import UpgradeWalk
    from tests.e2e._journey_worksheets import WorksheetsWalk
    from tests.e2e._stand_in import ProofreadingSetup
    from tests.e2e._walk import (
        Walk,
        Watchdog,
        empty_result,
        write_result,
    )
except ModuleNotFoundError:  # a bundle mounts them beside the script, and no folder joins sys.path
    from _journey_keys import KeysWalk  # ty: ignore[unresolved-import]
    from _journey_maintenance import MaintenanceWalk  # ty: ignore[unresolved-import]
    from _journey_names import NamesWalk  # ty: ignore[unresolved-import]
    from _journey_privacy import PrivacyWalk  # ty: ignore[unresolved-import]
    from _journey_setup import SetupWalk  # ty: ignore[unresolved-import]
    from _journey_teacher import TeacherWalk  # ty: ignore[unresolved-import]
    from _journey_upgrade import UpgradeWalk  # ty: ignore[unresolved-import]
    from _journey_worksheets import WorksheetsWalk  # ty: ignore[unresolved-import]
    from _stand_in import ProofreadingSetup  # ty: ignore[unresolved-import]
    from _walk import (  # ty: ignore[unresolved-import]
        Walk,
        Watchdog,
        empty_result,
        write_result,
    )


#: The journey ``--journey`` names when it names none: the one CI walks a bundle with.
TEACHER_NAME = TeacherWalk.JOURNEY.name

#: The journeys of the app, by the name ``--journey`` takes.  A journey brings its own settings,
#: documents, steps and criteria (``_walk.Journey``); this map is how one is chosen.
JOURNEYS: dict[str, type[Walk]] = {
    TEACHER_NAME: TeacherWalk,
    UpgradeWalk.JOURNEY.name: UpgradeWalk,
    PrivacyWalk.JOURNEY.name: PrivacyWalk,
    NamesWalk.JOURNEY.name: NamesWalk,
    MaintenanceWalk.JOURNEY.name: MaintenanceWalk,
    KeysWalk.JOURNEY.name: KeysWalk,
    WorksheetsWalk.JOURNEY.name: WorksheetsWalk,
    SetupWalk.JOURNEY.name: SetupWalk,
}


@contextmanager
def isolated(root: Path | None = None, *, keep: bool = False) -> Iterator[Path]:
    """Run with one folder for the cache, the config root and the data root.

    ``TEACHERS_TEAMMATE_TMPDIR`` is what the app reads (``storage_root.override_root``), and under it
    the app also keeps its GUI settings in a file instead of the platform's registry or plist.
    ``QT_QPA_PLATFORM`` is left alone — native in a bundle, offscreen under Bazel — and
    ``QT_PLUGIN_PATH`` is never set: a bundle also carries OpenCV's Qt 5 platform plugin, which
    a set path would find before Qt's own.

    *root* runs in a folder of the caller's, which *keep* leaves as the walk left it — what an
    upgrade walk needs, and what a walk being looked into afterwards needs.  Without *root* a
    temporary folder is made.  At the end the walk removes only a folder it made itself: one
    that was there before (an old version's data root) is never removed, *keep* or not.
    """
    previous = os.environ.get("TEACHERS_TEAMMATE_TMPDIR")
    # The real path: macOS keeps its temporary folder behind a link (/var -> /private/var) and
    # Windows may hand out an 8.3 short name, and the app resolves every source id it is given.
    made_here = root is None or not Path(root).exists()
    folder = Path(root or tempfile.mkdtemp(prefix="teachers-teammate-walk-")).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    os.environ["TEACHERS_TEAMMATE_TMPDIR"] = str(folder)
    try:
        yield folder
    finally:
        if previous is None:
            os.environ.pop("TEACHERS_TEAMMATE_TMPDIR", None)
        else:
            os.environ["TEACHERS_TEAMMATE_TMPDIR"] = previous
        if made_here and not keep:
            shutil.rmtree(folder, onexc=lambda *_exc: None)


# ── the entry point ──────────────────────────────────────────────────────────


def walk_main_window(
    walk: type[Walk],
    root: Path,
    service: AppServices,
    *,
    screenshots: Path | None = None,
    out: Path | None = None,
    watchdog: Watchdog | None = None,
    proofreading: ProofreadingSetup | None = None,
) -> dict[str, Any]:
    """Walk *walk*'s journey in a real main window on *root* and return the result.

    With *proofreading* the run proofreads against that server; what a journey then does with what
    that run left is its own (the teacher's reads the items, ticks one and spoils a stored review).
    """
    return walk(
        root=root,
        service=service,
        screenshots=screenshots,
        out=out,
        watchdog=watchdog,
        proofreading=proofreading,
    ).run()


def main(argv: list[str], *, proofreading: ProofreadingSetup | None = None) -> int:
    """Walk the app in this process and write the result; 0 when every step passed."""
    parser = argparse.ArgumentParser(
        prog="walkthrough", description="Play teacher in the opened app and report what it did."
    )
    parser.add_argument("out", help="the file the result goes into")
    parser.add_argument(
        "--screenshots", default="", help="a folder for one picture per window state"
    )
    parser.add_argument(
        "--root", default="", help="the folder to run in, instead of a temporary one"
    )
    parser.add_argument("--keep", action="store_true", help="leave the folder as the walk left it")
    parser.add_argument(
        "--journey",
        default=None,
        choices=list(JOURNEYS),
        help=f"the journey to walk, one of {', '.join(JOURNEYS)} (default: teacher)",
    )
    parser.add_argument(
        "--after-upgrade",
        default="",
        metavar="ROOT",
        help="check the data root an earlier version left, instead of playing teacher",
    )
    parser.add_argument(
        "--proofreading",
        default="",
        metavar="FILE",
        help="proofread against the stand-in this file names: its address and its two models",
    )
    options = parser.parse_args(argv)
    out = Path(options.out).expanduser().resolve()
    screenshots = Path(options.screenshots).expanduser().resolve() if options.screenshots else None
    root_given = Path(options.root).expanduser().resolve() if options.root else None
    upgrade_root = (
        Path(options.after_upgrade).expanduser().resolve() if options.after_upgrade else None
    )
    if upgrade_root is not None and root_given is not None:
        return _give_up(out, "--after-upgrade names its own folder, so --root is not for it")
    if upgrade_root is not None and not upgrade_root.is_dir():
        return _give_up(out, f"the data root {upgrade_root} of the earlier version is not there")
    if options.proofreading:
        try:
            proofreading = _stand_in(Path(options.proofreading).expanduser().resolve())
        except (OSError, ValueError) as exc:
            return _give_up(out, f"--proofreading: {exc}")
    upgrade_name = UpgradeWalk.JOURNEY.name
    if upgrade_root is not None and options.journey not in (None, upgrade_name):
        return _give_up(out, f"--after-upgrade walks {upgrade_name}, so --journey is not for it")
    chosen = options.journey or (upgrade_name if upgrade_root is not None else TEACHER_NAME)
    journey = JOURNEYS[chosen]
    # The pictures are written while the walk runs, so their folder must not be the one the
    # walk's isolation removes at the end.
    with isolated(
        upgrade_root if upgrade_root is not None else root_given, keep=options.keep
    ) as root:
        settings = journey.JOURNEY.settings
        if settings is not None:
            settings(root, proofreading)
            # A setup this version has seen: the Setup Assistant is only offered after an update.
            store = app_settings()
            store.setValue(APP_VERSION_KEY, __version__)
            store.sync()
        # Armed before the services are built: a hang there leaves a file to read instead of a
        # job that runs to its limit.
        watchdog = Watchdog(out, journey.TIMEOUT_S)
        watchdog.start()
        try:
            result = walk_main_window(
                journey,
                root,
                build_app_services(),
                screenshots=screenshots,
                out=out,
                watchdog=watchdog,
                proofreading=proofreading,
            )
        finally:
            watchdog.stop()
    write_result(out, result)
    return 0 if result["ok"] else 1


def _stand_in(path: Path) -> ProofreadingSetup:
    """Return the proofreading setup the stand-in wrote at *path*.

    The file holds the address it listens at and the two models it serves
    (``tests/fakes/serve_stand_in.py``).  The words stay :class:`ProofreadingSetup`'s defaults,
    which are what the stand-in answers with.

    Raises:
        ValueError: the file holds no stand-in: it is missing, or one of the three is empty.
    """
    said = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(said, dict):
        raise ValueError(f"{path} holds no stand-in")
    missing = [key for key in ("url", "model", "compare_model") if not said.get(key)]
    if missing:
        raise ValueError(f"{path} names no {', '.join(missing)}")
    return ProofreadingSetup(
        url=str(said["url"]), model=str(said["model"]), compare_model=str(said["compare_model"])
    )


def _give_up(out: Path, why: str) -> int:
    """Write a result that says *why* nothing was walked, and return 1.

    A windowed build has no console, so the reason has to reach the file too.
    """
    result = empty_result()
    result["platform"] = sys.platform
    result["failed"] = [why]
    write_result(out, result)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
