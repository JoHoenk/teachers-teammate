"""Hidden command-line modes of the installed app.

The frozen build is ``--windowed``: on Windows it has no console, so these modes report
through a file and through the exit code. ``teachers_teammate/frozen_entry.py`` dispatches them
before the splash screen and before any heavy import.

``run_smoke_test`` is what proves a build is complete: the modules the app loads lazily,
Qt's image plugins, the reader's OpenCV runtime, PDF and DOCX writing, the provider list,
the Setup Assistant building a plan, the bundled assets, the model files the app carries
itself, the absence of unused Qt modules, the pip dispatch and the add-on constraints and
lock. CI runs it on every build
(see ``.github/workflows/build_artifacts.yml``) and the Windows installer test runs it again
on the installed copy.

``run_addon_smoke_test`` installs every add-on through the app's own pip and merge and uses it;
it needs the network, so CI runs it as a step of its own.

``forget_keys`` is what the uninstaller calls before it removes the program files: the API
keys sit in the system keychain, which no uninstaller can enumerate.

``run_script`` runs a script handed to the app — ``--_run_script <script.py> <file.json> [args…]``
— in the app's own process.  The app walkthrough is such a script: it builds the real main
window and plays a teacher, so no test-only code ships in the bundle.  A bundle runs only the
scripts its build recorded digests for (``teachers_teammate/_build/run_scripts.txt``,
``tools/build/run_scripts.py``), so a changed script needs a new build; a source run takes any.
The script's own folder is importable for the run, for the modules whose digests the same list
names and no others: the walkthrough imports the driver mounted beside it, and a planted module
of that name runs no code.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
import types
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PySide6.QtCore import QCoreApplication

    from teachers_teammate.application.ai_resources import SetupAnswers, SetupPlan
    from teachers_teammate.composition import AppServices
    from teachers_teammate.gui.setup import SetupAssistant

# Modules the app loads lazily — a menu action, an import inside a function. PyInstaller
# cannot see them, so the smoke test is what proves they made it into the bundle.
_LAZY_MODULES: tuple[str, ...] = (
    "teachers_teammate.gui._main_window",
    "teachers_teammate.gui.setup",
    "teachers_teammate.gui.settings",
    "cv2",
    "pypdfium2",
    "docx",
    "ollama",
    "keyring",
    "yaml",
    "markdown_it",
    "platformdirs",
    "qdarkstyle",
    "rapidfuzz",
)

# Image formats the app reads (infrastructure/input_providers.py). A bundle diet that drops
# Qt's image plugins shows up here, not in a teacher's first scan.
_IMAGE_FORMATS: tuple[str, ...] = ("png", "jpg", "tiff", "webp")

# The built-in reader runs its ONNX models through OpenCV's dnn module; the lock pins 5.x.
_MIN_CV_MAJOR = 5

#: The two texts the Licenses window shows, one per tab; an empty one is a broken build.
_LICENSE_FILE = "teachers_teammate/assets/LICENSE.txt"
_THIRD_PARTY_FILE = "teachers_teammate/assets/third_party_licenses.txt"

# Files the installed app shows: the user guide pages, the license texts, the icon and the
# splash image. A missing one is silent in the GUI (an empty tab, no picture), so check it.
_ASSETS: tuple[str, ...] = (
    _LICENSE_FILE,
    _THIRD_PARTY_FILE,
    "teachers_teammate/assets/third_party_inventory.csv",
    "teachers_teammate/assets/teachers_teammate.png",
    "teachers_teammate/assets/teachers_teammate_icon.png",
    "docs/using_the_app.md",
    "docs/advanced_user_guide.md",
    "docs/index.md",
)

# Packages whose copy in the add-on folder would shadow the bundled one and break the app, which
# is why the constraints file must pin them to what the bundle carries.
_CONSTRAINED_RUNTIME_PACKAGES: tuple[str, ...] = ("numpy", "pydantic", "requests", "pillow")

# The address the Setup Assistant check points the app at.  Nothing listens on port 9, so the
# answer is the same on every machine and an Ollama on a developer's computer cannot change it.
SETUP_OLLAMA_URL = "http://127.0.0.1:9"

# How long the Setup Assistant check waits for the setup plan to arrive.  A module constant, so a test
# can lower it instead of waiting half a minute for a timeout it provoked itself.
SETUP_PLAN_TIMEOUT_MS = 30_000

# The pages the check clicks through: Welcome, Classes, Local AI, Proofreading, Privacy → Summary.
SETUP_PAGES = 5

# Qt modules the app does not use: one in the bundle would be size for nothing. ``tools/build/teachers-teammate.spec`` drops
# the same names (a unit test keeps the two lists equal); the smoke test is the check on the
# finished bundle.
UNUSED_QT_MODULES: tuple[str, ...] = (
    "Charts",
    "DataVisualization",
    "Graphs",
    "HttpServer",
    "Lottie",
    "NetworkAuth",
    "Quick3D",
    "QuickTimeline",
    "VirtualKeyboard",
    "WaylandCompositor",
)

# A check returns ``None`` when it passes and a short description of the problem when it fails.
Check = Callable[[], "str | None"]

#: Where the build records the digests of the scripts ``--_run_script`` may run.
RUN_SCRIPTS_RELATIVE = Path("teachers_teammate") / "_build" / "run_scripts.txt"


def _root() -> Path:
    """Return the folder the bundled files sit in (``sys._MEIPASS`` when frozen)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass is not None:
        return Path(meipass)
    return Path(__file__).resolve().parent.parent


def _run_scripts_list() -> list[tuple[str, str]] | None:
    """Return the ``(digest, name)`` lines of the list of files this bundle may run.

    ``None`` in a source run, which runs any script; a frozen bundle without the list returns
    an empty list, and then runs no script at all.
    """
    if not getattr(sys, "frozen", False):
        return None
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass is None:
        return []
    try:
        text = (Path(meipass) / RUN_SCRIPTS_RELATIVE).read_text(encoding="utf-8")
    except OSError:
        # No list in the bundle: the build that wrote it is broken, and no script may run.
        return []
    return [
        (fields[0].lower(), fields[1] if len(fields) > 1 else "")
        for line in text.splitlines()
        if (fields := line.split())
    ]


def _check_imports() -> str | None:
    """Import every lazily loaded module; name the ones that fail."""
    problems: list[str] = []
    for name in _LAZY_MODULES:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 — any failure means "not bundled"
            problems.append(f"{name} ({type(exc).__name__}: {exc})")
    return "; ".join(problems) or None


def _check_qt() -> str | None:
    """Start Qt headless and check the image formats the app reads.

    A ``QApplication``, not a ``QGuiApplication``: the Setup Assistant check builds a ``QWizard``
    afterwards, and Qt refuses to create a ``QApplication`` once a ``QGuiApplication`` exists.
    A ``QApplication`` is a ``QGuiApplication``, so this check's own work is unaffected.
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QImageReader  # noqa: PLC0415
    from PySide6.QtWidgets import QApplication  # noqa: PLC0415

    if QApplication.instance() is None:
        QApplication([])
    supported = {bytes(fmt.data()).decode() for fmt in QImageReader.supportedImageFormats()}
    missing = [fmt for fmt in _IMAGE_FORMATS if fmt not in supported]
    if missing:
        return f"Qt cannot read {', '.join(missing)} (has {', '.join(sorted(supported))})"
    return None


def _setup_answers(settings: Mapping[str, object]) -> SetupAnswers:
    """Return the answers the check walks the wizard with: handwritten pages, local proofreading."""
    from teachers_teammate.application.ai_resources import (  # noqa: PLC0415
        HandIn,
        ProofreadingPlace,
        SetupAnswers,
    )

    return SetupAnswers(
        language=str(settings["language"]),
        hand_in=HandIn.HANDWRITTEN,
        proofreading=ProofreadingPlace.LOCAL,
        ollama_url=str(settings["ollama_url"]),
        hardware_profile=str(settings["hardware_profile"]),
        local_ai_shown=True,
    )


def _setup_plan_problem(plan: SetupPlan) -> str | None:
    """Return what is wrong with *plan*, or ``None`` when it is what the defaults should give."""
    from teachers_teammate.domain.providers import OLLAMA_PROVIDER, is_self_hosted  # noqa: PLC0415

    if not plan.steps:
        return "the setup plan has no step"
    provider = plan.settings.get("correction_provider")
    if not is_self_hosted(provider):
        return f"the setup plan proofreads with {provider!r} instead of {OLLAMA_PROVIDER!r}"
    return None


def _wait_for_setup_plan(app: QCoreApplication, assistant: SetupAssistant) -> SetupPlan | None:
    """Pump the event loop until the summary page's plan arrives, or the timeout passes."""
    deadline = time.monotonic() + SETUP_PLAN_TIMEOUT_MS / 1000
    while time.monotonic() < deadline:
        app.processEvents()
        plan = assistant.plan()
        if plan is not None:
            return plan
        time.sleep(0.01)
    app.processEvents()
    return assistant.plan()


def _walk_setup_assistant(
    service: AppServices,
    settings: Mapping[str, object],
) -> str | None:
    """Build the wizard on *service*, click through to the summary, check the setup plan."""
    from PySide6.QtCore import QEvent  # noqa: PLC0415
    from PySide6.QtWidgets import QApplication  # noqa: PLC0415

    from teachers_teammate.gui._background import wait_for_background_tasks  # noqa: PLC0415
    from teachers_teammate.gui.composition import ai_services  # noqa: PLC0415
    from teachers_teammate.gui.setup import SetupAssistant, SetupContext  # noqa: PLC0415
    from teachers_teammate.gui.setup._flow import ORDER  # noqa: PLC0415

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    elif not isinstance(app, QApplication):
        # A QGuiApplication is already running: Qt aborts the process on a second application,
        # so say what is wrong instead of taking the whole smoke test down with it.
        return f"Qt runs as {type(app).__name__}, so no wizard can be built"
    try:
        assistant = SetupAssistant(
            SetupContext(
                settings=settings,
                ai=ai_services(service),
                ollama=service.ollama,
                addons=service.addons,
                anonymization=service.anonymization,
                setup=service.setup,
            )
        )
    except Exception as exc:  # noqa: BLE001 — a page that cannot be built is a failed check
        return f"the wizard could not be built ({type(exc).__name__}: {exc})"
    try:
        assistant.show()
        for _ in range(SETUP_PAGES):
            assistant.next()
        plan = _wait_for_setup_plan(app, assistant)
        if plan is None:
            current = assistant.currentId()
            page = ORDER[current] if current >= 0 else "no page"
            return f"no setup plan after {SETUP_PLAN_TIMEOUT_MS / 1000:g} s, stuck on {page}"
        return _setup_plan_problem(plan)
    finally:
        assistant.reject()
        assistant.deleteLater()
        app.processEvents()
        # Outside an event loop only an explicit call runs the deletion: the wizard goes now.
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        wait_for_background_tasks()


def _check_setup_assistant() -> str | None:
    """Build the Setup Assistant on the real service and walk it to the setup plan.

    The service first, on this thread: a failure inside ``setup_facts`` keeps its own exception
    type and message, which the summary page would throw away and show as a headline.  Then the
    wizard itself, so the pages, the thread pool and the setup plan arriving from it are exercised too.

    Nothing lands in the user's folders: the cache, the config root and the data root are one
    temporary folder for the duration of the check.
    """
    from teachers_teammate.composition import build_app_services  # noqa: PLC0415
    from teachers_teammate.config import OVERRIDE_ROOT_VARIABLE  # noqa: PLC0415
    from teachers_teammate.settings_schema import DEFAULTS  # noqa: PLC0415

    previous = {name: os.environ.get(name) for name in ("QT_QPA_PLATFORM", OVERRIDE_ROOT_VARIABLE)}
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        with tempfile.TemporaryDirectory(
            prefix="teachers-teammate-smoke-", ignore_cleanup_errors=True
        ) as folder:
            os.environ[OVERRIDE_ROOT_VARIABLE] = folder
            settings = dict(DEFAULTS)
            settings["ollama_url"] = SETUP_OLLAMA_URL
            # The real detection runs in the frozen process: subprocesses, psutil, the platform's
            # own memory query.  That is part of what this check is for.
            settings["hardware_profile"] = "auto"
            service = build_app_services()
            plan = service.setup.plan_setup(_setup_answers(settings), settings)
            problem = _setup_plan_problem(plan)
            if problem is not None:
                return problem
            return _walk_setup_assistant(service, settings)
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _check_stylesheet() -> str | None:
    """Load the dark stylesheet the way the main window does.

    ``import qdarkstyle`` alone is not enough: qdarkstyle imports ``qtpy`` (and qtpy imports
    ``packaging``) only when the stylesheet is loaded, so a bundle without either one passes the
    import check and then fails when the window opens.
    """
    import qdarkstyle  # noqa: PLC0415

    if not qdarkstyle.load_stylesheet(qt_api="pyside6"):
        return "qdarkstyle.load_stylesheet returned an empty stylesheet"
    return None


def _check_reader_runtime() -> str | None:
    """Check the OpenCV runtime the built-in reader needs."""
    import cv2  # noqa: PLC0415

    if not hasattr(cv2.dnn, "readNetFromONNX"):
        return "cv2.dnn.readNetFromONNX is missing"
    major = int(str(cv2.__version__).split(".")[0])
    if major < _MIN_CV_MAJOR:
        return f"cv2 {cv2.__version__} is older than {_MIN_CV_MAJOR}.0"
    return None


def _check_scan_places() -> str | None:
    """Align two short texts by their characters, as the scan's marks are made."""
    from teachers_teammate.application.engines import opcodes  # noqa: PLC0415

    found = opcodes("Die Katze", "Die Kotze")
    if [tag for tag, *_ in found] != ["equal", "replace", "equal"]:
        return f"the character alignment gave {found}"
    return None


def _check_pdf() -> str | None:
    """Create a PDF page with pypdfium2."""
    import pypdfium2  # noqa: PLC0415

    document = pypdfium2.PdfDocument.new()
    try:
        document.new_page(100, 100)
    finally:
        document.close()
    return None


def _check_docx() -> str | None:
    """Write a DOCX document into memory."""
    import docx  # noqa: PLC0415

    document = docx.Document()
    document.add_paragraph("smoke test")
    document.save(BytesIO())
    return None


def _check_providers() -> str | None:
    """Check the plug-in module of every online provider in the domain's table.

    The table is the list: in a bundle the modules live in the archive, not as files on disk.  A
    bundle then builds each provider's client with a key that is not one, so a package frozen
    without what the integration needs fails here instead of on a teacher's first proofread.  No
    request is made: the client is only constructed.
    """
    from teachers_teammate.domain.providers import (  # noqa: PLC0415
        default_model,
        online_providers,
    )

    listed = online_providers()
    if not listed:
        return "no provider is listed"
    frozen = bool(getattr(sys, "frozen", False))
    problems: list[str] = []
    for name in listed:
        try:
            module = importlib.import_module(f"teachers_teammate.infrastructure.providers.{name}")
        except Exception as exc:  # noqa: BLE001 — any failure means "not bundled"
            problems.append(f"{name} ({type(exc).__name__}: {exc})")
            continue
        if not frozen:
            continue
        try:
            module.create(default_model(name), temperature=0.0, api_key=_DUMMY_KEY)
        except Exception as exc:  # noqa: BLE001 — a client that cannot be built is the finding
            problems.append(f"{name} client ({type(exc).__name__}: {exc})")
    return "; ".join(problems) or None


def _check_assets() -> str | None:
    """Check the bundled assets (frozen builds only)."""
    root = _root()
    missing = [rel for rel in _ASSETS if not (root / rel).is_file()]
    if missing:
        return "missing " + ", ".join(missing)
    empty = [rel for rel in (_LICENSE_FILE, _THIRD_PARTY_FILE) if (root / rel).stat().st_size == 0]
    if empty:
        return "empty " + ", ".join(empty)
    return None


def unused_qt_files(names: Iterable[str]) -> list[str]:
    """Return the file or folder names (without their folder) that belong to an unused Qt module.

    Matches the library (``libQt6Charts.so.6``, ``Qt6Charts.dll``) and the Python module
    (``QtCharts.abi3.so``, ``QtCharts.pyd``) of each module in :data:`UNUSED_QT_MODULES`.
    """
    prefixes = tuple(
        f"{lib}{qt}{module}"
        for module in UNUSED_QT_MODULES
        for qt in ("Qt6", "Qt")
        for lib in ("lib", "")
    )
    return sorted(name for name in names if name.startswith(prefixes))


def _check_qt_modules() -> str | None:
    """Check that no unused Qt module is in the bundle (frozen builds only)."""
    found: list[str] = []
    for folder, folders, files in os.walk(_root()):
        names = [*folders, *files]
        found += [str(Path(folder, name)) for name in unused_qt_files(names)]
    if found:
        return "Unused Qt modules in the bundle: " + ", ".join(sorted(found))
    return None


def _check_pip() -> str | None:
    """Check that the bundled pip answers through the app's pip dispatch (frozen only)."""
    from teachers_teammate.infrastructure.subprocess_utils import (  # noqa: PLC0415
        child_env,
    )

    try:
        result = subprocess.run(
            [sys.executable, "--_pip_install_mode", "--version"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env=child_env(),
        )
    except OSError as exc:
        return f"pip dispatch could not start: {exc}"
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        return f"pip dispatch exited {result.returncode}: {detail[-1] if detail else 'no output'}"
    return None


def _check_addon_constraints() -> str | None:
    """Check that the add-on constraints match the packages the bundle really carries (frozen only).

    The installed app gives this file to pip for every add-on install; a missing or stale one
    would let an add-on bring its own numpy or pydantic.
    """
    from teachers_teammate.infrastructure.addon_list import (  # noqa: PLC0415
        ADDON_CONSTRAINTS_RELATIVE,
        addon_constraints_path,
        read_constraints,
    )

    path = addon_constraints_path()
    if path is None:
        return f"{ADDON_CONSTRAINTS_RELATIVE} is not in the bundle"
    pins = read_constraints(path)
    if not pins:
        return f"{path.name} lists no package"
    problems: list[str] = []
    for name in _CONSTRAINED_RUNTIME_PACKAGES:
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            problems.append(f"{name} is not in the bundle")
            continue
        pinned = pins.get(name.lower())
        if pinned != installed:
            problems.append(f"{name} is {installed} but the constraints say {pinned}")
    return "; ".join(problems) or None


def _check_ca_store() -> str | None:
    """Check that the bundle's ``ssl`` finds CA certificates (frozen only).

    A frozen ``urllib`` has no certificate store of its own: with none, every HTTPS request the
    app makes — the update check, a provider call — fails at the handshake.
    """
    import ssl  # noqa: PLC0415

    count = ssl.create_default_context().cert_store_stats()["x509_ca"]
    return None if count else "ssl finds no CA certificate (x509_ca: 0)"


def _check_bundled_models() -> str | None:
    """Check that the reader, page and name-detection models ship with the app (frozen only).

    They are what makes the default setup work without a download; a bundle without them would
    still start, and only ask a teacher for files the installer was supposed to bring.
    """
    from teachers_teammate.domain.local_models import PAGE_MODELS, READER_MODELS  # noqa: PLC0415
    from teachers_teammate.domain.name_models import (  # noqa: PLC0415
        BUNDLED_NAME_MODELS,
        NAME_MODELS,
    )
    from teachers_teammate.infrastructure.model_files import ModelStore  # noqa: PLC0415

    # The bundle alone: a model downloaded earlier into the user's folder must not hide a build
    # that left its own copy out.
    carried = (*READER_MODELS, *PAGE_MODELS)
    carried += tuple(NAME_MODELS[name] for name in sorted(BUNDLED_NAME_MODELS))
    missing = ModelStore().bundled_missing(carried)
    if missing:
        return "not in the bundle: " + ", ".join(model.key for model in missing)
    return None


def _check_keychain() -> str | None:
    """Check that a real keychain backend is available (Windows and macOS only)."""
    import keyring  # noqa: PLC0415

    backend = keyring.get_keyring()
    if getattr(backend, "priority", 0) <= 0:
        return f"no usable keychain backend ({type(backend).__name__})"
    return None


def _checks() -> list[tuple[str, Check]]:
    """Return the checks that apply to this build and platform."""
    frozen = bool(getattr(sys, "frozen", False))
    checks: list[tuple[str, Check]] = [
        ("imports", _check_imports),
        ("qt", _check_qt),
        ("stylesheet", _check_stylesheet),
        ("setup assistant", _check_setup_assistant),
        ("reader", _check_reader_runtime),
        ("scan places", _check_scan_places),
        ("pdf", _check_pdf),
        ("docx", _check_docx),
        ("providers", _check_providers),
    ]
    if frozen:
        checks += [
            ("assets", _check_assets),
            ("models", _check_bundled_models),
            ("name detection", _check_name_detection),
            ("qt modules", _check_qt_modules),
            ("pip", _check_pip),
            ("addon constraints", _check_addon_constraints),
            ("ca store", _check_ca_store),
        ]
    if sys.platform in ("win32", "darwin"):
        checks.append(("keychain", _check_keychain))
    return checks


def _reported_version(
    name: str, module: object, import_module: Callable[[str], object] = importlib.import_module
) -> str:
    """Return the version of the distribution behind *module*, ``""`` when it carries none.

    ``cv2.__version__`` is OpenCV's own version (``5.1.0``); the wheel's build number, which is
    the version ``third_party_licenses/inventory.csv`` names (``5.1.0.95``), is kept apart in
    ``cv2.version.opencv_version``.  Reporting the wrong one fails every bundle's smoke check.
    """
    if name == "cv2":
        try:
            return str(getattr(import_module("cv2.version"), "opencv_version", ""))
        except ImportError:
            # A wheel without ``cv2.version`` has no build number to report; the check fails.
            return ""
    return str(getattr(module, "__version__", "") or "")


def _versions() -> dict[str, str]:
    """Return the versions of the runtime packages, for the result file."""
    versions = {"python": sys.version.split()[0]}
    for name in ("PySide6", "cv2", "numpy", "pypdfium2", "docx", "ollama", "keyring"):
        try:
            module = importlib.import_module(name)
        except Exception:  # noqa: BLE001 — a missing package is a failed check, not a crash
            continue
        version = _reported_version(name, module)
        if version:
            versions[name] = version
    return versions


def forget_keys() -> int:
    """Delete every provider's API key from the keychain and from the key file.

    The uninstaller runs this before it removes the program files: the keys live in the
    Windows Credential Manager, which no uninstaller can enumerate.  It deletes the key file
    and the window store, where an earlier version kept keys, itself.
    """
    from teachers_teammate.application.api_keys import ApiKeys  # noqa: PLC0415
    from teachers_teammate.infrastructure.credential_store import CredentialStore  # noqa: PLC0415

    try:
        ApiKeys(CredentialStore(), os.environ.get).forget_all()
    except OSError:
        # The exit code carries this to the uninstaller, which deletes the key file anyway.
        return 1
    return 0


def set_update_check(value: str, folder: str = "") -> int:
    """Switch the start-up update check on (``"on"``) or off (``"off"``) in the settings file.

    The installer runs this for the box on its second page.  Only the one key changes: the file
    is read, the key set and the file written back the way the main window saves it, so a
    teacher's other settings stay (comments do not: the main window does not keep them either).
    A settings file that cannot be read is left alone and the exit code is 1; the installer
    goes on, and the check stays as it was.

    Args:
        value: ``"on"`` or ``"off"``; anything else is refused (exit code 2).
        folder: The settings folder of the teacher.  Empty means the folder of the account that
            runs this.  An install that Windows runs with the rights of another account (an
            administrator's password typed for a teacher) names the teacher's folder here.
    """
    from teachers_teammate.exceptions import ConfigFileParseError  # noqa: PLC0415
    from teachers_teammate.infrastructure.settings_store import TomlSettingsFile  # noqa: PLC0415
    from teachers_teammate.infrastructure.storage_root import (  # noqa: PLC0415
        default_config_path,
        resolve_config_path,
    )

    if value not in ("on", "off"):
        return 2
    store = TomlSettingsFile()
    try:
        if folder:
            path = Path(folder) / default_config_path().name
        else:
            # The settings an earlier version left in the cache folder are moved first, so the
            # new file does not hide them.
            path = resolve_config_path(None) or default_config_path()
        values = store.load(path).values if path.is_file() else {}
        values["check_for_updates"] = value == "on"
        store.save(path, values)
    except ConfigFileParseError, OSError:
        # The exit code carries this to the installer; the settings file is left as it is.
        return 1
    return 0


#: A key no vendor accepts: the providers check builds a client with one, and sends nothing.
_DUMMY_KEY = "smoke-test"
#: The name every bundled model must find in its own language's sentence.
_SMOKE_NAME = "Schmidt"
#: One sentence per bundled name-detection model: a sentence in the model's own language, so a
#: model that arrived but cannot recognise a name in it is a failed check.
_SMOKE_SENTENCES: dict[str, str] = {
    "de_core_news_sm": "Gestern ist Anna Schmidt nach Berlin gezogen.",
    "en_core_web_sm": "Yesterday Anna Schmidt moved to Berlin.",
    "nl_core_news_sm": "Gisteren is Anna Schmidt naar Berlijn verhuisd.",
    "pt_core_news_sm": "Ontem a Anna Schmidt mudou-se para Berlim.",
    "xx_ent_wiki_sm": "Yesterday Anna Schmidt moved to Berlin.",
}
#: How many lines of pip's output the result file keeps when a check failed.
_ADDON_LOG_TAIL = 200


def _install_addons(target: Path, log: list[str]) -> list[str]:
    """Install every add-on package into *target*; return the failures.

    The name-detection models are files, not packages: the bundle carries them, and
    ``_check_name_detection`` loads them from the model store.
    """
    from teachers_teammate.domain.addon_packages import addon_requirements  # noqa: PLC0415
    from teachers_teammate.infrastructure.addon_pip import (  # noqa: PLC0415
        install_addon_subprocess,
    )

    problems: list[str] = []
    for addon in addon_requirements():
        try:
            install_addon_subprocess(addon, target, log.append)
        except (OSError, RuntimeError) as exc:
            problems.append(f"install {addon}: {exc}")
    return problems


def _use_addons(target: Path) -> None:
    """Put *target* first on the import path, as ``inject_packages_dir`` does at a start."""
    sys.path.insert(0, str(target))
    if sys.platform == "win32" and target.is_dir():
        os.add_dll_directory(str(target))
    importlib.invalidate_caches()


def _check_addon_imports() -> list[str]:
    """Import the module of every add-on; name the ones that fail."""
    from teachers_teammate.domain.addon_packages import (  # noqa: PLC0415
        addon_module,
        addon_requirements,
    )

    problems: list[str] = []
    for addon in addon_requirements():
        module = addon_module(addon)
        try:
            importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001 — any failure is what this check looks for
            problems.append(f"import {module}: {type(exc).__name__}: {exc}")
    return problems


def _check_name_detection() -> str | None:
    """Hide a name with every bundled model, the way a run does (frozen only).

    Each model is loaded from the bundle's own folder and forced as the primary one, so this is
    the six languages the app carries and not the one the computer's language happens to need.
    """
    from teachers_teammate.domain.anonymization import AnonymizerConfig  # noqa: PLC0415
    from teachers_teammate.domain.name_models import BUNDLED_NAME_MODELS  # noqa: PLC0415
    from teachers_teammate.infrastructure.model_files import ModelStore  # noqa: PLC0415
    from teachers_teammate.infrastructure.spacy_models import SpacyModels  # noqa: PLC0415

    models = SpacyModels(ModelStore())
    problems: list[str] = []
    for model in sorted(BUNDLED_NAME_MODELS):
        sentence = _SMOKE_SENTENCES[model]
        try:
            anonymizer = models.anonymizer(
                "English", AnonymizerConfig(primary_model=model, patterns=())
            )
            anonymized, _mapping = anonymizer.anonymize(sentence)
        except Exception as exc:  # noqa: BLE001 — a model that does not load is the finding
            problems.append(f"{model} ({type(exc).__name__}: {exc})")
            continue
        if _SMOKE_NAME in anonymized:
            problems.append(f"{model}: the name stayed ({anonymized!r})")
    return "; ".join(problems) or None


def run_addon_smoke_test(out_path: Path) -> int:
    """Install every add-on as the Add-ons page does, use it, write the JSON result; 0 if all pass.

    The add-ons go into a temporary folder through the app's own pip and merge, so a package the
    bundle promises (``addon_constraints.txt``) but carries only in part shows up here.  Needs the
    network; CI runs it on every build.  Only the installed app: from source, pip would install
    into the active environment.
    """
    failed: list[str] = []
    log: list[str] = []
    if not getattr(sys, "frozen", False):
        failed.append("add-ons are installed only by the installed app")
    else:
        with tempfile.TemporaryDirectory(
            prefix="teachers-teammate-addons-", ignore_cleanup_errors=True
        ) as folder:
            target = Path(folder) / "packages"
            failed += _install_addons(target, log)
            _use_addons(target)
            failed += _check_addon_imports()
            try:
                problem = _check_name_detection()
            except Exception as exc:  # noqa: BLE001 — a check that raises is a failed check
                problem = f"{type(exc).__name__}: {exc}"
            if problem:
                failed.append(f"name detection: {problem}")
    result: dict[str, object] = {"ok": not failed, "failed": failed}
    if failed:
        result["pip"] = [line.rstrip() for line in log[-_ADDON_LOG_TAIL:]]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0 if not failed else 1


def _write_result(out_path: Path, result: dict[str, object]) -> None:
    """Write *result* as the JSON file a walkthrough run is read from."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def _script_exit(exc: SystemExit) -> tuple[int, str]:
    """Return the exit code a ``SystemExit`` stands for and its message, if it carries one.

    A message counts as code 1, as Python counts it.
    """
    code = exc.code
    if code is None:
        return 0, ""
    if isinstance(code, int):
        return code, ""
    return 1, str(code)


def _add_failure(out_path: Path, failure: str, extra: dict[str, object]) -> None:
    """Add *failure* to the result the script already wrote, or write a result of its own.

    What the script recorded before it failed stays: a walk that got through nine steps says so.
    """
    result: dict[str, object] = {}
    try:
        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            result = loaded
    except OSError, ValueError:
        # No result file to read, or one this run cannot use: the failure alone is the result.
        pass
    failed = result.get("failed")
    result["ok"] = False
    result["failed"] = [*(failed if isinstance(failed, list) else []), failure]
    result.update(extra)
    _write_result(out_path, result)


def _run_as_main(source: bytes, script: Path) -> None:
    """Run *source*, the bytes of *script*, as ``__main__``, the way ``runpy.run_path`` does.

    The module stands in ``sys.modules["__main__"]`` while it runs, so dataclasses and pickling
    find it, and no folder is added to ``sys.path``.
    """
    module = types.ModuleType("__main__")
    module.__file__ = str(script)
    code = compile(source, str(script), "exec")
    previous = sys.modules.get("__main__")
    sys.modules["__main__"] = module
    try:
        exec(code, module.__dict__)
    finally:
        if previous is None:
            sys.modules.pop("__main__", None)
        else:
            sys.modules["__main__"] = previous


class RefusedModule(ImportError):
    """A module beside a script whose bytes the build's digest list does not name.

    An ``ImportError``, because that is what an import of it is; not a ``ModuleNotFoundError``,
    so a script's own fallback for a module it cannot find does not swallow the refusal.  The
    message is the line the result carries.
    """

    def __init__(self, module: str) -> None:
        super().__init__(
            f"this bundle does not run {module}.py: its digest is not listed", name=module
        )


class BesideScriptFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Import a module from a script's own folder, from the bytes the build's list names.

    ``run_script`` puts one of these in front of ``sys.meta_path`` for the run.  A script that
    lives alone in a folder beside the modules it imports — the walkthrough and its driver in a
    bundle — reaches them through this, and not by adding the folder to ``sys.path``, which is
    how a planted module of the driver's name would run code in the signed process.  Only the
    top-level modules are reached: a submodule would be a file the digest list did not name.
    """

    def __init__(self, folder: Path, listed: set[tuple[str, str]]) -> None:
        self._folder = folder
        self._listed = listed
        self._sources: dict[str, bytes] = {}
        self._loaded: set[str] = set()

    def find_spec(
        self,
        fullname: str,
        _path: Iterable[str] | None = None,
        _target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        """Return the spec of *fullname* when the list holds its digest; refuse it otherwise.

        The folder is the one the script sits in, so the import machinery's own search paths,
        which the arguments carry, are of no use here.
        """
        if "." in fullname:
            return None
        try:
            # Read once: the bytes checked are the bytes that run, as for the script itself.
            source = (self._folder / f"{fullname}.py").read_bytes()
        except OSError:
            # No file of that name beside the script: it is not this folder's to import, and
            # the finders behind this one answer for it.
            return None
        # The name goes with the digest: a listed file under another name would stand in for a
        # module of that name, a standard one included.
        if (hashlib.sha256(source).hexdigest(), f"{fullname}.py") not in self._listed:
            raise RefusedModule(fullname)
        self._sources[fullname] = source
        return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, _spec: importlib.machinery.ModuleSpec) -> types.ModuleType | None:
        """Return ``None``: the import machinery makes the module from the spec."""
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        """Run the bytes checked in :meth:`find_spec` as *module*."""
        source = self._sources.pop(module.__name__)
        script = self._folder / f"{module.__name__}.py"
        module.__file__ = str(script)
        self._loaded.add(module.__name__)
        exec(compile(source, str(script), "exec"), module.__dict__)

    def forget(self) -> None:
        """Drop the modules this finder loaded: they belong to the run that is over."""
        for name in self._loaded:
            sys.modules.pop(name, None)
        self._loaded.clear()


def run_script(script: Path, out_path: Path, args: list[str]) -> int:
    """Run *script* in this process as ``__main__``; 0 when what it checked passed.

    A frozen bundle runs only the scripts its build recorded digests for: the walkthrough and the
    update banner CI walks the installed app with.  Any other file would be arbitrary code with
    the app's privileges, so it is refused with exit 2 and the result says why.  A source run
    takes any script.

    The script's own folder is importable for the run for the modules the same list names, and
    from the bytes that were checked; a module beside the script whose digest is not listed is
    refused the same way.  A folder on ``sys.path`` would make every file in it importable, so
    neither a bundle nor a source run has it there.

    The script writes the result file itself.  This runner adds to it when the script failed
    without saying so (an exception that got away, an exit with a message) and writes it when
    there is none (a script this bundle may not run, a missing script, a script that ended
    without a result).  A result left by an earlier run is removed first, so a script that writes
    nothing cannot pass on it.  On Windows the windowed build has no stderr, so the file is the
    only place a crash shows.

    Args:
        script: The path of the script to run.
        out_path: The file the result belongs in; the script gets it as its first argument.
        args: Further arguments for the script.

    Returns:
        0, the exit code the script chose, or 1 for a failure of its own.
    """
    out_path.unlink(missing_ok=True)
    if not script.is_file():
        _write_result(out_path, {"ok": False, "failed": [f"no script at {script}"]})
        return 2
    # Read once: the bytes that were checked are the bytes that run, so the file cannot be
    # swapped between the check and the run.
    source = script.read_bytes()
    listed = _run_scripts_list()
    if listed is not None:
        digest = hashlib.sha256(source).hexdigest()
        if digest not in {one for one, _name in listed}:
            _write_result(
                out_path,
                {
                    "ok": False,
                    "failed": [f"this bundle does not run {script.name}: its digest is not listed"],
                },
            )
            return 2
    finder = None if listed is None else BesideScriptFinder(script.resolve().parent, set(listed))
    if finder is not None:
        sys.meta_path.insert(0, finder)
    previous = sys.argv
    sys.argv = [str(script), str(out_path), *args]
    code = 0
    message = ""
    try:
        _run_as_main(source, script)
    except SystemExit as exc:
        code, message = _script_exit(exc)
    except RefusedModule as exc:
        _write_result(out_path, {"ok": False, "failed": [str(exc)]})
        return 2
    except BaseException as exc:  # noqa: BLE001 — anything the script raises is its failure
        _add_failure(
            out_path,
            f"uncaught: {type(exc).__name__}: {exc}",
            {"traceback": traceback.format_exc()},
        )
        return 1
    finally:
        sys.argv = previous
        if finder is not None:
            sys.meta_path.remove(finder)
            finder.forget()
    if message:
        _add_failure(out_path, f"exit: {message}", {})
    elif not out_path.is_file():
        _write_result(out_path, {"ok": False, "failed": ["the script wrote no result"]})
        return code or 1
    return code


def run_smoke_test(out_path: Path) -> int:
    """Run every check, write the JSON result to *out_path*, return 0 when all pass.

    The file is written even when a check fails, so a CI job can upload it as an artifact.
    """
    failed: list[str] = []
    for name, check in _checks():
        try:
            problem = check()
        except Exception as exc:  # noqa: BLE001 — a check that raises is a failed check
            problem = f"{type(exc).__name__}: {exc}"
        if problem:
            failed.append(f"{name}: {problem}")
    result = {"ok": not failed, "failed": failed, "versions": _versions()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0 if not failed else 1
