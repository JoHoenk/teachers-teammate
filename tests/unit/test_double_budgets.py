"""The suite's doubles only get rarer: five numbers, each of which may only go down.

A double that does not check the interface it stands in for hides a wrong call; a fixed wait hides
a race the test no longer waits for.  Each count below is what ``tests/`` holds today.  Lowering a
number is the edit a removal makes; raising one is a change to argue for in review, and the message
names the new number so it is never edited by accident.

The fakes the suite shares live in ``tests/fakes/``: ``FakeOllama`` is the one server a test talks
to, ``FakeHardwareProbe`` the one hardware probe, and a stage of ``interfaces.py`` gets a subclass,
never a bare ``MagicMock()``.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from tests._repo import repo_root

SPEC_LESS_DOUBLES = 525
"""How many ``Mock()`` and ``MagicMock()`` calls build a double without ``spec`` or ``autospec``."""

FIXED_WAITS = 116
"""How often the suite waits a fixed time: ``qtbot.wait(<number>)`` and ``time.sleep(``."""

OLLAMA_CLIENT_PATCHES = frozenset(
    {
        "tests/integration/test_pipeline_run.py",
        "tests/integration/test_pipeline_scan_marks.py",
        "tests/tools/test_evaluation_measure.py",
        "tests/tools/test_evaluation_verify_model_catalog.py",
        "tests/unit/_service_helpers.py",
        "tests/unit/test_addons_service.py",
        "tests/unit/test_evaluation.py",
        "tests/unit/test_ocr_processor.py",
        "tests/unit/test_provider_service.py",
        "tests/unit/test_providers.py",
        "tests/unit/test_run_checks.py",
    }
)
"""The files that still patch ``OllamaClient`` or one of its methods: a test's server is
``tests/fakes/fake_ollama.py``."""

GPU_DETECTOR_PATCHES = frozenset(
    {
        "tests/gui/test_gui_setup_walkthrough.py",
        "tests/unit/_service_helpers.py",
        "tests/unit/test_documents_service.py",
        "tests/unit/test_recommendation_service.py",
        "tests/unit/test_run_checks.py",
    }
)
"""The files that still patch ``gpu_detector``: ``HardwareProbe`` is a port a service takes."""

SERVICES_OF_CALLERS = frozenset(
    {
        "tests/gui/_gui_harness.py",
        "tests/gui/_service_stubs.py",
        "tests/gui/test_gui_addon_installer_dialog.py",
        "tests/gui/test_gui_install_round.py",
        "tests/gui/test_gui_lifecycle.py",
        "tests/gui/test_gui_ollama_status_line.py",
        "tests/gui/test_gui_run_start.py",
        "tests/gui/test_gui_settings_pages.py",
        "tests/gui/test_gui_setup_assistant.py",
        "tests/gui/test_gui_setup_pages.py",
        "tests/gui/test_gui_speed_panel.py",
        "tests/gui/test_gui_window_geometry.py",
        "tests/gui/test_gui_worker.py",
        "tests/gui/test_hardware_profile_selector.py",
        "tests/gui/test_ocr_config_selector.py",
        "tests/gui/test_service_stubs.py",
        "tests/unit/test_cli.py",
        "tests/unit/test_settings_schema.py",
    }
)
"""The files that still hand one flat stub to every group of ``AppServices``."""

#: The hardware probe's own test patches the module it tests, which is what that test is for.
_GPU_DETECTOR_TEST = "tests/unit/test_gpu_detector.py"


def _modules() -> Iterator[tuple[str, ast.Module]]:
    """Yield ``(path, tree)`` for every module of the suite, the path relative to the root."""
    root = repo_root()
    for path in sorted((root / "tests").rglob("*.py")):
        yield path.relative_to(root).as_posix(), ast.parse(path.read_text(encoding="utf-8"))


def _callee(call: ast.Call) -> str:
    """Return the last name of what *call* calls: ``wait`` for ``qtbot.wait``."""
    return call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")


def _called_on(call: ast.Call) -> str:
    """Return the name *call* is made on: ``qtbot`` for ``qtbot.wait``, ``patch`` for ``patch.object``."""
    func = call.func
    if not isinstance(func, ast.Attribute):
        return ""
    target = func.value
    return target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")


def _word(node: ast.expr | None) -> object:
    """Return *node* when it is a constant, so the name it holds can be compared."""
    return node.value if isinstance(node, ast.Constant) else None


def _calls() -> Iterator[tuple[str, ast.Call]]:
    """Yield ``(path, call)`` for every call of the suite."""
    for path, tree in _modules():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                yield path, node


def _name_of(node: ast.expr) -> str:
    """Return the last name of *node*: ``gpu_detector`` for ``stage_builder.gpu_detector``."""
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")


def _in_path(node: ast.expr, target: str) -> bool:
    """Return whether *node* is a dotted string that names *target* anywhere along it."""
    word = _word(node)
    return isinstance(word, str) and target in word.split(".")


def _patches(call: ast.Call, target: str) -> bool:
    """Return whether *call* patches *target* or one of its names.

    ``patch("x.X")``, ``patch("x.X.method")``, ``patch.object(X, …)``,
    ``patch.object(module, "X")``, ``setattr(X, …)``, ``setattr(module, "X", …)`` and
    ``setattr("x.X.method", …)`` all count.
    """
    callee = _callee(call)
    args = call.args
    if callee == "object" and _called_on(call) == "patch":
        return bool(args) and (
            _name_of(args[0]) == target or (len(args) > 1 and _word(args[1]) == target)
        )
    if callee == "patch":
        return bool(args) and _in_path(args[0], target)
    if callee == "setattr" and len(args) > 1:
        return _in_path(args[0], target) or _name_of(args[0]) == target or _word(args[1]) == target
    return False


def _files_patching(target: str) -> set[str]:
    """Return every file that patches *target*, the module's own test aside."""
    return {
        path for path, call in _calls() if path != _GPU_DETECTOR_TEST and _patches(call, target)
    }


def test_no_double_is_built_without_a_spec() -> None:
    """
    Given  every ``Mock()`` and ``MagicMock()`` the suite builds
    When   the ones without a ``spec`` or ``autospec`` are counted
    Then   the count equals the budget, so a new one means editing the number and saying why
    """
    spec_less = [
        path
        for path, call in _calls()
        if _callee(call) in {"Mock", "MagicMock"}
        and not ({keyword.arg for keyword in call.keywords} & {"spec", "spec_set", "autospec"})
    ]
    total = len(spec_less)
    per_file = sorted(
        {path: spec_less.count(path) for path in set(spec_less)}.items(),
        key=lambda one: (-one[1], one[0]),
    )
    breakdown = "\n".join(f"  {count:4d}  {path}" for path, count in per_file[:10])

    assert total == SPEC_LESS_DOUBLES, (
        f"tests/ builds {total} doubles without a spec, SPEC_LESS_DOUBLES is {SPEC_LESS_DOUBLES}.\n"
        f"Give the double the interface it stands in for, or set the new number.\n{breakdown}"
    )


def test_fixed_waits_equal_the_budget() -> None:
    """
    Given  every call of the suite
    When   the waits of a fixed time are counted: ``qtbot.wait(<number>)`` and ``time.sleep(``
    Then   the count equals the budget, so a new wait means editing the number and saying why
    """
    fixed = [
        path
        for path, call in _calls()
        if (
            _callee(call) == "wait"
            and _called_on(call) == "qtbot"
            and call.args
            and isinstance(_word(call.args[0]), (int, float))
        )
        or (_callee(call) == "sleep" and _called_on(call) == "time")
    ]
    total = len(fixed)
    per_file = sorted(
        {path: fixed.count(path) for path in set(fixed)}.items(),
        key=lambda one: (-one[1], one[0]),
    )
    breakdown = "\n".join(f"  {count:4d}  {path}" for path, count in per_file[:10])

    assert total == FIXED_WAITS, (
        f"tests/ waits a fixed time {total} times, FIXED_WAITS is {FIXED_WAITS}.\n"
        f"Wait for the signal or the state instead, or set the new number.\n{breakdown}"
    )


def test_ollama_client_is_patched_only_in_the_listed_files() -> None:
    """
    Given  every module of the suite
    When   the calls that patch ``OllamaClient`` are collected
    Then   only the listed files hold one, and a file that no longer does leaves the list
    """
    found = _files_patching("OllamaClient")

    assert not found - OLLAMA_CLIENT_PATCHES, (
        "These files patch OllamaClient; a test's server is tests/fakes/fake_ollama.py:\n"
        + "\n".join(f"  {path}" for path in sorted(found - OLLAMA_CLIENT_PATCHES))
    )
    assert not OLLAMA_CLIENT_PATCHES - found, (
        "These entries of OLLAMA_CLIENT_PATCHES are stale; the files no longer patch it:\n"
        + "\n".join(f"  {path}" for path in sorted(OLLAMA_CLIENT_PATCHES - found))
    )


def test_gpu_detector_is_patched_only_in_the_listed_files() -> None:
    """
    Given  every module of the suite, its own test of the probe aside
    When   the calls that patch ``gpu_detector`` are collected
    Then   only the listed files hold one, and a file that no longer does leaves the list
    """
    found = _files_patching("gpu_detector")

    assert not found - GPU_DETECTOR_PATCHES, (
        "These files patch gpu_detector; HardwareProbe is the port to hand in:\n"
        + "\n".join(f"  {path}" for path in sorted(found - GPU_DETECTOR_PATCHES))
    )
    assert not GPU_DETECTOR_PATCHES - found, (
        "These entries of GPU_DETECTOR_PATCHES are stale; the files no longer patch it:\n"
        + "\n".join(f"  {path}" for path in sorted(GPU_DETECTOR_PATCHES - found))
    )


def test_services_of_has_only_the_listed_callers() -> None:
    """
    Given  every module of the suite
    When   the calls that hand one stub to every group of ``AppServices`` are collected
    Then   only the listed files hold one, and a file that no longer does leaves the list
    """
    found = {path for path, call in _calls() if _callee(call) == "services_of"}

    assert not found - SERVICES_OF_CALLERS, (
        "These files hand every service group the same stub; build the group they need:\n"
        + "\n".join(f"  {path}" for path in sorted(found - SERVICES_OF_CALLERS))
    )
    assert not SERVICES_OF_CALLERS - found, (
        "These entries of SERVICES_OF_CALLERS are stale; the files no longer call services_of:\n"
        + "\n".join(f"  {path}" for path in sorted(SERVICES_OF_CALLERS - found))
    )
