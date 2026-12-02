"""The package's import direction: today's Bazel libraries, and the target layers.

Two tables.  ``ALLOWED`` is the build as it is: each Bazel library of ``//teachers_teammate`` and the
libraries it depends on, so a test that lists only its layer finds everything it imports.
``TARGET_ALLOWED`` is the frame of ``docs/architecture.md`` → "Layers"; where today's code still
crosses it, ``CROSSINGS`` and ``REACHES_OUT`` name the module, and both only shrink.

The same frame holds the evaluation tools, the second driving app beside the presentation: they
call the application's Engine and AI-resources APIs and read domain values, and ``TOOL_CROSSINGS``
names the tool that still reaches the infrastructure.  A build or licence tool reads domain values,
and a file the app ships through the adapter that reads it: ``BUILD_TOOL_ADAPTERS`` names each
such adapter class or function with its reason.  A name is passed on nowhere, in the package or in the tools.
"""

from __future__ import annotations

import ast
from collections.abc import Container
import sys
from pathlib import Path

from tests._repo import package_root, repo_root, tools_root

#: Layer -> the layers it may import (``teachers_teammate/BUILD`` lists the same as ``deps``).
#: An adapter reaches the concrete classes only through ``application``; the modules that wire
#: them (``_COMPOSITION_MODULES``) are the exception, because wiring is their whole job.
ALLOWED: dict[str, frozenset[str]] = {
    "pkg": frozenset(),
    "domain": frozenset({"pkg"}),
    "core": frozenset({"pkg", "domain"}),
    "texts": frozenset({"pkg", "domain"}),
    "ports": frozenset({"pkg", "domain", "core"}),
    "engines": frozenset({"pkg", "domain", "core", "ports", "texts"}),
    "infrastructure": frozenset({"engines", "pkg", "domain", "core", "ports", "texts"}),
    "application": frozenset({"pkg", "domain", "core", "engines", "infrastructure", "ports"}),
    "cli": frozenset({"pkg", "domain", "core", "application", "ports", "texts"}),
    "gui": frozenset({"pkg", "domain", "core", "application", "texts"}),
}

#: The modules that build the concrete classes and hand them to the adapters.  They may import
#: ``infrastructure``; every other adapter module may not.
_COMPOSITION_MODULES: frozenset[str] = frozenset(
    {
        "__main__.py",
        "cli_composition.py",
        "frozen_entry.py",
        "frozen_modes.py",
        "gui/__main__.py",
        "gui/composition.py",
    }
)

_PACKAGE = "teachers_teammate"
_PKG_MODULES = {"exceptions", "__version__", "messages"}
"""The package root's own modules (``_PKG_SRCS`` in ``teachers_teammate/BUILD``)."""
_CORE_MODULES = {
    "atomic_file",
    "cache_keys",
    "config",
    "interfaces",
    "run_rules",
    "settings_schema",
}
_CLI_MODULES = {"cli", "cli_composition", "__main__"}


def _own_parts(relative: Path) -> list[str]:
    """Return the dotted path of the module at *relative*, ``[]`` for the package itself."""
    if relative.name == "__init__.py" and len(relative.parts) == 1:
        return []
    return list(relative.with_suffix("").parts)


def _layer_of(parts: list[str], package: Path) -> str:
    """Return the layer of the module whose dotted path below the package is *parts*."""
    if not parts or parts[0] in _PKG_MODULES:
        return "pkg"
    first = parts[0]
    # The ports are a library of their own inside the application's folder.
    if parts[:2] == ["application", "ports"]:
        return "ports"
    # The text engines are the application's own library.
    if parts[:2] == ["application", "engines"]:
        return "engines"
    if (package / first).is_dir():
        return first
    if first in _CORE_MODULES:
        return "core"
    if first in _CLI_MODULES:
        return "cli"
    if first in {"frozen_entry", "frozen_modes"}:
        return "gui"
    raise AssertionError(f"{first} is in no layer: add it to teachers_teammate/BUILD and here")


def _absolute_module(node: ast.ImportFrom, relative_to: list[str]) -> str:
    """Return the dotted module an ``import from`` names, relative levels resolved."""
    if not node.level:
        return node.module or ""
    base = [_PACKAGE, *relative_to]
    base = base[: len(base) - (node.level - 1)]
    return ".".join([*base, *([node.module] if node.module else [])])


def _imported_modules(path: Path, relative_to: list[str]) -> list[list[str]]:
    """Return the dotted paths (below the package) of every package import in *path*."""
    found: list[list[str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = _absolute_module(node, relative_to)
            names = [module, *(f"{module}.{alias.name}" for alias in node.names)]
        else:
            continue
        for name in names:
            parts = name.split(".")
            if parts[0] == _PACKAGE:
                found.append(parts[1:])
    return found


def test_every_import_points_down_the_layers() -> None:
    """
    Given  the layers of the package and the libraries Bazel builds for them
    When   every import of every module (also the ones inside functions) is read
    Then   each one stays in its own layer or in one the layer's library depends on, so a test
           that lists only its layer finds everything it imports
    """
    package = package_root()
    violations: list[str] = []
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package)
        layer = _layer_of(_own_parts(relative), package)
        allowed = ALLOWED[layer]
        if relative.as_posix() in _COMPOSITION_MODULES:
            # Wiring is the composition root's job: it builds the adapters, and the engines they
            # stand behind.
            allowed = allowed | {"engines", "infrastructure"}
        for target in _imported_modules(path, list(relative.parts[:-1])):
            other = _layer_of(target, package)
            if other != layer and other not in allowed:
                violations.append(f"{relative} ({layer}) imports {'.'.join(target)} ({other})")
    assert not violations, "\n".join(violations)


def _re_exports(path: Path, relative_to: list[str]) -> list[tuple[str, str]]:
    """Return ``(name, module)`` for every ``from module import name as name`` in *path*."""
    found: list[tuple[str, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            module = _absolute_module(node, relative_to)
            found += [(alias.name, module) for alias in node.names if alias.asname == alias.name]
    return found


def _exported(path: Path) -> list[str]:
    """Return the names *path* lists in a module-level ``__all__``."""
    names: list[str] = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        ):
            names += [
                element.value
                for element in getattr(node.value, "elts", [])
                if isinstance(element, ast.Constant)
            ]
    return names


def _imported(path: Path, relative_to: list[str]) -> dict[str, str]:
    """Return ``name -> module`` for every name *path* imports from the package."""
    found: dict[str, str] = {}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            module = _absolute_module(node, relative_to)
            if module.split(".")[0] == _PACKAGE:
                found.update({(alias.asname or alias.name): module for alias in node.names})
    return found


def test_no_module_re_exports_a_name_it_does_not_define() -> None:
    """
    Given  the layers of the package and the modules in them
    When   every way of passing a name through is read: ``from … import Name as Name``, and a
           name of ``__all__`` that the module imported from another layer
    Then   a module publishes only what it defines, so a caller is pointed at the one home
           instead of at a second copy that can drift from it
    """
    package = package_root()
    violations: list[str] = []
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package)
        layer = _layer_of(_own_parts(relative), package)
        relative_to = list(relative.parts[:-1])
        for name, module in _re_exports(path, relative_to):
            if module.split(".")[0] == _PACKAGE:
                violations.append(
                    f"{relative} re-exports {name} from {module}: import it from there instead"
                )
        imported = _imported(path, relative_to)
        # A subpackage's ``__init__`` lists the names of its own modules, which is the API of that
        # package; a name of another layer in ``__all__`` is a second home like any other.
        for name in _exported(path):
            module = imported.get(name)
            if module is None:
                continue
            other = _layer_of(module.split(".")[1:], package)
            if other != layer:
                violations.append(
                    f"{relative} ({layer}) lists {name} in __all__, imported from {module} "
                    f"({other}): import it from there instead"
                )
    assert not violations, "\n".join(violations)


def test_the_rule_recognises_a_name_passed_through(tmp_path: Path) -> None:
    """
    Given  a module that passes a name on with ``import Name as Name``, imports another, and
           lists all of them in ``__all__``
    When   the three ways it can publish a name are read
    Then   the two names it imported are seen, with the module each comes from, and the name it
           defines itself is only in ``__all__``
    """
    module = tmp_path / "passing_on.py"
    module.write_text(
        "from teachers_teammate.domain.teacher_work import WorkTooNewError as WorkTooNewError\n"
        "from teachers_teammate.exceptions import OCRError\n"
        '__all__ = ["WorkTooNewError", "OCRError", "own_name"]\n'
        "own_name = 1\n",
        encoding="utf-8",
    )

    assert _re_exports(module, []) == [("WorkTooNewError", "teachers_teammate.domain.teacher_work")]
    assert _exported(module) == ["WorkTooNewError", "OCRError", "own_name"]
    assert _imported(module, []) == {
        "WorkTooNewError": "teachers_teammate.domain.teacher_work",
        "OCRError": "teachers_teammate.exceptions",
    }


# ── The target layers (docs/architecture.md → "Layers") ──────────────────────────────────────────

#: Target layer -> the layers it may import.  ``ports`` are the part of the application an adapter
#: may name: the stage ABCs of ``interfaces.py`` and ``application/ports.py``.
TARGET_ALLOWED: dict[str, frozenset[str]] = {
    "domain": frozenset(),
    "ports": frozenset({"domain", "application"}),
    "application": frozenset({"domain", "ports"}),
    "infrastructure": frozenset({"domain", "ports"}),
    "presentation": frozenset({"domain", "application"}),
    "composition root": frozenset(
        {"domain", "ports", "application", "infrastructure", "presentation"}
    ),
}

#: The modules that build the concrete classes, one per entry point, and the shared ones.
_TARGET_COMPOSITION = _COMPOSITION_MODULES | {
    "application/composition.py",
    "application/tool_composition.py",
}

#: Today's core and package modules by the target layer they belong to.  ``config.py`` saves the
#: settings itself; that part becomes the *SettingsStore* adapter.
_TARGET_OF_MODULE = {
    "exceptions": "domain",
    "messages": "domain",
    "__version__": "domain",
    "cache_keys": "domain",
    "config": "domain",
    "run_rules": "domain",
    "settings_schema": "domain",
    "interfaces": "ports",
    "atomic_file": "infrastructure",
    "cli": "presentation",
}
_TARGET_OF_FOLDER = {
    "domain": "domain",
    "application": "application",
    "infrastructure": "infrastructure",
    "texts": "presentation",
    "gui": "presentation",
}

#: Where today's code crosses the target layers: crossing -> the modules that still make it.  Each
#: set only shrinks.  ``application`` -> ``infrastructure`` is not here: it is counted name by name
#: in ``test_application_infrastructure_budget.py``.
CROSSINGS: dict[tuple[str, str], frozenset[str]] = {
    # Saving the settings: the SettingsStore adapter.
    ("domain", "infrastructure"): frozenset({"config.py"}),
    # Warnings and the step reports worded by the engines: Message keys (phase 4).
    ("application", "presentation"): frozenset(
        {
            "application/engines/_chunking.py",
            "application/engines/_content_review.py",
            "application/engines/_corrector.py",
            "application/engines/_proofread_text.py",
            "application/engines/_text_first.py",
        }
    ),
    # The run's modules build the engines across a layer until phase 3 moves them out of the
    # infrastructure: each of these is a module phase 3 takes out.
    ("infrastructure", "application"): frozenset(
        {
            "infrastructure/pipeline.py",
            "infrastructure/stage_builder.py",
            "infrastructure/workflow/correction_stage.py",
            "infrastructure/workflow/file_processor.py",
            "infrastructure/workflow/hidden_names.py",
            "infrastructure/workflow/reading_stage.py",
        }
    ),
    # Warnings and the run's lines worded by adapters: Message keys and run events.
    ("infrastructure", "presentation"): frozenset(
        {
            "infrastructure/anonymizer.py",
            "infrastructure/input_providers.py",
            "infrastructure/ollama_client.py",
            "infrastructure/onnx/store.py",
            "infrastructure/performance_probe.py",
            "infrastructure/pipeline.py",
            "infrastructure/ppocr/engine.py",
            "infrastructure/proofreading/langchain_port.py",
            "infrastructure/providers/_mistral_common.py",
            "infrastructure/reporting.py",
            "infrastructure/run_report.py",
            "infrastructure/stage_builder.py",
            "infrastructure/workflow/coordinator.py",
            "infrastructure/workflow/correction_stage.py",
            "infrastructure/workflow/file_processor.py",
            "infrastructure/workflow/output_writer.py",
            "infrastructure/workflow/reading_stage.py",
            "infrastructure/workflow/review_stage.py",
            "infrastructure/workflow/task_text_pass.py",
        }
    ),
    # The run's narrative through a ``Reporter``, and a preview value: run events, a domain value.
    ("presentation", "ports"): frozenset(
        {
            "gui/_preprocess_preview.py",
            "gui/_worker.py",
            "gui/compare/_job.py",
            "gui/compare/_window.py",
        }
    ),
    # Windows handed ``AppServices``: each gets only the APIs it uses.
    ("presentation", "composition root"): frozenset(
        {
            "cli.py",
            "gui/_addon_installer_dialog.py",
            "gui/_anonymizer_config_widget.py",
            "gui/_app_bootstrap.py",
            "gui/_check_controller.py",
            "gui/_compare_launcher.py",
            "gui/_config_panel.py",
            "gui/_errors.py",
            "gui/_export_controller.py",
            "gui/_flow_confirm.py",
            "gui/_hardware_profile_selector.py",
            "gui/_install_round.py",
            "gui/_main_window.py",
            "gui/_model_guidance.py",
            "gui/_ocr_config_selector.py",
            "gui/_ollama_status_line.py",
            "gui/_preprocess_preview.py",
            "gui/_privacy_view_controller.py",
            "gui/_pull_manager.py",
            "gui/_readiness_controller.py",
            "gui/_run_controller.py",
            "gui/_run_start.py",
            "gui/_settings_file.py",
            "gui/_settings_launcher.py",
            "gui/_setup_launcher.py",
            "gui/_worker.py",
            "gui/settings/_ai_service_section.py",
            "gui/settings/_computer_box.py",
            "gui/settings/_credentials.py",
            "gui/settings/_page.py",
            "gui/settings/_server_search_dialog.py",
            "gui/settings/_speed_panel.py",
            "gui/settings/addons/_detection.py",
            "gui/settings/addons/_name_detection_tab.py",
            "gui/settings/addons/_ollama_models_tab.py",
            "gui/settings/addons/_providers_tab.py",
            "gui/settings/addons/_reading_models_tab.py",
            "gui/setup/_context.py",
        }
    ),
}

#: Outside libraries the inner layers may import: pure, no I/O.
APPROVED_LIBRARIES: dict[str, frozenset[str]] = {
    "domain": frozenset({"markdown_it"}),
    "application": frozenset({"markdown_it", "pydantic", "rapidfuzz"}),
}

#: Where an inner layer still imports an unapproved library: module -> libraries.  Only shrinks.
UNAPPROVED_LIBRARIES: dict[str, frozenset[str]] = {}

#: Standard-library modules that reach outside the process (files, environment, processes,
#: network).  The inner layers leave them to adapters.
_IO_MODULES = frozenset(
    {
        "asyncio",
        "ctypes",
        "ftplib",
        "getpass",
        "glob",
        "http",
        "mmap",
        "multiprocessing",
        "os",
        "platform",
        "select",
        "selectors",
        "shutil",
        "signal",
        "socket",
        "socketserver",
        "sqlite3",
        "ssl",
        "subprocess",
        "tempfile",
        "urllib.request",
        "webbrowser",
    }
)

#: Calls that touch a file.  Builtin ``open`` counts; a method named ``open`` does not.
_FILE_CALLS = frozenset(
    {
        "exists",
        "glob",
        "is_dir",
        "is_file",
        "iterdir",
        "mkdir",
        "read_bytes",
        "read_text",
        "rglob",
        "rmdir",
        "rmtree",
        "stat",
        "touch",
        "unlink",
        "write_bytes",
        "write_text",
    }
)

#: Where an inner layer still reaches outside the process: module -> what it uses (an I/O module,
#: or ``files`` for file calls).  Each entry only shrinks.
REACHES_OUT: dict[str, frozenset[str]] = {
    "application/api_keys.py": frozenset({"os"}),
    "application/export.py": frozenset({"files"}),
    "application/run_checks.py": frozenset({"files"}),
    "application/setup_plan.py": frozenset({"files"}),
    "application/stored_results.py": frozenset({"files", "shutil"}),
    "config.py": frozenset({"files", "os", "shutil"}),
}


def _target_of(parts: list[str]) -> str:
    """Return the target layer of the module whose dotted path below the package is *parts*."""
    if any("/".join(parts[:depth]) + ".py" in _TARGET_COMPOSITION for depth in (1, 2)):
        return "composition root"
    if not parts:
        return "domain"
    if parts[:2] == ["application", "ports"]:
        return "ports"
    if parts[0] in _TARGET_OF_FOLDER:
        return _TARGET_OF_FOLDER[parts[0]]
    if parts[0] in _TARGET_OF_MODULE:
        return _TARGET_OF_MODULE[parts[0]]
    raise AssertionError(f"{parts[0]} is in no target layer: add it to _TARGET_OF_MODULE")


def _target_crossings() -> dict[tuple[str, str], set[str]]:
    """Return every crossing of the target layers today: crossing -> the modules that make it."""
    package = package_root()
    found: dict[tuple[str, str], set[str]] = {}
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package)
        layer = _target_of(_own_parts(relative))
        for target in _imported_modules(path, list(relative.parts[:-1])):
            other = _target_of(target)
            if other != layer and other not in TARGET_ALLOWED[layer]:
                found.setdefault((layer, other), set()).add(relative.as_posix())
    return found


def test_every_import_keeps_to_the_target_layers_or_is_a_listed_crossing() -> None:
    """
    Given  the target layers of docs/architecture.md and the module each part of today's package
           belongs to
    When   every import of every module is read
    Then   it keeps to the target table, or its module is listed under its crossing; a listed
           module that no longer crosses is taken off the list, so the list only shrinks
    """
    found = _target_crossings()
    found.pop(("application", "infrastructure"), None)
    _assert_only_shrinks(found, CROSSINGS, "CROSSINGS")


def _outside_imports(path: Path) -> set[str]:
    """Return the dotted names *path* imports from outside the package, inside functions too."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            found |= {node.module, *(f"{node.module}.{alias.name}" for alias in node.names)}
    return {name for name in found if name.split(".")[0] != _PACKAGE}


def _inner_modules() -> list[tuple[str, str, Path]]:
    """Return ``(layer, relative path, path)`` for every module of the domain and the application."""
    package = package_root()
    found = []
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package)
        layer = _target_of(_own_parts(relative))
        layer = "application" if layer == "ports" else layer
        if layer in APPROVED_LIBRARIES:
            found.append((layer, relative.as_posix(), path))
    return found


def test_the_inner_layers_use_the_standard_library_and_approved_libraries_only() -> None:
    """
    Given  the modules of the target domain and application layers
    When   the outside libraries they import are read
    Then   each is in the standard library, approved for its layer, or listed for its module in
           ``UNAPPROVED_LIBRARIES``; a listed library that is gone is taken off the list
    """
    found: dict[str, set[str]] = {}
    for layer, relative, path in _inner_modules():
        unapproved = {
            name.split(".")[0]
            for name in _outside_imports(path)
            if name.split(".")[0] not in sys.stdlib_module_names
            and name.split(".")[0] not in APPROVED_LIBRARIES[layer]
        }
        if unapproved:
            found[relative] = unapproved
    _assert_only_shrinks(found, UNAPPROVED_LIBRARIES, "UNAPPROVED_LIBRARIES")


def _assert_only_shrinks[K](
    found: dict[K, set[str]], listed: dict[K, frozenset[str]], table: str
) -> None:
    """Fail on what *found* has beyond *listed*, and on what *listed* names that is gone."""
    new = {key: sorted(found[key] - listed.get(key, frozenset())) for key in found}
    gone = {key: sorted(listed[key] - found.get(key, set())) for key in listed}
    new = {key: value for key, value in new.items() if value}
    gone = {key: value for key, value in gone.items() if value}
    assert not new, f"not in {table} (go through a port or an API instead): {new}"
    assert not gone, f"gone, take it off {table}: {gone}"


def _reaches_out(path: Path) -> set[str]:
    """Return the I/O modules *path* imports, and ``files`` when it calls a file operation."""
    names = _outside_imports(path)
    found = {
        module
        for module in _IO_MODULES
        for name in names
        if name == module or name.startswith(f"{module}.")
    }
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if (isinstance(function, ast.Attribute) and function.attr in _FILE_CALLS) or (
            isinstance(function, ast.Name) and function.id == "open"
        ):
            found.add("files")
    return found


def test_the_inner_layers_reach_outside_the_process_only_where_listed() -> None:
    """
    Given  the modules of the target domain and application layers
    When   their imports of I/O modules and their file calls are read
    Then   each module reaches only as far as ``REACHES_OUT`` lists for it, and a listed reach that
           is gone is taken off the list
    """
    found = {
        relative: reach for _, relative, path in _inner_modules() if (reach := _reaches_out(path))
    }
    _assert_only_shrinks(found, REACHES_OUT, "REACHES_OUT")


# ── The evaluation tools ────────────────────────────────────────────────────────────────────────

#: The row of ``docs/architecture.md`` → "Layers" the tools belong to: they run the app's Engine and
#: AI-resources APIs and read domain values.  Their own modules are theirs.
_TOOLS_LAYERS = frozenset({"domain", "application", "ports"})

#: The one root the tools may name: it wires the engines and the adapters a measured run asks, the
#: way an entry point names its composition.  Naming it crosses no layer, so it is not a crossing.
TOOL_ROOTS: frozenset[str] = frozenset({"application.tool_composition"})

#: The app modules each tool still imports besides those: tool module -> the modules it names.  Only
#: shrinks; the tools take the APIs they use, and this is empty once they do.
TOOL_CROSSINGS: dict[str, frozenset[str]] = {
    "tools/dev/ocr_page_tokens.py": frozenset(
        {
            "infrastructure.ocr_processor",
            "infrastructure.ollama_client",
            "infrastructure.ollama_request",
            "infrastructure.onnx",
            "infrastructure.performance_probe",
            "infrastructure.preprocessing",
        }
    ),
    "tools/dev/page_lines.py": frozenset(
        {
            "infrastructure.onnx",
            "infrastructure.ppocr",
            "infrastructure.preprocessing",
            "texts.install",
        }
    ),
    "tools/evaluate.py": frozenset({"infrastructure.ollama_client"}),
    "tools/evaluation/checks/model_fit.py": frozenset({"infrastructure.ollama_request"}),
    "tools/evaluation/checks/smoke.py": frozenset({"infrastructure.ollama_request"}),
    "tools/evaluation/core/performance.py": frozenset({"infrastructure.ollama_request"}),
    "tools/evaluation/run/app_corrector.py": frozenset(
        {"infrastructure.ollama_client", "infrastructure.proofreading"}
    ),
    "tools/evaluation/run/measure.py": frozenset(
        {"infrastructure.ollama_client", "infrastructure.ollama_request"}
    ),
    "tools/evaluation/run/one_request/correction.py": frozenset(
        {
            "infrastructure.ocr_formats",
            "infrastructure.ollama_client",
            "infrastructure.proofreading",
        }
    ),
    "tools/evaluation/run/one_request/correction_schema.py": frozenset(
        {"infrastructure.ocr_formats"}
    ),
    "tools/evaluation/run/ports.py": frozenset(
        {"infrastructure.ollama_client", "infrastructure.ollama_request"}
    ),
    "tools/evaluation/run/protocol.py": frozenset(
        {"infrastructure.ollama_client", "infrastructure.ollama_request"}
    ),
    "tools/evaluation/run/replay.py": frozenset({"infrastructure.ollama_client"}),
    "tools/ocr_eval/cli.py": frozenset({"infrastructure.ollama_client", "infrastructure.onnx"}),
    "tools/ocr_eval/engine.py": frozenset(
        {
            "infrastructure.ocr_processor",
            "infrastructure.ollama_client",
            "infrastructure.onnx",
            "infrastructure.performance_probe",
            "infrastructure.ppocr",
        }
    ),
    "tools/ocr_eval/metrics.py": frozenset({"infrastructure.ocr_formats"}),
    "tools/ocr_eval/pages.py": frozenset({"infrastructure.input_providers"}),
    "tools/ocr_eval/prepare.py": frozenset({"infrastructure.onnx", "infrastructure.preprocessing"}),
    "tools/ocr_eval/runner.py": frozenset(
        {"infrastructure.ollama_client", "infrastructure.onnx", "infrastructure.preprocessing"}
    ),
    "tools/verify_model_catalog.py": frozenset({"infrastructure.ollama_client"}),
}

#: The folders of the build and licence tools: docs/architecture.md → "Layers", the build tools' row.
BUILD_TOOL_FOLDERS = ("tools/build/", "tools/licenses/")

#: The adapter names a build or licence tool imports, and why: it runs in the build, not in the app,
#: so there is no service to ask, and a file the app ships is written or read through the adapter
#: the app reads it with, so the two cannot part.  A list the app declares is a domain value, not
#: an adapter's.  An entry whose import is gone is taken off.
BUILD_TOOL_ADAPTERS: dict[str, dict[str, str]] = {
    "tools/build/fetch_models.py": {
        "infrastructure.onnx.store.ModelStore": (
            "it fills the model folder the app reads its bundled models from and downloads into"
        ),
    },
}

#: The private names the tools still import from the app: tool module -> ``module.name``.  Only
#: shrinks; a name the app keeps to itself is not a tool's to import.
TOOL_PRIVATE_IMPORTS: dict[str, frozenset[str]] = {}

#: The names a tool passes on instead of defining: tool module -> the finding.  Empty, and it stays
#: empty: a tool that publishes a name imports it from the module that defines it.
TOOL_RE_EXPORTS: dict[str, frozenset[str]] = {}

#: The module-level ``NAME = other`` left where ``other`` is a name the module imported: module ->
#: the aliases.  Only shrinks; an alias is a second home, and the reader is pointed at the first.
ALIASES: dict[str, frozenset[str]] = {
    "teachers_teammate/infrastructure/docx_builder.py": frozenset({"_BODY_PT = BODY_PT"}),
    "teachers_teammate/texts/report.py": frozenset({"TITLE = NAME"}),
    "tools/evaluation/core/labels.py": frozenset({"CATEGORIES = CHANGE_CATEGORIES"}),
    "tools/evaluation/run/one_request/correction_schema.py": frozenset(
        {"CONTRACT_VERSION = ANSWER_FORMAT_VERSION"}
    ),
    "tools/evaluation/run/protocol.py": frozenset(
        {"NUM_CTX = BASE_NUM_CTX", "SETUPS = RUNNABLE_SETUPS"}
    ),
}


def _tool_modules() -> list[tuple[str, Path]]:
    """Return ``(path from the root, path)`` for every module of the tools."""
    root = tools_root()
    return [
        (f"tools/{path.relative_to(root).as_posix()}", path) for path in sorted(root.rglob("*.py"))
    ]


def _app_modules() -> list[tuple[str, Path]]:
    """Return ``(path from the root, path)`` for every module of the package and of the tools."""
    root = repo_root()
    package = [
        (path.relative_to(root).as_posix(), path)
        for path in sorted((root / _PACKAGE).rglob("*.py"))
    ]
    return [*package, *_tool_modules()]


def _app_imported(path: Path) -> list[tuple[str, ast.alias]]:
    """Return ``(module, alias)`` for every absolute import the app package has in *path*.

    A tool's imports of its own package are relative, so they name no app module and are not here.
    """
    found: list[tuple[str, ast.alias]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found += [("", alias) for alias in node.names if alias.name.split(".")[0] == _PACKAGE]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            if node.module.split(".")[0] == _PACKAGE:
                found += [(node.module, alias) for alias in node.names]
    return found


def _crossings_of(path: Path, stated: Container[str] = ()) -> set[str]:
    """Return the app modules *path* imports that the tools' row may not name.

    A name in *stated* (``module.name`` below the package) is no crossing.
    """
    found: set[str] = set()
    for module, alias in _app_imported(path):
        name = f"{module}.{alias.name}" if module else alias.name
        target = name.split(".")[1:]
        if ".".join(target[:2]) in TOOL_ROOTS or ".".join(target) in stated:
            continue
        if target and _target_of(target) not in _TOOLS_LAYERS:
            found.add(".".join(target[:2]))
    return found


def _tool_crossings() -> dict[str, set[str]]:
    """Return the app modules each tool imports that the tools' row may not name.

    What a build or licence tool reads through the adapter it states a reason for is not a
    crossing: that list is :data:`BUILD_TOOL_ADAPTERS`.
    """
    found: dict[str, set[str]] = {}
    for relative, path in _tool_modules():
        crossing = _crossings_of(path, BUILD_TOOL_ADAPTERS.get(relative, {}))
        if crossing:
            found[relative] = crossing
    return found


def test_the_tools_reach_the_apps_apis_only_or_are_listed_crossings() -> None:
    """
    Given  the evaluation tools and the row of the target layers they belong to
    When   every app module they import is read
    Then   each one is a domain value or an application API, or the tool is listed under its
           crossing; a listed crossing that is gone is taken off the list
    """
    _assert_only_shrinks(_tool_crossings(), TOOL_CROSSINGS, "TOOL_CROSSINGS")


def _beyond_the_domain(path: Path) -> set[str]:
    """Return every ``module.name`` below the package that *path* imports and is no domain value."""
    found: set[str] = set()
    for module, alias in _app_imported(path):
        name = f"{module}.{alias.name}" if module else alias.name
        target = name.split(".")[1:]
        if target and _target_of(target) != "domain":
            found.add(".".join(target))
    return found


def test_a_build_tool_reads_only_the_adapters_it_states_a_reason_for() -> None:
    """
    Given  the build and licence tools, and the adapters each one states a reason for
    When   every app module of those tools is read
    Then   each listed tool exists and is a build or licence tool, each tool reaches nothing but
           domain values and its stated adapters, each with a reason, and no adapter is stated
           that it no longer reads
    """
    paths = dict(_tool_modules())
    gone = sorted(set(BUILD_TOOL_ADAPTERS) - set(paths))
    assert not gone, f"gone, take it off BUILD_TOOL_ADAPTERS: {gone}"
    other = sorted(key for key in BUILD_TOOL_ADAPTERS if not key.startswith(BUILD_TOOL_FOLDERS))
    assert not other, f"not a build or licence tool, take it off BUILD_TOOL_ADAPTERS: {other}"
    found = {
        relative: reached
        for relative, path in paths.items()
        if relative.startswith(BUILD_TOOL_FOLDERS) and (reached := _beyond_the_domain(path))
    }
    stated = {relative: set(adapters) for relative, adapters in BUILD_TOOL_ADAPTERS.items()}

    assert found == stated, f"A build tool reaches what it does not state: {found}"
    silent = [
        f"  {relative}: {module}"
        for relative, adapters in BUILD_TOOL_ADAPTERS.items()
        for module, reason in adapters.items()
        if len(reason.split()) < 4
    ]
    assert not silent, "Say why the tool reads that adapter:\n" + "\n".join(silent)


def _private_imports(path: Path) -> set[str]:
    """Return ``module.name`` for every private name *path* imports from the package."""
    return {
        f"{module}.{alias.name}"
        for module, alias in _app_imported(path)
        if module and alias.name.startswith("_") and not alias.name.startswith("__")
    }


def test_no_tool_imports_a_private_name_of_the_app() -> None:
    """
    Given  every module of the tools
    When   the names it imports from the app that start with an underscore are read
    Then   the list is empty: a private name is the app's own, and a tool calls the API it stands
           behind
    """
    found = {
        relative: names for relative, path in _tool_modules() if (names := _private_imports(path))
    }
    _assert_only_shrinks(found, TOOL_PRIVATE_IMPORTS, "TOOL_PRIVATE_IMPORTS")


def _aliases(path: Path) -> set[str]:
    """Return ``NAME = other`` for every module-level alias of a name *path* imported."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    found: set[str] = set()
    for node in tree.body:
        if not isinstance(node, ast.Assign | ast.AnnAssign):
            continue
        value = node.value
        if not isinstance(value, ast.Name) or value.id not in imported:
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        found |= {f"{target.id} = {value.id}" for target in targets if isinstance(target, ast.Name)}
    return found


def test_the_rule_recognises_an_alias_of_an_imported_name(tmp_path: Path) -> None:
    """
    Given  a module that assigns an imported name to a second one, with and without an annotation
    When   the module-level aliases are read
    Then   both are seen, and the name the module defines itself is not
    """
    module = tmp_path / "aliased.py"
    module.write_text(
        "from teachers_teammate.domain.stages import Stage\n"
        "STEPS = Stage\n"
        "STEPS_TOO: type[Stage] = Stage\n"
        "OWN = 1\n",
        encoding="utf-8",
    )

    assert _aliases(module) == {"STEPS = Stage", "STEPS_TOO = Stage"}


def test_a_module_level_alias_of_an_imported_name_is_a_second_home() -> None:
    """
    Given  every module of the package and of the tools
    When   a module-level ``NAME = other`` is read where ``other`` is a name the module imported
    Then   only the aliases ``ALIASES`` lists are left, so a name points at the module that defines
           it; the list only shrinks
    """
    found = {relative: names for relative, path in _app_modules() if (names := _aliases(path))}
    _assert_only_shrinks(found, ALIASES, "ALIASES")


def test_the_tools_pass_no_name_on() -> None:
    """
    Given  every module of the tools
    When   the two ways of passing a name on are read: ``from the app import Name as Name``, and a
           name of ``__all__`` that the module imported from the app
    Then   a tool publishes what it defines, and ``TOOL_RE_EXPORTS`` lists what is left
    """
    found: dict[str, set[str]] = {}
    for relative, path in _tool_modules():
        imports = _app_imported(path)
        imported = {alias.asname or alias.name: module for module, alias in imports}
        exported = _exported(path)
        found[relative] = {
            f"{alias.name} from {module}"
            for module, alias in imports
            if module and alias.asname == alias.name
        }
        found[relative] |= {
            f"{name} in __all__, from {imported[name]}" for name in exported if name in imported
        }
    found = {relative: names for relative, names in found.items() if names}
    _assert_only_shrinks(found, TOOL_RE_EXPORTS, "TOOL_RE_EXPORTS")
