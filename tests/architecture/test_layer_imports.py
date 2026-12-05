"""The package's import direction: the layers of ``docs/architecture.md`` → "Layers".

Two frames, and they answer two questions.  The libraries of ``teachers_teammate/BUILD`` and their
``deps`` are the build as it is: a module imports only from its own library and the ones its library
depends on, so a test that lists only its layer finds everything it imports.  ``ALLOWED`` is the
frame of ``docs/architecture.md`` → "Layers": the layers and what each may import.

Where the code still crosses the target frame, ``CROSSINGS`` names the module, and it only shrinks.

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

#: The modules that build the concrete classes and hand them to the adapters.  They may import
#: ``infrastructure``; every other adapter module may not.
COMPOSITION_MODULES: frozenset[str] = frozenset(
    {
        "__main__.py",
        "composition.py",
        "cli_composition.py",
        "frozen_entry.py",
        "frozen_modes.py",
        "gui/__main__.py",
        "gui/composition.py",
        "tool_composition.py",
        "tool_files.py",
    }
)

_PACKAGE = "teachers_teammate"
_PKG_MODULES = {"exceptions", "__version__", "messages"}
"""The package root's own modules (``_PKG_SRCS`` in ``teachers_teammate/BUILD``)."""
_CORE_MODULES = {
    "atomic_file",
    "cache_keys",
    "config",
    "run_rules",
    "settings_schema",
}
_CLI_MODULES = {"cli", "cli_composition", "__main__"}
#: Roots in the package folder that ``composition_lib`` builds with ``composition.py``.
_COMPOSITION_ROOTS = {"composition", "tool_composition", "tool_files"}


def _own_parts(relative: Path) -> list[str]:
    """Return the dotted path of the module at *relative*, ``[]`` for the package itself."""
    if relative.name == "__init__.py" and len(relative.parts) == 1:
        return []
    return list(relative.with_suffix("").parts)


#: The application's own libraries, below its folder: the parts name the layer.
_APPLICATION_LIBRARIES = {
    ("application", "ai_resources"): "ai_resources",
    ("application", "documents"): "documents",
    ("application", "ports"): "ports",
    ("application", "engines"): "engines",
    ("application", "run"): "run",
}


def _layer_of(parts: list[str], package: Path) -> str:
    """Return the layer of the module whose dotted path below the package is *parts*."""
    if not parts or parts[0] in _PKG_MODULES:
        return "pkg"
    first = parts[0]
    # The ports, the text engines and the run are libraries of the application's own folder.
    library = _APPLICATION_LIBRARIES.get((first, parts[1] if len(parts) > 1 else ""))
    if library is not None:
        return library
    # The composition root's modules, outside the layers they wire.
    if parts and parts[0] in _COMPOSITION_ROOTS:
        return "composition"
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


# ── The build's libraries (teachers_teammate/BUILD) ──────────────────────────────────────────────


def _layer_of_library(name: str) -> str:
    """Return the layer ``_layer_of`` names for the library *name* of the package's BUILD."""
    layer = name.removesuffix("_lib")
    return "gui" if layer == "gui_layer" else layer


def _library_deps(build: Path) -> dict[str, frozenset[str]]:
    """Return layer -> every layer its library depends on, directly or through another, in *build*.

    Only the libraries with sources of their own count; the lint-only mirrors (tagged) and the
    gathering libraries without ``srcs`` are not layers.
    """
    direct: dict[str, set[str]] = {}
    for node in ast.walk(ast.parse(build.read_text(encoding="utf-8"))):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "py_library"):
            continue
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        name = keywords["name"]
        if "srcs" not in keywords or "tags" in keywords or not isinstance(name, ast.Constant):
            continue
        library = str(name.value)
        deps = keywords.get("deps")
        labels = [
            str(element.value)
            for element in (deps.elts if isinstance(deps, ast.List) else [])
            if isinstance(element, ast.Constant)
        ]
        direct[_layer_of_library(library)] = {
            _layer_of_library(label[1:]) for label in labels if label.startswith(":")
        }
    closure: dict[str, frozenset[str]] = {}
    for layer, below in direct.items():
        seen: set[str] = set()
        todo = list(below)
        while todo:
            other = todo.pop()
            if other not in seen:
                seen.add(other)
                todo += direct.get(other, set())
        closure[layer] = frozenset(seen)
    return closure


def test_every_import_stays_inside_its_librarys_deps() -> None:
    """
    Given  the libraries ``teachers_teammate/BUILD`` builds for the package and their ``deps``
    When   every import of every module (also the ones inside functions) is read
    Then   each stays in its own library or in one the library depends on, so a test that lists
           only its layer finds everything it imports
    """
    package = package_root()
    deps = _library_deps(package / "BUILD")
    violations: list[str] = []
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package)
        layer = _layer_of(_own_parts(relative), package)
        allowed = deps[layer]
        for target in _imported_modules(path, list(relative.parts[:-1])):
            other = _layer_of(target, package)
            if other != layer and other not in allowed:
                violations.append(f"{relative} ({layer}) imports {'.'.join(target)} ({other})")
    assert not violations, "\n".join(violations)


def test_the_build_is_read_with_its_indirect_deps(tmp_path: Path) -> None:
    """
    Given  a ``BUILD`` with two libraries in a chain, a gathering library and a lint-only mirror
    When   the libraries' deps are read
    Then   the top library reaches the bottom one through the middle, and neither the gathering
           library nor the mirror is a layer
    """
    build = tmp_path / "BUILD"
    build.write_text(
        'py_library(name = "pkg_lib", srcs = _PKG_SRCS)\n'
        'py_library(name = "domain_lib", srcs = _DOMAIN_SRCS, deps = [":pkg_lib"])\n'
        'py_library(name = "gui_layer_lib", srcs = _GUI_SRCS, deps = [":domain_lib", "@x//y"])\n'
        'py_library(name = "ocr_lib", deps = [":gui_layer_lib"])\n'
        'py_library(name = "ocr_lib_typed", srcs = _OCR_SRCS, tags = ["manual"], deps = [])\n',
        encoding="utf-8",
    )

    assert _library_deps(build) == {
        "pkg": frozenset(),
        "domain": frozenset({"pkg"}),
        "gui": frozenset({"domain", "pkg"}),
    }


# ── The target layers (docs/architecture.md → "Layers") ──────────────────────────────────────────

#: Layer -> the layers it may import.  ``ports`` are the part of the application an adapter may
#: name: the stage ABCs of ``application/ports.py``; a composition root wires them all.  Where the
#: code still crosses this table, the module list below names it.
ALLOWED: dict[str, frozenset[str]] = {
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
_TARGET_COMPOSITION = COMPOSITION_MODULES | {"composition.py"}

#: Today's core and package modules by the target layer they belong to.
_TARGET_OF_MODULE = {
    "exceptions": "domain",
    "messages": "domain",
    "__version__": "domain",
    "cache_keys": "domain",
    "config": "domain",
    "run_rules": "domain",
    "settings_schema": "domain",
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
#: set only shrinks.
CROSSINGS: dict[tuple[str, str], frozenset[str]] = {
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

#: Path calls that ask the file system or the process where a path is.  The domain makes none.
_PATH_LOOKUPS = frozenset({"absolute", "cwd", "expanduser", "home", "resolve"})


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
            if other != layer and other not in ALLOWED[layer]:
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
    Then   each is in the standard library or approved for its layer: an inner layer picks a
           library nobody approved for it, and no module is exempt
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

    assert not found, f"a library is approved per layer in APPROVED_LIBRARIES: {found}"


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


def test_the_inner_layers_do_not_reach_outside_the_process() -> None:
    """
    Given  the modules of the target domain and application layers
    When   their imports of I/O modules and their file calls are read
    Then   none imports one or calls a file operation: an adapter does that
    """
    found = {
        relative: reach for _, relative, path in _inner_modules() if (reach := _reaches_out(path))
    }
    assert found == {}, "the domain and the application leave files and processes to adapters"


def test_the_domain_does_not_look_a_path_up() -> None:
    """
    Given  the modules of the target domain layer
    When   the calls they make are read
    Then   none asks where a path is: a caller outside the domain passes the answer in
    """
    found = {
        relative: calls
        for layer, relative, path in _inner_modules()
        if layer == "domain"
        and (
            calls := sorted(
                node.func.attr
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in _PATH_LOOKUPS
            )
        )
    }
    assert not found, f"pass the resolved path into the domain: {found}"


# ── The evaluation tools ────────────────────────────────────────────────────────────────────────

#: The row of ``docs/architecture.md`` → "Layers" the tools belong to: they run the app's Engine and
#: AI-resources APIs and read domain values.  Their own modules are theirs.
_TOOLS_LAYERS = frozenset({"domain", "application", "ports"})

#: The tools' composition roots, which they name as an entry point names its own: no crossing.
TOOL_ROOTS: frozenset[str] = frozenset({"tool_composition", "tool_files"})

#: The app modules each tool still imports besides those, and why: tool module -> {module: reason}.
#: Only shrinks; the tools take the APIs they use, and this is empty once they do.
TOOL_CROSSINGS: dict[str, dict[str, str]] = {
    # A reading measured on a page prepared exactly as a run prepares it.
    "tools/dev/ocr_page_tokens.py": {
        "infrastructure.preprocessing": "the page is prepared with the app's own steps",
    },
    # The written lines against the rows the reader found on the page.
    "tools/dev/page_lines.py": {
        "infrastructure.ppocr": "the reader's own rows are what the lines are compared with",
        "infrastructure.preprocessing": "the page is prepared as a run prepares it",
        "texts.install": "the reader models it reads are the app's own list",
    },
    # Every measurement through the app's reading path, so a figure is the app's.
    "tools/ocr_eval/engine.py": {
        "infrastructure.ppocr": "the detector's settings are the app's, and the tool varies them",
    },
    "tools/ocr_eval/pages.py": {
        "infrastructure.input_providers": "a PDF's pages are counted as the app counts them",
    },
    "tools/ocr_eval/prepare.py": {
        "infrastructure.preprocessing": "a preset is the app's own steps, in the app's own order",
    },
    "tools/ocr_eval/runner.py": {
        "infrastructure.preprocessing": (
            "it asks which page steps this computer can run, as a run asks"
        ),
    },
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
        if (target and target[0] in TOOL_ROOTS) or ".".join(target) in stated:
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
    When   every app module they import is read, and the reason each listed crossing states
    Then   each one is a domain value or an application API, or the tool is listed under its
           crossing with a reason; a listed crossing that is gone is taken off the list
    """
    silent = sorted(
        f"{tool}: {module}"
        for tool, modules in TOOL_CROSSINGS.items()
        for module, reason in modules.items()
        if not reason.strip()
    )
    assert not silent, f"every listed crossing says why: {silent}"

    _assert_only_shrinks(
        _tool_crossings(),
        {tool: frozenset(modules) for tool, modules in TOOL_CROSSINGS.items()},
        "TOOL_CROSSINGS",
    )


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
    Then   there is none: a private name is the app's own, and a tool calls the API it stands
           behind
    """
    found = {
        relative: names for relative, path in _tool_modules() if (names := _private_imports(path))
    }

    assert not found, f"call the API the private name stands behind: {found}"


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
    Then   there is none: a name points at the module that defines it, and a reader who follows it
           finds the one home
    """
    found = {relative: names for relative, path in _app_modules() if (names := _aliases(path))}

    assert not found, (
        "import the name where it is defined and spell it there: a second name is a second home\n"
        + "\n".join(f"  {relative}: {sorted(names)}" for relative, names in found.items())
    )


def test_the_tools_pass_no_name_on() -> None:
    """
    Given  every module of the tools
    When   the two ways of passing a name on are read: ``from the app import Name as Name``, and a
           name of ``__all__`` that the module imported from the app
    Then   there is none: a tool publishes what it defines, and a name it hands on is imported by
           the caller from the module that defines it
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

    assert not found, f"import the name where it is defined, do not pass it on: {found}"
