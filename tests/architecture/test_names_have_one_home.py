"""A stage word and the Ollama address are spelled in one module each.

``domain/stages.py`` writes the stage words (``Stage.OCR`` is the ``"ocr"`` a stored file
carries), and ``domain/ollama_discovery.py`` writes the address the app looks at first.  A literal
elsewhere means a name with a second home: a typo cannot be caught, and a changed name silently
reaches only the paths that read the constant.  A name is read from the module that defines it,
never from one that merely imported it.  A plug-in's id, the Ollama provider's included, is
``test_plugin_id_branches``'s to hold.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from tests._repo import package_root

from ._strings import strings

#: The words :class:`~teachers_teammate.domain.stages.Stage` spells.
_STAGE_WORDS = frozenset({"ocr", "correction", "evaluation"})
_STAGE_HOME = "domain/stages.py"

#: The stage words still spelled elsewhere, per module: they name something that is not a
#: :class:`Stage` — a ``ModelCategory``, a settings-key prefix, an English word, a stored key.
_STAGE_WORDS_LEFT: dict[str, int] = {
    "application/documents/_check_items.py": 1,  # ItemKind.CORRECTION, a file's word
    "application/data_flow.py": 1,  # the settings-key prefix of the step
    "application/ai_resources/_advice.py": 1,
    "application/ai_resources/_setup.py": 1,
    "application/ai_resources/_speed.py": 4,
    "cli.py": 2,  # the argument groups a teacher sees as "--correction", "--evaluation"
    "domain/model_catalog.py": 7,  # ModelCategory, the catalog's own use of it
    "domain/model_fit.py": 2,  # ModelCategory, the recommendations and detected uses
    "domain/performance_estimate.py": 4,
    "exceptions.py": 1,  # OCRError's stage: the pkg layer cannot import domain
    "gui/_ocr_config_selector.py": 1,
    "gui/settings/_page.py": 1,  # FOCUS_OCR, a deep link
    "gui/settings/addons/_ollama_models_tab.py": 7,
    "texts/models.py": 3,  # ModelCategory, and the word "ocr" in a model's abilities
    "texts/check.py": 1,  # "1 correction", the count on a panel's tab
    "texts/report.py": 1,  # "1 minor correction"
}

#: The port the address in ``domain/ollama_discovery.py`` names.
_ADDRESS_MARKER = "11434"
_ADDRESS_HOME = "domain/ollama_discovery.py"

#: The key of the saved Ollama address in the settings dict.
_ADDRESS_KEY = "ollama_url"

#: How often a window or the command line asks a provider's kind (``is_self_hosted``) or names
#: the Ollama provider (``OLLAMA_PROVIDER``), per module.  Asking the declaration is right in the
#: rules of the inner layers; in the presentation it is a decision the owning service should
#: make (which address a list needs, which server a step waits for).  The counts only shrink.
_SELF_HOSTED_NAMES = frozenset({"is_self_hosted", "OLLAMA_PROVIDER"})
_SELF_HOSTED_REFERENCES_LEFT: dict[str, int] = {
    "cli.py": 2,
    "gui/_ocr_config_selector.py": 1,
    "gui/_run_session.py": 1,
    "gui/_setup_launcher.py": 2,
    "gui/settings/_ai_service_section.py": 9,
    "gui/setup/_pages.py": 4,
}


def _modules() -> list[tuple[str, Path]]:
    """Return ``(module, path)`` for every module of the package."""
    package = package_root()
    return [(path.relative_to(package).as_posix(), path) for path in sorted(package.rglob("*.py"))]


def _self_hosted_references(path: Path) -> int:
    """Return how often *path* reads ``is_self_hosted`` or ``OLLAMA_PROVIDER`` (imports aside)."""
    return sum(
        1
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if (isinstance(node, ast.Name) and node.id in _SELF_HOSTED_NAMES)
        or (isinstance(node, ast.Attribute) and node.attr in _SELF_HOSTED_NAMES)
    )


def _defined_names(path: Path) -> set[str]:
    """Return the names *path* defines at module level: its functions, classes and constants."""
    names: set[str] = set()

    def collect(target: ast.expr) -> None:
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                collect(element)

    def walk(body: list[ast.stmt]) -> None:
        for statement in body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(statement.name)
            elif isinstance(statement, ast.Assign):
                for target in statement.targets:
                    collect(target)
            elif isinstance(statement, ast.AnnAssign):
                collect(statement.target)
            elif isinstance(statement, ast.TypeAlias):
                collect(statement.name)
            elif isinstance(statement, (ast.If, ast.Try, ast.With)):
                walk(statement.body)
                walk(getattr(statement, "orelse", []))
                walk(getattr(statement, "finalbody", []))
                for handler in getattr(statement, "handlers", []):
                    walk(handler.body)

    walk(ast.parse(path.read_text(encoding="utf-8")).body)
    return names


def _named_module(importer: Path, module: str) -> Path | None:
    """Return the module a ``from .<module>`` in *importer* names, or ``None`` for a package.

    A package is its own surface: its ``__init__.py`` gathers what its submodules define, which
    is not a second home for them.
    """
    file = (importer.parent / Path(*module.split("."))).with_suffix(".py")
    return file if file.exists() else None


def test_a_stage_word_is_spelled_in_domain_stages_only() -> None:
    """
    Given  every module of the package
    When   the string constants that spell a stage word are counted per module
    Then   each module spells exactly as many as pinned, so a freed slot is not reused
    """
    counted = {
        module: sum(1 for value in strings(path) if value in _STAGE_WORDS)
        for module, path in _modules()
        if module != _STAGE_HOME
    }
    off = {
        module: (counted.get(module, 0), pinned)
        for module in counted.keys() | _STAGE_WORDS_LEFT.keys()
        if (pinned := _STAGE_WORDS_LEFT.get(module, 0)) != counted.get(module, 0)
    }
    assert off == {}, f"spell Stage.* instead, or fix the pin (`module: (now, pinned)`): {off}"


def test_the_ollama_address_is_spelled_in_domain_ollama_discovery_only() -> None:
    """
    Given  every module of the package
    When   the string constants that name the Ollama port are looked for
    Then   only domain/ollama_discovery.py has one, so a run cannot fall back to localhost
    """
    spelled = {
        module: value
        for module, path in _modules()
        if module != _ADDRESS_HOME
        for value in strings(path)
        if _ADDRESS_MARKER in value
    }
    assert spelled == {}, f"use DEFAULT_SERVER_URL instead: {spelled}"


def test_the_presentation_leaves_the_provider_kind_to_the_services() -> None:
    """
    Given  every module of the windows and the command line
    When   the references to ``is_self_hosted`` and ``OLLAMA_PROVIDER`` are counted per module
    Then   each makes exactly as many as pinned, so no window takes on another such decision
    """
    counted = {
        module: references
        for module, path in _modules()
        if (module.startswith("gui/") or module == "cli.py")
        and (references := _self_hosted_references(path))
    }
    off = {
        module: (counted.get(module, 0), pinned)
        for module in counted.keys() | _SELF_HOSTED_REFERENCES_LEFT.keys()
        if (pinned := _SELF_HOSTED_REFERENCES_LEFT.get(module, 0)) != counted.get(module, 0)
    }
    assert off == {}, (
        f"let the providers service decide, or fix the pin (`module: (now, pinned)`): {off}"
    )


def _reads_saved_address(node: ast.AST) -> bool:
    """Return whether *node* reads the saved Ollama address out of a mapping."""
    return any(
        isinstance(sub, ast.Subscript)
        and isinstance(sub.slice, ast.Constant)
        and sub.slice.value == _ADDRESS_KEY
        for sub in ast.walk(node)
    )


def _defaulted_parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Return the names of the parameters of *node* that carry a default."""
    positional = [*node.args.posonlyargs, *node.args.args]
    keyword = [
        arg
        for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True)
        if default is not None
    ]
    carrying = positional[len(positional) - len(node.args.defaults) :]
    return {arg.arg for arg in (*carrying, *keyword)}


def test_a_saved_ollama_address_is_never_a_fallback_behind_an_or() -> None:
    """
    Given  every module of the package
    When   an ``or`` that reads the saved Ollama address is looked for
    Then   there is none, so a blank address is normalised instead of silently replaced
    """
    found = {
        f"{module}:{node.lineno}"
        for module, path in _modules()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.BoolOp)
        and isinstance(node.op, ast.Or)
        and any(_reads_saved_address(operand) for operand in node.values)
    }
    assert found == set(), f"normalize_ollama_url() instead of a default: {sorted(found)}"


def test_the_ollama_provider_asks_for_its_address() -> None:
    """
    Given  every provider module
    When   the parameters that carry a default are read
    Then   none names ``base_url``: the address comes from the caller that owns it
    """
    providers = package_root() / "infrastructure" / "providers"
    defaulted = {
        f"{path.name}:{node.lineno}"
        for path in sorted(providers.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and "base_url" in _defaulted_parameters(node)
    }
    assert defaulted == set(), f"take base_url as a required argument: {sorted(defaulted)}"


def test_a_relative_import_names_a_module_that_defines_the_name() -> None:
    """
    Given  every module of the package that is not a package's own surface
    When   each ``from .x import name`` is resolved to the module it names
    Then   *name* is defined there, so an import never reaches through a re-export
    """
    undefined = {
        f"{module}:{node.lineno}: from .{node.module} import {alias.name}"
        for module, path in _modules()
        if path.name != "__init__.py"
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module
        for alias in node.names
        if alias.name != "*"
        if (target := _named_module(path, node.module)) is not None
        if alias.name not in _defined_names(target)
    }
    assert undefined == set(), (
        f"import the name from the module that defines it: {sorted(undefined)}"
    )


#: Words that name a widget.  "page" (of a scan) and "window" (a model's context) are the
#: domain's.
_WIDGET_WORDS = frozenset({"tab", "tabs", "row", "rows", "panel", "panels", "dialog", "dialogs"})


def _bound_names(tree: ast.AST) -> list[str]:
    """Return every name *tree* defines: classes, functions, arguments, fields and variables."""
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            names.append(node.name)
        elif isinstance(node, ast.arg):
            names.append(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.append(node.id)
    return names


def _name_words(name: str) -> set[str]:
    """Return the words of a snake_case or CamelCase *name*, lower-cased."""
    return {word.lower() for word in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", name)}


def test_no_application_name_is_a_widgets_word() -> None:
    """
    Given  every module of the application
    When   the names it defines are split into words
    Then   none is a tab, row, panel or dialog: a name says what the teacher does or what the
           domain has, not how a window shows it
    """
    package = package_root()
    violations = [
        f"{path.relative_to(package)}: {name}"
        for path in sorted((package / "application").rglob("*.py"))
        for name in _bound_names(ast.parse(path.read_text(encoding="utf-8")))
        if _name_words(name) & _WIDGET_WORDS
    ]
    assert not violations, "\n".join(violations)
