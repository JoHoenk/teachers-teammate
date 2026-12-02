"""A component is called through its ``__init__``: the text engines' private modules stay inside.

``application/engines/`` is one component with one API: its ``__init__`` names what a caller may
use — the registry, the builders, the exchange.  A module of its own that nobody outside calls is
free to change shape, so the app, the tools and the tests import the package and never
``engines._chunking``.  ``PRIVATE_USERS`` lists the tests that do reach inside, because they test
the parts themselves; the list only shrinks.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

from tests._repo import PACKAGE, package_root, repo_root, tools_root

ENGINES = f"{PACKAGE}.application.engines"

#: The tests that import a private module of the engines: they test the engine's own parts.  A new
#: entry needs a reason, and the list only shrinks.
PRIVATE_USERS = frozenset(
    {
        "tests/adapters/test_cache_service.py",
        "tests/services/test_exchange_schemas.py",
        "tests/e2e/walkthrough.py",
        "tests/fakes/fake_ollama.py",
        "tests/harness/test_fake_ollama.py",
        "tests/services/test_exchange_corrector.py",
        "tests/services/test_exchange_text_first.py",
        "tests/services/test_prompt_pin.py",
        "tests/services/test_proofread_text.py",
        "tests/services/test_evaluation.py",
        "tests/services/test_scan_places.py",
    }
)


def _module_parts(path: Path) -> list[str]:
    """Return the dotted parent of *path*: ``teachers_teammate.application``, ``tools.evaluation``."""
    root = repo_root()
    for top in (PACKAGE, "tools", "tests"):
        try:
            relative = path.relative_to(root / top)
        except ValueError:
            continue
        return [top, *relative.parts[:-1]]
    return []


def _absolute(node: ast.ImportFrom, parts: list[str]) -> str:
    """Return the dotted module an ``import from`` names, its relative levels resolved."""
    if not node.level:
        return node.module or ""
    base = parts[: len(parts) - (node.level - 1)]
    return ".".join([*base, *([node.module] if node.module else [])])


def _private_imports(path: Path) -> set[str]:
    """Return every private name of the engines *path* imports, as ``module.name``."""
    parts = _module_parts(path)
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names if alias.name.startswith(f"{ENGINES}.")}
        elif isinstance(node, ast.ImportFrom):
            module = _absolute(node, parts)
            if module.startswith(f"{ENGINES}."):
                found.add(module)
            elif module == ENGINES:
                found |= {f"{module}.{alias.name}" for alias in node.names if alias.name[0] == "_"}
    return found


def _sources() -> Iterator[Path]:
    """Yield every module of the app outside the engines, of the tools and of the tests."""
    engines = package_root() / "application" / "engines"
    for top in (package_root(), tools_root(), repo_root() / "tests"):
        for path in sorted(top.rglob("*.py")):
            if engines not in path.parents:
                yield path


def _reach_inside() -> dict[str, set[str]]:
    """Return ``module -> the private engine names it imports``, for the modules that reach in."""
    root = repo_root()
    reaching = {}
    for path in _sources():
        found = _private_imports(path)
        if found:
            reaching[path.relative_to(root).as_posix()] = found
    return reaching


def test_only_the_tests_listed_reach_inside_the_engines() -> None:
    """
    Given  the modules of the app outside ``application/engines/``, of the tools and of the tests
    When   their imports of the engines are read, also the ones inside functions
    Then   each names the package and no private module of it, except in the listed tests
    """
    violations = {
        name: sorted(found) for name, found in _reach_inside().items() if name not in PRIVATE_USERS
    }

    assert violations == {}, "these modules import a private engine module, not the package's API"


def test_the_list_of_tests_that_reach_inside_is_all_of_them() -> None:
    """
    Given  the tests ``PRIVATE_USERS`` lists and the tests that import a private engine module
    When   the two are held against each other
    Then   they are the same set, so a test that stops reaching inside leaves the list with it
    """
    reaching = set(_reach_inside())

    assert sorted(PRIVATE_USERS - reaching) == [], "these tests no longer reach inside: drop them"


#: What the engines offer by the target (``docs/architecture.md`` → "Text engines").
API = frozenset(
    {
        "DocumentRead",
        "EXCHANGES",
        "EngineSinks",
        "Exchange",
        "ExchangeFactory",
        "ExchangeResult",
        "PagePorts",
        "PagePreview",
        "PageReadingService",
        "PendingPlaces",
        "ProofreadContext",
        "ProofreadOutcome",
        "ProofreadText",
        "ScanPlaces",
        "SpeedSampler",
        "StepOutcome",
        "StepRunner",
        "TextEngines",
        "exchange_identity",
        "reading_refusal",
        "register_exchange",
    }
)

#: Exported only because the run's modules in the infrastructure, or the tools, still build these
#: parts themselves.  The list only shrinks; a name leaves it once no app or tool module imports it.
TRANSITIONAL = frozenset(
    {
        "ChunkingCorrector",
        "ExchangeCorrector",
        "TextFirstExchange",
        "build_exchange",
        "exchange_cost",
        "exchange_prompts",
        "hide_personal_info",
        "names_left_hidden",
        "opcodes",
        "restore_personal_info",
    }
)


def _exported() -> set[str]:
    """Return the names of the engines' ``__all__``, read from the source."""
    tree = ast.parse((package_root() / "application" / "engines" / "__init__.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        ):
            return set(ast.literal_eval(node.value))
    return set()


def _imported_from_engines(path: Path) -> set[str]:
    """Return the names *path* imports from the engines' package."""
    parts = _module_parts(path)
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and _absolute(node, parts) == ENGINES:
            found |= {alias.name for alias in node.names}
    return found


def test_the_engines_export_their_api_and_the_listed_transitional_names() -> None:
    """
    Given  the engines' ``__all__``
    When   it is held against the target API and the transitional list
    Then   it is exactly the two, and no name is in both
    """
    assert not API & TRANSITIONAL
    assert _exported() == API | TRANSITIONAL


def test_every_transitional_name_still_has_a_caller() -> None:
    """
    Given  the names exported only until the run and the tools stop building the parts
    When   the app's and the tools' imports of the engines are read
    Then   each is still imported somewhere, so a name nobody needs leaves the API and the list
    """
    used: set[str] = set()
    for top in (package_root(), tools_root()):
        for path in top.rglob("*.py"):
            used |= _imported_from_engines(path)

    assert sorted(TRANSITIONAL - used) == [], "no caller left: drop these from the API"
