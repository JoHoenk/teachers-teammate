"""A component is called through its ``__init__``: the private modules stay inside.

``application/engines/``, ``application/run/``, ``application/ai_resources/`` and
``application/documents/`` are four components with one API each: the ``__init__`` names what a
caller may use — the registry, the builders, the exchange; the run service, the checks, the
preflight; the AI resources, their services and the values they hand over; the documents, the
three services, the values a reader shows and the item rules.  A module of its own that nobody
outside calls is free to change shape, so the app, the tools and the tests import the package and
never ``run._session``.  ``PRIVATE_USERS``, ``RUN_PRIVATE_USERS``, ``AI_RESOURCES_PRIVATE_USERS``
and ``DOCUMENTS_PRIVATE_USERS`` list the tests that do reach inside, because they test the parts
themselves; the lists only shrink, and all but the first say what each one reaches for.

A component also exports what the composition root alone assembles: ``TRANSITIONAL`` for the
engines, ``ROOT_ONLY`` for the run, ``AI_RESOURCES_ROOT_ONLY`` for the AI resources.  No app or tool
module outside the composition root imports those; a test may.  The documents assemble nothing for
the root: what they export is the whole of what a caller may use.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests._repo import PACKAGE, package_root, repo_root, tools_root
from tests.architecture.test_layer_imports import COMPOSITION_MODULES

ENGINES = f"{PACKAGE}.application.engines"
RUN = f"{PACKAGE}.application.run"
AI_RESOURCES = f"{PACKAGE}.application.ai_resources"
DOCUMENTS = f"{PACKAGE}.application.documents"

#: The tests that import a private module of the engines: they test the engine's own parts.  A new
#: entry needs a reason, and the list only shrinks.
PRIVATE_USERS = frozenset(
    {
        "tests/services/test_freshness.py",
        "tests/services/test_exchange_schemas.py",
        "tests/e2e/_journey_teacher.py",
        "tests/e2e/_stand_in.py",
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

#: The tests that import a private module of the run, and the name each reaches for: they test that
#: part itself.  The list only shrinks, and no entry stays without a reason.
RUN_PRIVATE_USERS = {
    "tests/adapters/test_logging_setup.py": "_files.run_files, _results.ProcessingResult",
    "tests/integration/test_log_holds_no_error_words.py": "_preprocess, patched",
    "tests/services/_service_helpers.py": "_freshness.CacheReconciliationService",
    "tests/services/test_commands_service.py": "_freshness.CacheContext",
    "tests/services/test_documents_service.py": "_freshness.CacheContext",
    "tests/services/test_file_processor.py": "_file, _preprocess, _names, _freshness",
    "tests/services/test_freshness.py": "_freshness, the part itself",
    "tests/services/test_preprocess_service.py": "_preprocess, the part itself",
    "tests/services/test_run_files.py": "_files.run_files, _results.ProcessingResult",
    "tests/services/test_run_samples.py": "_samples.LOAD_THRESHOLD_S",
    "tests/services/test_run_timing.py": "_timing, the part itself",
    "tests/services/test_stages.py": "_stages, the part itself",
    "tests/services/test_task_marks.py": "_file.FileProcessor, _freshness.CacheContext",
    "tests/services/test_task_text_pass.py": "_task_text_pass.mark_task_text",
}


def _folder_of(component: str) -> Path:
    """Return the folder of *component*, a dotted module below the package."""
    return package_root().joinpath(*component.split(".")[1:])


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


def _private_imports(path: Path, component: str) -> set[str]:
    """Return every name *path* imports from a private module of *component*, as ``module.name``."""
    parts = _module_parts(path)
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names if alias.name.startswith(f"{component}.")}
        elif isinstance(node, ast.ImportFrom):
            module = _absolute(node, parts)
            if module.startswith(f"{component}."):
                found.add(module)
            elif module == component:
                found |= {f"{module}.{alias.name}" for alias in node.names if alias.name[0] == "_"}
    return found


def _sources(component: str) -> Iterator[Path]:
    """Yield every module of the app outside *component*, of the tools and of the tests."""
    inside = _folder_of(component)
    for top in (package_root(), tools_root(), repo_root() / "tests"):
        for path in sorted(top.rglob("*.py")):
            if inside not in path.parents:
                yield path


def _reach_inside(component: str) -> dict[str, set[str]]:
    """Return ``module -> the private names of *component* it imports``, for the modules that do."""
    root = repo_root()
    reaching = {}
    for path in _sources(component):
        found = _private_imports(path, component)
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
        name: sorted(found)
        for name, found in _reach_inside(ENGINES).items()
        if name not in PRIVATE_USERS
    }

    assert violations == {}, "these modules import a private engine module, not the package's API"


def test_the_list_of_tests_that_reach_inside_is_all_of_them() -> None:
    """
    Given  the tests ``PRIVATE_USERS`` lists and the tests that import a private engine module
    When   the two are held against each other
    Then   they are the same set, so a test that stops reaching inside leaves the list with it
    """
    reaching = set(_reach_inside(ENGINES))

    assert sorted(PRIVATE_USERS - reaching) == [], "these tests no longer reach inside: drop them"


def test_only_the_tests_listed_reach_inside_the_run() -> None:
    """
    Given  the modules of the app outside ``application/run/``, of the tools and of the tests
    When   their imports of the run are read, also the ones inside functions
    Then   each names the package and no private module of it, except in the listed tests
    """
    violations = {
        name: sorted(found)
        for name, found in _reach_inside(RUN).items()
        if name not in RUN_PRIVATE_USERS
    }

    assert violations == {}, "these modules import a private run module, not the package's API"


def test_the_list_of_tests_that_reach_inside_the_run_is_all_of_them() -> None:
    """
    Given  the tests ``RUN_PRIVATE_USERS`` lists and the tests that import a private run module
    When   the two are held against each other
    Then   they are the same set, so a test that stops reaching inside leaves the list with it
    """
    reaching = set(_reach_inside(RUN))

    assert sorted(set(RUN_PRIVATE_USERS) - reaching) == [], (
        "these tests no longer reach inside: drop them"
    )


#: The tests that import a private module of the AI resources, and the name each reaches for:
#: they drive a part the package builds for its own services.  The list only shrinks, and no entry
#: stays without a reason.
AI_RESOURCES_PRIVATE_USERS: dict[str, str] = {
    "tests/gui/_service_stubs.py": "_advice.context_choice, ContextChoice, the rule itself",
    "tests/gui/_settings_stubs.py": "_setup.SetupFacts, build_setup_plan, build_model_choices",
    "tests/services/test_setup_plan.py": "_setup.SetupFacts, build_setup_plan, build_model_choices",
    "tests/services/test_speed_estimates.py": "_speed.CLASS_SET_PAGES, the constant itself",
}


#: What the engines offer by the target (``docs/architecture.md`` → "Text engines").
API = frozenset(
    {
        "APP_EXCHANGES",
        "DocumentRead",
        "EngineSinks",
        "Exchange",
        "ExchangeFactory",
        "ExchangeParts",
        "ExchangeResult",
        "JobAdditions",
        "NOTHING_ADDED",
        "PagePorts",
        "PagePreview",
        "PageReadingService",
        "PendingPlaces",
        "ProofreadContext",
        "ProofreadOutcome",
        "ProofreadText",
        "SpeedSampler",
        "StepAnswer",
        "StepRunner",
        "TextEngines",
        "exchange_identity",
        "reading_refusal",
    }
)

#: Exported only because the run's modules, or the tools, still build these parts themselves.  The
#: list only shrinks; a name leaves it once no app or tool module imports it.
TRANSITIONAL = frozenset(
    {
        "ChunkingCorrector",
        "ExchangeCorrector",
        "ScanPlaces",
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

#: What the Run offers to the window and the command line: whether a run may start, what one start
#: over the selected files is (``docs/architecture.md`` → "Run").
RUN_API = frozenset({"RunChecks", "RunPreflight", "RunService"})

#: Exported only because the composition root assembles a run's parts itself.  No app or tool
#: module outside ``COMPOSITION_MODULES`` imports these; a test may, and the private modules it
#: reaches are what ``RUN_PRIVATE_USERS`` counts.  The list only shrinks.
ROOT_ONLY = frozenset(
    {
        "CheckServices",
        "EngineJob",
        "JobBuilder",
        "RunBatch",
        "RunDependencies",
        "RunParts",
        "RunStatsCollector",
        "StepSampler",
        "TaskTextService",
    }
)


#: What the AI resources offer the app and the tools, in the six parts of
#: ``docs/architecture.md`` → "AI resources": the servers, the providers, the downloads, the
#: advice, the speed and the setup.
AI_RESOURCES_API = frozenset(
    {
        # The servers
        "OllamaServerService",
        "OllamaStatus",
        # The providers
        "ProviderService",
        "ProviderModels",
        # The offers
        "ServiceOffer",
        "ServiceOffers",
        "ServicePlace",
        # The downloads
        "AddonService",
        "ReaderService",
        # The advice
        "ModelRecommendationService",
        # The speed
        "CLASS_SET_FILES",
        "SpeedChoices",
        "SpeedEstimateService",
        "SpeedSummary",
        "StepEstimate",
        "UnmeasuredStep",
        "windows_of",
        # The setup
        "DownloadKind",
        "HandIn",
        "LocalModelChoices",
        "ModelChoice",
        "PlannedDownload",
        "PlannedStep",
        "PrivacyCase",
        "ProofreadingPlace",
        "SetupAnswers",
        "SetupPlan",
        "SetupService",
    }
)

#: Exported only because the composition root assembles these parts itself.  No app or tool module
#: outside ``COMPOSITION_MODULES`` imports them; a test may.  The list only shrinks.
AI_RESOURCES_ROOT_ONLY = frozenset(
    {
        "MeasuringConditions",
        "SpeedTest",
        "SpeedTestParts",
        "ThisComputer",
    }
)


def _exported_of(component: str) -> set[str]:
    """Return the names *component*'s ``__init__`` lists in ``__all__``, read from the source."""
    tree = ast.parse((_folder_of(component) / "__init__.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        ):
            return set(ast.literal_eval(node.value))
    return set()


def _imported_from(path: Path, component: str) -> set[str]:
    """Return the names *path* imports from *component*'s package."""
    parts = _module_parts(path)
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and _absolute(node, parts) == component:
            found |= {alias.name for alias in node.names}
    return found


def test_only_the_tests_listed_reach_inside_the_ai_resources() -> None:
    """
    Given  the modules of the app outside ``application/ai_resources/``, of the tools and of the
           tests
    When   their imports of the AI resources are read, also the ones inside functions
    Then   each names the package and no private module of it, except in the listed tests
    """
    violations = {
        name: sorted(found)
        for name, found in _reach_inside(AI_RESOURCES).items()
        if name not in AI_RESOURCES_PRIVATE_USERS
    }

    assert violations == {}, "these modules import a private AI-resources module, not its API"


def test_the_list_of_tests_that_reach_inside_the_ai_resources_is_all_of_them() -> None:
    """
    Given  the tests ``AI_RESOURCES_PRIVATE_USERS`` lists and the tests that import a private one
    When   the two are held against each other
    Then   they are the same set, so a test that stops reaching inside leaves the list with it
    """
    reaching = set(_reach_inside(AI_RESOURCES))

    assert sorted(set(AI_RESOURCES_PRIVATE_USERS) - reaching) == [], (
        "these tests no longer reach inside: drop them"
    )


def test_every_ai_resources_private_user_says_what_it_reaches_for() -> None:
    """
    Given  the tests that reach inside the AI resources
    When   their entries are read
    Then   each says what it reaches for, so a reader sees why the package's inside is needed
    """
    silent = [name for name, reason in AI_RESOURCES_PRIVATE_USERS.items() if not reason.strip()]

    assert silent == [], "every entry names what it reaches for"


def test_the_ai_resources_export_their_api_and_the_root_only_names() -> None:
    """
    Given  the AI resources' ``__all__``
    When   it is held against the names the app and the tools ask for, and the root's own
    Then   it is exactly the two, and no name is in both
    """
    assert not AI_RESOURCES_API & AI_RESOURCES_ROOT_ONLY
    assert _exported_of(AI_RESOURCES) == AI_RESOURCES_API | AI_RESOURCES_ROOT_ONLY


def test_only_a_composition_module_imports_an_ai_resources_root_only_name() -> None:
    """
    Given  the names the AI resources export only for the composition root
    When   every app and tool module outside the composition modules is read
    Then   none imports one of them: a window, a command or a tool takes the API
    """
    root = repo_root()
    package = package_root()
    violations: dict[str, list[str]] = {}
    for path in sorted([*package.rglob("*.py"), *tools_root().rglob("*.py")]):
        below = path.relative_to(package).as_posix() if path.is_relative_to(package) else ""
        if below in COMPOSITION_MODULES:
            continue
        names = _imported_from(path, AI_RESOURCES) & AI_RESOURCES_ROOT_ONLY
        if names:
            violations[path.relative_to(root).as_posix()] = sorted(names)

    assert violations == {}, "only a composition module assembles AI resources: take the API"


def test_the_engines_export_their_api_and_the_listed_transitional_names() -> None:
    """
    Given  the engines' ``__all__``
    When   it is held against the target API and the transitional list
    Then   it is exactly the two, and no name is in both
    """
    assert not API & TRANSITIONAL
    assert _exported_of(ENGINES) == API | TRANSITIONAL


def test_the_run_exports_its_api_and_the_root_only_names() -> None:
    """
    Given  the run's ``__all__``
    When   it is held against the target API and the names only the composition root assembles
    Then   it is exactly the two, and no name is in both
    """
    assert not RUN_API & ROOT_ONLY
    assert _exported_of(RUN) == RUN_API | ROOT_ONLY


def test_every_transitional_name_still_has_a_caller() -> None:
    """
    Given  the names exported only until the run and the tools stop building the parts
    When   the app's and the tools' imports of the engines are read
    Then   each is still imported somewhere, so a name nobody needs leaves the API and the list
    """
    used: set[str] = set()
    for top in (package_root(), tools_root()):
        for path in top.rglob("*.py"):
            used |= _imported_from(path, ENGINES)

    assert sorted(TRANSITIONAL - used) == [], "no caller left: drop these from the API"


def test_only_a_composition_module_imports_a_root_only_name() -> None:
    """
    Given  the names the run exports only for the composition root
    When   every app and tool module outside the composition modules is read
    Then   none imports one of them: what a run is built from is the root's to hold, and a window,
           a command or a tool takes the API
    """
    root = repo_root()
    package = package_root()
    violations: dict[str, list[str]] = {}
    for path in sorted([*package.rglob("*.py"), *tools_root().rglob("*.py")]):
        below = path.relative_to(package).as_posix() if path.is_relative_to(package) else ""
        if below in COMPOSITION_MODULES:
            continue
        names = _imported_from(path, RUN) & ROOT_ONLY
        if names:
            violations[path.relative_to(root).as_posix()] = sorted(names)

    assert violations == {}, "only a composition module assembles a run: take the API instead"


#: The tests that import a private module of the documents, and the name each reaches for: they
#: build or drive a part the package's own services go through.  The list only shrinks, and no
#: entry stays without a reason.
DOCUMENTS_PRIVATE_USERS: dict[str, str] = {
    "tests/gui/test_gui_check_body.py": "_check.check_document_of, a check of a hand-built view",
    "tests/gui/test_gui_check_page.py": "_check.check_document_of, a check of a hand-built view",
    "tests/gui/test_gui_scan_link.py": "_check.check_document_of, a check of a hand-built view",
    "tests/gui/test_gui_side_panel.py": "_check.check_document_of, a check of a hand-built view",
    "tests/gui/test_gui_text_views.py": "_check.check_document_of, a check of a hand-built view",
    "tests/gui/test_gui_what_is_sent.py": (
        "_sent.describe_sent_texts, the rule behind the box of *What was read*, built by hand"
    ),
    "tests/services/test_check_document.py": (
        "_check, the part itself, and _merged.merged_view, the view it is asked about"
    ),
    "tests/services/test_check_items.py": "_check_items.check_items, the part itself",
    "tests/services/test_merged_view.py": "_merged, the part itself",
    "tests/services/test_sent_text.py": "_sent, the part itself",
    "tests/services/test_stored_results.py": "_check and _merged, their caches filled and emptied",
}


#: What the documents offer the window, the command line and the run
#: (``docs/architecture.md`` → "Documents"), in the eight parts the package's docstring names: the
#: three services, the values and errors a caller reads, and the rules the item list goes by.
DOCUMENTS_API = frozenset(
    {
        # The queries, the writes and the export
        "DocumentCommands",
        "DocumentQueries",
        "ExportService",
        "NothingToExport",
        "WorkedOn",
        "WorkNotSavedError",
        "WouldOverwriteInput",
        "DocxExport",
        "AnonymizeText",
        # Checking one document
        "CheckDocument",
        "mark_for_cursor",
        "mark_in_view",
        # The items a review lists
        "MODEL_KINDS",
        "CheckItem",
        "ItemKind",
        "countable_keys",
        "counts_for_looked_at",
        "first_unseen",
        "is_minor_correction",
        "minor_corrections",
        "next_unseen",
        # The queue
        "QueueEntry",
        "StageState",
        "source_id_of",
        # What was sent
        "SentKind",
        "SentText",
        "SentTexts",
        "SentView",
        "sent_view_of",
        # The package's own memory
        "forget",
    }
)


def test_only_the_tests_listed_reach_inside_the_documents() -> None:
    """
    Given  the modules of the app outside ``application/documents/``, of the tools and of the tests
    When   their imports of the documents are read, also the ones inside functions
    Then   each names the package and no private module of it, except in the listed tests
    """
    violations = {
        name: sorted(found)
        for name, found in _reach_inside(DOCUMENTS).items()
        if name not in DOCUMENTS_PRIVATE_USERS
    }

    assert violations == {}, (
        "these modules import a private documents module, not the package's API"
    )


def test_the_list_of_tests_that_reach_inside_the_documents_is_all_of_them() -> None:
    """
    Given  the tests ``DOCUMENTS_PRIVATE_USERS`` lists and the tests that import a private one
    When   the two are held against each other
    Then   they are the same set, so a test that stops reaching inside leaves the list with it
    """
    reaching = set(_reach_inside(DOCUMENTS))

    assert sorted(set(DOCUMENTS_PRIVATE_USERS) - reaching) == [], (
        "these tests no longer reach inside: drop them"
    )


def test_every_documents_private_user_says_what_it_reaches_for() -> None:
    """
    Given  the tests that reach inside the documents
    When   their entries are read
    Then   each says what it reaches for, so a reader sees why the package's inside is needed
    """
    silent = [name for name, reason in DOCUMENTS_PRIVATE_USERS.items() if not reason.strip()]

    assert silent == [], "every entry names what it reaches for"


def test_the_documents_export_their_api() -> None:
    """
    Given  the documents' ``__all__``
    When   it is held against the names the window, the command line and the run may use
    Then   it is exactly them: nothing is exported for the root alone, and no name is missing
    """
    assert _exported_of(DOCUMENTS) == DOCUMENTS_API


@pytest.mark.parametrize(
    ("component", "api"),
    [(RUN, RUN_API), (AI_RESOURCES, AI_RESOURCES_API), (DOCUMENTS, DOCUMENTS_API)],
    ids=["run", "ai_resources", "documents"],
)
def test_every_api_name_has_a_caller_in_the_app_or_the_tools(
    component: str, api: frozenset[str]
) -> None:
    """
    Given  the API of the run, the AI resources or the documents
    When   the app's and the tools' imports of the package are read
    Then   each name is imported somewhere: a name only a test asks for leaves the API
    """
    inside = _folder_of(component)
    used: set[str] = set()
    for top in (package_root(), tools_root()):
        for path in top.rglob("*.py"):
            if inside in path.parents:
                continue
            used |= _imported_from(path, component)

    assert sorted(api - used) == [], "no caller left: drop these from the API"
