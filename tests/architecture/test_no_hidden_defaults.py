"""The guards: a forgotten argument, and a failure nobody reads, fail instead of degrading.

A default that stands in for a collaborator — an optional service, a store built on the quiet, a
temperature the caller need not give — turns a missing argument into quiet wrong behaviour: the
check does not run, the wrong folder is read, another model's temperature is used.  A handler that
reads the error it caught as a sentence carries a foreign error's words, which can quote the text
that was sent, into a log line or a row; one that catches everything and says nothing hides the
failure altogether.  These tests read the sources and fail on each of them.
"""

from __future__ import annotations

import ast
import re
from tests._repo import repo_root, tools_root

PACKAGE = "teachers_teammate"

#: The one module that wires the concrete classes: it is where a store may be built.
COMPOSITION = f"{PACKAGE}/application/composition.py"

#: The modules that build the app's services for an entry point.  They may start without one;
#: nothing below them may.
ENTRY_POINTS = (
    COMPOSITION,
    f"{PACKAGE}/gui/composition.py",
    f"{PACKAGE}/cli.py",
    f"{PACKAGE}/cli_composition.py",
)

#: The functions that decide what is sent to a model: the provider is part of the question.
REQUEST_PROFILES = frozenset({"request_profile", "profile_for", "review_temperature"})

#: The collaborators a module must be given, never build for itself: a store, the reporter, the
#: preview images' store, the cache reconciler, the factory of the run's parts, and the client of
#: the one Ollama server.
STORES = (
    "ModelStore",
    "TeacherWorkStore",
    "SpacyModels",
    "MachineKeyFacts",
    "StdoutReporter",
    "StateRepository",
    "PreviewImageStore",
    "CacheReconciliationService",
    "PipelineComponentFactory",
    "OllamaClient",
)

#: Where one of them is still built, or handed itself as a default: module -> what it builds there.
#: Only shrinks, to empty: the composition root hands each of them in.
BUILT_ELSEWHERE: dict[str, frozenset[str]] = {
    # The reader's preview, built to stay in step with a factory a test swaps in.
    "teachers_teammate/application/reader.py": frozenset({"PipelineComponentFactory"}),
    # The client's own progress lines, and the reporter a run without one writes through.
    "teachers_teammate/infrastructure/ollama_client.py": frozenset({"StdoutReporter"}),
    "teachers_teammate/infrastructure/stage_builder.py": frozenset({"StdoutReporter"}),
    "teachers_teammate/infrastructure/workflow/coordinator.py": frozenset({"StdoutReporter"}),
    "teachers_teammate/infrastructure/workflow/file_processor.py": frozenset({"StdoutReporter"}),
    # The run builds its parts itself: the factory, the previews, the state and the cache.
    "teachers_teammate/infrastructure/pipeline.py": frozenset(
        {
            "CacheReconciliationService",
            "PipelineComponentFactory",
            "PreviewImageStore",
            "StateRepository",
            "StdoutReporter",
        }
    ),
}

#: The handlers of the infrastructure that still read the error they caught as a sentence, per
#: module: a count that only falls.  Each one words a failure for a teacher, a file's row or a
#: page's record; a log line holds the kind, through ``messages.kind_of``.
STR_ERRORS_LEFT: dict[str, int] = {
    # The speed test's own wording, until the test hands back a Message.
    "teachers_teammate/infrastructure/performance_probe.py": 3,
    # The run summary's error line, until the reporter takes a Message, never an error.
    "teachers_teammate/infrastructure/pipeline.py": 2,
    # A step's reason, kept in the page's record.
    "teachers_teammate/infrastructure/preprocessing/auto.py": 2,
    # The candidate list of "no folder the app may write in".
    "teachers_teammate/infrastructure/storage_root.py": 2,
    # A file's own row: the kind goes to the log, the sentence to the row.
    "teachers_teammate/infrastructure/workflow/file_processor.py": 2,
    # A skip's sentence, which the row shows.
    "teachers_teammate/infrastructure/workflow/reading_stage.py": 1,
}

#: The handlers whose error is read on purpose, per module, with the reason: the count holds.
STR_ERRORS_JUSTIFIED: dict[str, int] = {
    # The answer's schema error is sent back to the model, which is asked again; a teacher never
    # sees it, and no line holds it.
    "teachers_teammate/application/engines/_schemas.py": 2,
}

#: The modules, besides the composition root, that wire concrete classes for an entry point.
WIRING = (
    COMPOSITION,
    f"{PACKAGE}/application/tool_composition.py",
    f"{PACKAGE}/gui/composition.py",
    f"{PACKAGE}/gui/__main__.py",
    f"{PACKAGE}/cli_composition.py",
    f"{PACKAGE}/__main__.py",
    f"{PACKAGE}/frozen_modes.py",
)

#: What a default names when it guesses a notation instead of holding none.
NOTATIONS = frozenset({"plain", "markdown"})

#: The modules that build the model of an online provider; each is given a temperature.
MODEL_BUILDERS = (f"{PACKAGE}/infrastructure/llm_factory.py",)

#: The functions of the tools that still guess a notation: module -> the functions.  Only shrinks;
#: the tools read a text's notation from the caller like the app does.
TOOL_NOTATION_DEFAULTS: dict[str, frozenset[str]] = {
    "tools/evaluation/run/one_request/correction.py": frozenset(
        {"correct", "max_text_chars", "request_messages"}
    ),
    "tools/evaluation/run/one_request/edit_review.py": frozenset({"edit_review"}),
    "tools/evaluation/run/protocol.py": frozenset({"instructions_sha256"}),
}


def _sources() -> dict[str, str]:
    """Return every module of the package, by its path from the root."""
    root = repo_root()
    return {
        str(path.relative_to(root)): path.read_text(encoding="utf-8")
        for path in sorted((root / PACKAGE).rglob("*.py"))
    }


def _tool_sources() -> dict[str, str]:
    """Return every module of the tools, by its path from the root."""
    root = tools_root()
    return {
        f"tools/{path.relative_to(root).as_posix()}": path.read_text(encoding="utf-8")
        for path in sorted(root.rglob("*.py"))
    }


def _functions(module: ast.Module) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Return every function and method of *module*."""
    return [
        node
        for node in ast.walk(module)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def _temperature_has_a_default(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return whether *node* takes a ``temperature`` and gives it a value."""
    return any(
        arg.arg == "temperature" and default is not None
        for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True)
    )


def _defaulted_parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Return the parameters of *node* that are given a value."""
    positional = [*node.args.posonlyargs, *node.args.args]
    given = {arg.arg for arg in positional[len(positional) - len(node.args.defaults) :]}
    given |= {
        arg.arg
        for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True)
        if default is not None
    }
    return given


def test_no_module_declares_an_optional_service() -> None:
    """
    Given  the modules below the entry points
    When   their sources are read for ``AppServices | None`` and ``set_service``
    Then   none holds one: a window is given the services it uses and never looks for them
    """
    findings = [
        f"{name}: AppServices | None"
        for name, text in _sources().items()
        if name not in ENTRY_POINTS and "AppServices | None" in text
    ]
    findings += [
        f"{name}: def set_service" for name, text in _sources().items() if "def set_service" in text
    ]

    assert not findings, (
        "A service is an argument, never something to look up later:\n" + "\n".join(findings)
    )


def _off(found: dict[str, set[str]], pinned: dict[str, frozenset[str]]) -> dict[str, tuple]:
    """Return ``module: (now, pinned)`` for every module whose findings and pin differ."""
    return {
        name: (sorted(found.get(name, set())), sorted(pinned.get(name, frozenset())))
        for name in found.keys() | pinned.keys()
        if found.get(name, set()) != pinned.get(name, frozenset())
    }


def _called_name(node: ast.Call) -> str:
    """Return the name *node* calls: ``Name(...)`` or ``module.Name(...)``."""
    function = node.func
    return function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")


def _built(text: str) -> set[str]:
    """Return the stores *text* builds, or hands itself when its caller gives none."""
    tree = ast.parse(text)
    found = {
        _called_name(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _called_name(node) in STORES
    }
    for node in ast.walk(tree):
        defaults: list[ast.expr] = []
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            defaults = [*node.args.defaults, *(d for d in node.args.kw_defaults if d)]
        elif isinstance(node, ast.Call) and _called_name(node) == "field":
            defaults = [k.value for k in node.keywords if k.arg == "default_factory"]
        found |= {d.id for d in defaults if isinstance(d, ast.Name) and d.id in STORES}
    return found


def test_no_module_builds_its_own_store() -> None:
    """
    Given  every module of the package but the ones that wire an entry point
    When   its source is read for a store it calls, or hands itself as a parameter's default
    Then   each build is listed under ``BUILT_ELSEWHERE``, so a module is given the one the app
           runs with, and a listed build that is gone is taken off the list
    """
    found = {
        name: built
        for name, text in _sources().items()
        if name not in WIRING and (built := _built(text))
    }

    off = _off(found, BUILT_ELSEWHERE)
    assert off == {}, (
        "Only the modules that wire an entry point build a store, a reporter or a factory, or fix "
        f"the list (`module: (now, pinned)`): {off}"
    )


def test_every_online_model_is_built_at_the_callers_temperature() -> None:
    """
    Given  ``build_llm`` and the ``create`` of every provider
    When   the ``temperature`` each takes is read
    Then   none has a default: a caller that skipped request_profile() fails instead of guessing
    """
    findings: list[str] = []
    for name, text in _sources().items():
        if name not in MODEL_BUILDERS and not name.startswith(
            f"{PACKAGE}/infrastructure/providers/"
        ):
            continue
        for node in _functions(ast.parse(text)):
            if node.name != "create" and not (node.name == "build_llm" and name in MODEL_BUILDERS):
                continue
            if not any(arg.arg == "temperature" for arg in node.args.kwonlyargs):
                findings.append(f"{name}: {node.name}:{node.lineno} takes no temperature")
            elif _temperature_has_a_default(node):
                findings.append(f"{name}: {node.name}:{node.lineno} has a default temperature")

    assert not findings, (
        "A model is built at the temperature its step's profile names:\n" + "\n".join(findings)
    )


def test_the_provider_of_a_request_is_always_given() -> None:
    """
    Given  every module of the package
    When   the parameters named ``provider`` are read
    Then   the ones that decide a request's profile have no default: a caller that names none
           would send the Ollama settings to a vendor's model of the same name
    """
    findings = [
        f"{name}: {node.name}:{node.lineno}"
        for name, text in _sources().items()
        for node in _functions(ast.parse(text))
        if node.name in REQUEST_PROFILES and "provider" in _defaulted_parameters(node)
    ]

    assert not findings, "A request says which provider it is for:\n" + "\n".join(findings)


def _notation_defaults(text: str) -> set[str]:
    """Return the functions of *text* that give a ``text_format`` parameter a value."""
    return {
        node.name
        for node in _functions(ast.parse(text))
        if "text_format" in _defaulted_parameters(node)
    }


def test_the_notation_of_a_text_is_always_given() -> None:
    """
    Given  every module of the package, and every module of the tools
    When   the parameters named ``text_format`` are read
    Then   none of the package has a default, and the tools carry only the ones listed: a forgotten
           notation reads as plain, so a Markdown document's marks would be lost without any error
    """
    findings = [
        f"{name}: {node.name}:{node.lineno}"
        for name, text in _sources().items()
        for node in _functions(ast.parse(text))
        if "text_format" in _defaulted_parameters(node)
    ]

    assert not findings, "A text says its notation:\n" + "\n".join(findings)

    found = {
        name: names for name, text in _tool_sources().items() if (names := _notation_defaults(text))
    }
    off = _off(found, TOOL_NOTATION_DEFAULTS)
    assert off == {}, f"take the notation as a required argument (`module: (now, pinned)`): {off}"


def _notation_default(node: ast.expr) -> bool:
    """Return whether *node* is a notation: ``"plain"``, ``PLAIN`` and their kin."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.strip().lower() in NOTATIONS
    return isinstance(node, ast.Name) and node.id.strip().lower() in NOTATIONS


def _guessed_notation_fields(module: ast.Module) -> list[tuple[str, str, int]]:
    """Return the notation field of every class that is given a notation to start with."""
    found: list[tuple[str, str, int]] = []
    for node in ast.walk(module):
        if not isinstance(node, ast.ClassDef):
            continue
        for statement in node.body:
            if not isinstance(statement, ast.AnnAssign):
                continue
            if not isinstance(statement.target, ast.Name):
                continue
            name = statement.target.id
            if name != "text_format" and not name.endswith("_format"):
                continue
            if statement.value is not None and _notation_default(statement.value):
                found.append((node.name, name, statement.lineno))
    return found


def test_no_class_field_guesses_the_notation_of_a_text() -> None:
    """
    Given  every class field named ``text_format`` or ``*_format``
    When   the value it starts with is read
    Then   none names a notation: a forgotten one reads as plain, so a Markdown document's marks
           would be lost without any error
    """
    findings = [
        f"{name}: {class_name}.{field_name}:{lineno}"
        for name, text in _sources().items()
        for class_name, field_name, lineno in _guessed_notation_fields(ast.parse(text))
    ]

    assert not findings, "A text says its notation:\n" + "\n".join(findings)


# ── The error a handler caught ──────────────────────────────────────────────────────────────────

#: A ``noqa`` code list, which says what ruff may ignore and not why the code does this.
_NOQA_CODES = re.compile(r"\s*noqa:\s*[A-Z0-9]+(?:,\s*[A-Z0-9]+)*")


def _says_why(line: str) -> bool:
    """Return whether *line* carries a comment that says something beyond a code list."""
    if "#" not in line:
        return False
    comment = _NOQA_CODES.sub("", f"#{line.split('#', 1)[1]}", count=1)
    return bool(comment.strip(" \t#—-:,"))


def _read_as_a_sentence(handler: ast.ExceptHandler) -> bool:
    """Return whether *handler* reads the error it caught as a sentence: ``str(n)`` or ``f"{n}"``."""
    name = handler.name
    if name is None:
        return False
    for node in ast.walk(ast.Module(body=handler.body, type_ignores=[])):
        if (
            isinstance(node, ast.Call)
            and _called_name(node) == "str"
            and any(isinstance(arg, ast.Name) and arg.id == name for arg in node.args)
        ):
            return True
        if isinstance(node, ast.JoinedStr) and any(
            isinstance(value, ast.FormattedValue)
            and isinstance(value.value, ast.Name)
            and value.value.id == name
            for value in node.values
        ):
            return True
    return False


def _sentence_counts() -> dict[str, int]:
    """Return how many handlers of the infrastructure and the engines read their error as one."""
    found: dict[str, int] = {}
    for name, text in _sources().items():
        if not name.startswith((f"{PACKAGE}/infrastructure/", f"{PACKAGE}/application/engines/")):
            continue
        handlers = [
            node for node in ast.walk(ast.parse(text)) if isinstance(node, ast.ExceptHandler)
        ]
        count = sum(1 for handler in handlers if _read_as_a_sentence(handler))
        if count:
            found[name] = count
    return found


def test_a_handler_does_not_read_its_error_as_a_sentence() -> None:
    """
    Given  every handler of the infrastructure and of the text engines
    When   ``str(name)`` and ``f"{name}"`` of the error an ``except … as name`` caught are read
    Then   each such site is in ``STR_ERRORS_LEFT`` or ``STR_ERRORS_JUSTIFIED``: a foreign error's
           words can quote the text that was sent, so a line, a row and a sentence hold the kind
    """
    found = _sentence_counts()
    pinned = STR_ERRORS_LEFT | STR_ERRORS_JUSTIFIED
    off = {
        name: (found.get(name, 0), pinned.get(name, 0))
        for name in found.keys() | pinned.keys()
        if found.get(name, 0) != pinned.get(name, 0)
    }

    assert off == {}, (
        "Read the kind (messages.kind_of) instead of the words, or fix the count "
        f"(`module: (now, pinned)`): {off}"
    )


def _catch_alls(text: str) -> list[tuple[int, bool]]:
    """Return ``(line, says why)`` for every handler that catches every error."""
    found: list[tuple[int, bool]] = []
    lines = text.splitlines()
    for node in ast.walk(ast.parse(text)):
        if not isinstance(node, ast.ExceptHandler):
            continue
        caught = (
            {sub.id for sub in ast.walk(node.type) if isinstance(sub, ast.Name)}
            if node.type is not None
            else {"Exception"}
        )
        if not caught & {"Exception", "BaseException"}:
            continue
        body = ast.Module(body=node.body, type_ignores=[])
        logs = any(
            isinstance(sub, ast.Call) and _called_name(sub) in {"log_failure", "log_once"}
            for sub in ast.walk(body)
        )
        raises = any(isinstance(sub, ast.Raise) for sub in ast.walk(body))
        # The handler's own lines: the ``except`` header and the first line of its body.
        own = lines[node.lineno - 1 : node.body[0].lineno]
        found.append((node.lineno, logs or raises or any(_says_why(line) for line in own)))
    return found


def test_every_catch_all_logs_its_failure_or_says_why() -> None:
    """
    Given  every handler of the package that catches every error: ``Exception``, ``BaseException``
    When   its body and the comments on its own lines are read
    Then   each logs the failure through ``messages``, re-raises, or carries a comment that says why
           it goes on, so a broken thing is never quiet
    """
    findings = [
        f"{name}:{line}"
        for name, text in _sources().items()
        for line, says_why in _catch_alls(text)
        if not says_why
    ]

    assert not findings, (
        "Log the failure (messages.log_failure), re-raise, or say in a comment why the handler "
        "goes on:\n" + "\n".join(findings)
    )
