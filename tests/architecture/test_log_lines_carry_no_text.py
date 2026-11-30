"""A log line holds where and what went wrong, never what a teacher's document says.

The log file leaves the app — the teacher sends it to whoever helps.  A line may name a file, a
stage and the kind of an exception; the text of a document, a prompt, a model's answer or an
access key must never reach one.  This test parses the sources and fails on a logging call that
passes such a value by name, in any argument or inside a format string, and on ``.exception`` and
``exc_info``, which write the exception's message (it can quote the text it choked on): log the
kind and the frames instead.
"""

from __future__ import annotations

import ast

import pytest

from tests._repo import repo_root

#: The package whose log lines are checked.
SCANNED = "teachers_teammate"

#: The calls that write a line into the log, as the level names of the logging module.
LEVELS = frozenset({"debug", "info", "warning", "error", "exception", "critical", "log"})

#: The names a log line never passes: a document's text, a prompt, a model's answer, a key.
FORBIDDEN = frozenset(
    {
        "text",
        "reading",
        "answer_text",
        "prompt",
        "answer",
        "response",
        "content",
        "body",
        "api_key",
    }
)


def _is_logger_call(node: ast.Call) -> bool:
    """Return whether *node* writes a line, for example ``_logger.warning(…)``."""
    func = node.func
    if not isinstance(func, ast.Attribute) or func.attr not in LEVELS:
        return False
    owner = func.value
    name = owner.attr if isinstance(owner, ast.Attribute) else getattr(owner, "id", "")
    return "log" in name.lower()


def _names_in(node: ast.AST) -> set[str]:
    """Return the variable and attribute names *node* reads, however deep inside it."""
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            names.add(child.id)
        elif isinstance(child, ast.Attribute):
            names.add(child.attr)
    return names


def _words_of(node: ast.AST, name: str) -> bool:
    """Return whether *node* is the words of the error *name*: itself, ``str()`` of it, or an f-string.

    ``kind_of(exc)`` is not: it names the kind.  Neither is reading the error to classify it, as
    ``error.errors()`` of a schema error does.
    """
    if isinstance(node, ast.Name):
        return node.id == name
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "str":
        return any(_words_of(argument, name) for argument in node.args)
    if isinstance(node, ast.JoinedStr):
        return any(
            _words_of(value.value, name)
            for value in node.values
            if isinstance(value, ast.FormattedValue)
        )
    return False


def _handler_findings(source: str) -> list[str]:
    """Return ``what@line`` for every log line that passes the error an ``except`` caught.

    ``except OSError as exc:`` hands the line an object whose ``str()`` is the words of a foreign
    error — a pydantic ``ValidationError`` quotes its input in them, a server's error echoes the
    request.  The line passes ``kind_of(exc)``, or the error goes to ``log_failure`` / ``log_once``
    where it is handled, which word it themselves.
    """
    found: list[str] = []
    for handler in ast.walk(ast.parse(source)):
        if not isinstance(handler, ast.ExceptHandler) or handler.name is None:
            continue
        for node in ast.walk(handler):
            if not isinstance(node, ast.Call) or not _is_logger_call(node):
                continue
            arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
            if any(_words_of(argument, handler.name) for argument in arguments):
                found.append(f"{handler.name}@{node.lineno}")
    return found


def _writes_the_error(keyword: ast.keyword) -> bool:
    """Return whether *keyword* asks for the traceback, whose last line is the error's words."""
    if keyword.arg != "exc_info":
        return False
    return not (isinstance(keyword.value, ast.Constant) and not keyword.value.value)


def _findings(source: str) -> list[str]:
    """Return ``what@line`` for every forbidden value or ``.exception`` of a log line in *source*."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call) or not _is_logger_call(node):
            continue
        if isinstance(node.func, ast.Attribute) and node.func.attr == "exception":
            found.append(f"exception@{node.lineno}")
        if any(_writes_the_error(keyword) for keyword in node.keywords):
            found.append(f"exc_info@{node.lineno}")
        arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
        for name in sorted(FORBIDDEN & set().union(*map(_names_in, arguments))):
            found.append(f"{name}@{node.lineno}")
    return found


@pytest.mark.rule("No_Log_Line_Holds_A_Text")
def test_a_log_line_that_passes_the_text_of_a_document_is_a_finding() -> None:
    """
    Given  log lines that pass a document's text, a prompt, an answer and an access key, by
           keyword, by position, inside an f-string and in a format call, one ``.exception`` and
           two that ask for the traceback with ``exc_info``
    When   the source is scanned
    Then   each of them is a finding
    """
    source = (
        "def f(self, text, prompt, api_key, answer):\n"
        '    _logger.warning("%s", text=text)\n'
        '    _logger.debug("prompt", prompt=prompt)\n'
        '    LOG.error("key", api_key=api_key)\n'
        '    _logger.debug("rejected %s", answer)\n'
        '    _logger.info(f"read {self.reading}")\n'
        '    _logger.info("{}".format(text))\n'
        '    _logger.exception("failed")\n'
        '    _logger.debug("failed", exc_info=True)\n'
        '    _logger.warning("failed", exc_info=error)\n'
    )

    assert sorted(_findings(source)) == [
        "answer@5",
        "api_key@4",
        "exc_info@10",
        "exc_info@9",
        "exception@8",
        "prompt@3",
        "reading@6",
        "text@2",
        "text@7",
    ]


def test_other_arguments_a_log_line_takes_are_no_finding() -> None:
    """
    Given  log lines that pass a file name, a stage name, the kind of an exception and
           ``exc_info=False``
    When   the source is scanned
    Then   nothing is found
    """
    source = (
        "def f(self, name, stage, exc):\n"
        '    _logger.warning("%s failed in %s", name, stage)\n'
        '    _logger.error("%s: %s", name, type(exc).__name__)\n'
        '    _logger.warning("%s failed", name, exc_info=False)\n'
        "    logging.basicConfig(level=logging.WARNING)\n"
        "    other.status(name)\n"
    )

    assert _findings(source) == []


@pytest.mark.rule("No_Log_Line_Holds_A_Text")
def test_no_log_line_in_the_app_passes_text_a_prompt_or_a_key() -> None:
    """
    Given  every module of the app
    When   its log lines are scanned for the forbidden arguments
    Then   there are none
    """
    found = [
        f"{path.relative_to(repo_root())}:{line}"
        for path in sorted((repo_root() / SCANNED).rglob("*.py"))
        for line in _findings(path.read_text(encoding="utf-8"))
    ]

    assert not found, "A log line leaves the app; keep the text out of it:\n" + "\n".join(found)


@pytest.mark.rule("No_Log_Line_Holds_A_Text")
def test_a_log_line_that_passes_the_caught_error_is_a_finding() -> None:
    """
    Given  log lines inside an ``except`` that pass the caught error itself, ``str()`` of it, an
           f-string holding it, ``type()`` of it and ``kind_of()`` of it
    When   the source is scanned
    Then   only the error itself, its str() and the f-string are findings
    """
    source = (
        "def f(logger, path):\n"
        "    try:\n"
        "        path.unlink()\n"
        "    except OSError as exc:\n"
        '        logger.warning("cannot delete %s: %s", path, exc)\n'
        '        logger.warning("cannot delete: %s", str(exc))\n'
        '        logger.info(f"cannot delete: {exc}")\n'
        '        logger.debug("%s", type(exc).__name__)\n'
        '        logger.warning("cannot delete: %s", kind_of(exc))\n'
    )

    assert sorted(_handler_findings(source)) == ["exc@5", "exc@6", "exc@7"]


def test_no_log_line_in_the_app_passes_the_error_an_except_caught() -> None:
    """
    Given  every module of the app
    When   its log lines inside an ``except`` are scanned for the caught error
    Then   there are none: the line names the kind, and ``log_failure`` words the error
    """
    found = [
        f"{path.relative_to(repo_root())}:{line}"
        for path in sorted((repo_root() / SCANNED).rglob("*.py"))
        for line in _handler_findings(path.read_text(encoding="utf-8"))
    ]

    assert not found, (
        "A caught error's own words can quote a document; pass kind_of(error):\n" + "\n".join(found)
    )
