"""Find the colours, text styles and widget looks written at a call site.

Two modules hold the GUI's look: ``gui/_theme.py`` for a colour, a font size and a widget's
stylesheet, and ``gui/_html.py`` for the words of a ``style`` attribute in rich text.  Every other
module names a role or a tone.  This module is the checklist for getting there and the source of
the ratchet test's allowlist: it parses a module with ``ast`` and reports every colour a string
literal holds — a hex value, an ``rgb()``, a name after ``color:`` — every ``font-size`` and every
``color``, ``background`` or ``font-weight`` declaration there, every ``QColor`` built from a
number or a name (``QColor.from…`` included), every colour out of Qt's own list, every name that
only renames a value of the theme (a module-level name or ``from ._theme import``), every
``QFont`` built with a size, every role or tone set as a property, and every call to
``setStyleSheet``, ``setPointSize``, ``setPointSizeF`` and ``setPixelSize``.

Run it as a program to write the CSV::

    bazel run //tools/style:inventory -- --out style.csv
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Iterable, Iterator
import csv
from dataclasses import dataclass
import os
from pathlib import Path
import re
import sys

#: The modules whose look a teacher sees, relative to the repository root.
SCANNED: tuple[str, ...] = (
    "teachers_teammate/gui",
    "teachers_teammate/texts",
)

COLOUR = "colour"
FONT_SIZE = "font-size"
DECLARATION = "declaration"
STYLESHEET = "stylesheet"
FONT = "font"
ALIAS = "alias"

#: The modules a look may be written in, and the kinds each may hold; the rest of the GUI names
#: what they define.  The theme holds everything; ``_html`` words a ``style`` attribute.
HOMES: dict[str, frozenset[str]] = {
    "teachers_teammate/gui/_theme.py": frozenset(
        {COLOUR, FONT_SIZE, DECLARATION, STYLESHEET, FONT, ALIAS}
    ),
    "teachers_teammate/gui/_html.py": frozenset({COLOUR, FONT_SIZE, DECLARATION}),
}

#: The calls that set a widget's look, by kind: a stylesheet, and a font size in a ``QFont``.
_CALLS: dict[str, str] = {
    "setStyleSheet": STYLESHEET,
    "setPointSize": FONT,
    "setPointSizeF": FONT,
    "setPixelSize": FONT,
}

#: A colour as QSS, HTML and ``QColor`` write it: 3, 4, 6 or 8 hex digits.
_HEX = re.compile(r"#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3,4})\b")

#: Qt's own colours, as ``Qt.white`` names them; ``transparent`` names none.
_QT_COLOURS = frozenset(
    {
        "black",
        "white",
        "red",
        "darkRed",
        "green",
        "darkGreen",
        "blue",
        "darkBlue",
        "cyan",
        "darkCyan",
        "magenta",
        "darkMagenta",
        "yellow",
        "darkYellow",
        "gray",
        "darkGray",
        "lightGray",
        "color0",
        "color1",
    }
)

#: The properties :func:`gui._theme.set_role` sets; nothing else may set them.
_ROLE_PROPERTIES = frozenset({"role", "tone"})

#: A colour as CSS writes one, in ``rgb()`` or ``rgba()``.
_RGB = re.compile(r"rgba?\([^)]*\)")

#: A declaration that colours something, and the name it gives it: ``color: red``.  It counts only
#: where a declaration starts — a stretch of a stylesheet, a ``style`` attribute — so a sentence
#: that mentions a background is no colour.
_NAMED = re.compile(
    r"(?:^|style\s*=\s*[\"']|[{;])\s*"
    r"((?:color|background|background-color)\s*:\s*([A-Za-z][\w-]*))(?=\s*[;}\"']|$)"
)

#: The values of such a declaration that name no colour of their own.
_NOT_A_COLOUR = frozenset({"transparent", "none", "palette", "inherit"})

#: A declaration that colours or weights something, wherever a declaration starts.  A name that
#: only fills the declaration in is no colour: the declaration itself is what a call site may not
#: write, whatever its value.
_DECLARATION = re.compile(
    r"(?:^|style\s*=\s*[\"']|[{;])\s*"
    r"((?:color|background|background-color|font-weight)\s*:\s*[^;\"'\n]*)"
    r"(?=\s*[;}\"']|$)"
)

#: A size in a stylesheet, whatever follows it: an f-string placeholder included.
_FONT_SIZE = re.compile(r"font-size\s*:[^;\"'\n]*")

#: What the ratchet tolerates, with the reason it may stay: ``(path, function, finding)``
#: triples.  A size the teacher chooses is not a style of the theme; the function is named so the
#: exemption covers that one call and no other in the module.
EXEMPT: dict[tuple[str, str, str], str] = {
    (
        "teachers_teammate/gui/check/_text_views.py",
        "_text_font",
        "setPointSize",
    ): "the teacher's reading size in the Check tab, which the zoom sets",
}


@dataclass(frozen=True, order=True)
class Finding:
    """One colour, font size or stylesheet written outside the theme, as the ratchet sees it."""

    path: str
    line: int
    sink: str
    kind: str
    text: str
    """The finding as the allowlist names it: the colour, the size or the call."""
    function: str = ""
    """The function around a call, as the exemption names it; empty for a literal."""


def _call_name(func: ast.expr) -> str:
    """Return the last component of the callee of a call."""
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _literals(node: ast.AST) -> Iterator[tuple[int, str]]:
    """Yield the line and text of every string literal of *node*, f-string parts included."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.Constant):
            if isinstance(child.value, str):
                yield child.lineno, child.value
        elif isinstance(child, ast.JoinedStr):
            for part in child.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    yield part.lineno, part.value
        else:
            yield from _literals(child)


def _named_colours(text: str) -> Iterator[str]:
    """Yield each declaration of *text* that colours something with a name."""
    for declaration in _NAMED.finditer(text):
        if declaration.group(2).lower() in _NOT_A_COLOUR:
            continue
        yield " ".join(declaration.group(1).split())


def _declarations(text: str) -> Iterator[str]:
    """Yield each declaration of *text* that colours or weights something."""
    for declaration in _DECLARATION.finditer(text):
        yield " ".join(declaration.group(1).split())


def _literal_findings(path: str, tree: ast.Module) -> Iterator[Finding]:
    """Yield the colours and the font sizes a string literal holds."""
    for line, text in _literals(tree):
        for colour in _HEX.findall(text):
            yield Finding(path, line, "literal", COLOUR, colour.lower())
        for colour in _RGB.findall(text):
            yield Finding(path, line, "literal", COLOUR, " ".join(colour.split()))
        named = set(_named_colours(text))
        for declaration in named:
            yield Finding(path, line, "literal", COLOUR, declaration)
        for declaration in _declarations(text):
            if declaration not in named:
                yield Finding(path, line, "literal", DECLARATION, declaration)
        for size in _FONT_SIZE.findall(text):
            yield Finding(path, line, "literal", FONT_SIZE, " ".join(size.split()))


def _theme_value(node: ast.expr) -> str | None:
    """Return the name of the theme value *node* only renames, or ``None``."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return node.attr if node.value.id == "_theme" else None
    if isinstance(node, ast.Call) and _call_name(node.func) == "QColor" and len(node.args) == 1:
        return _theme_value(node.args[0])
    return None


def _assigned_names(node: ast.Assign | ast.AnnAssign) -> Iterator[str]:
    """Yield the plain names *node* binds."""
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    for target in targets:
        if isinstance(target, ast.Name):
            yield target.id


def _is_qcolor_factory(func: ast.expr) -> bool:
    """Return whether *func* is ``QColor.fromRgb`` or another ``QColor.from…``."""
    return (
        isinstance(func, ast.Attribute)
        and func.attr.startswith("from")
        and isinstance(func.value, ast.Name)
        and func.value.id == "QColor"
    )


def _colour_value_findings(path: str, tree: ast.Module) -> Iterator[Finding]:
    """Yield the colours built from a number or a name, and the ones Qt's own list holds."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if _is_qcolor_factory(node.func):
                yield Finding(path, node.lineno, "QColor", COLOUR, ast.unparse(node))
                continue
            if _call_name(node.func) != "QColor" or not node.args:
                continue
            first = node.args[0]
            if isinstance(first, ast.Constant) and not _HEX.match(str(first.value)):
                yield Finding(path, node.lineno, "QColor", COLOUR, ast.unparse(node))
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "GlobalColor"
        ):
            yield Finding(path, node.lineno, "Qt.GlobalColor", COLOUR, ast.unparse(node))
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "Qt"
            and node.attr in _QT_COLOURS
        ):
            yield Finding(path, node.lineno, "Qt", COLOUR, ast.unparse(node))


def _font_findings(path: str, tree: ast.Module) -> Iterator[Finding]:
    """Yield each ``QFont`` built with a size: a family and a size, or ``pointSize=``."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _call_name(node.func) != "QFont":
            continue
        sized = len(node.args) >= 2 or any(word.arg == "pointSize" for word in node.keywords)
        if sized:
            yield Finding(path, node.lineno, "QFont", FONT, ast.unparse(node))


def _role_property_findings(path: str, tree: ast.Module) -> Iterator[Finding]:
    """Yield each role or tone set as a property, past the checks of ``set_role``."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _call_name(node.func) != "setProperty":
            continue
        name = node.args[0] if node.args else None
        if isinstance(name, ast.Constant) and name.value in _ROLE_PROPERTIES:
            yield Finding(
                path, node.lineno, "setProperty", STYLESHEET, f"setProperty({name.value!r})"
            )


def _alias_findings(path: str, tree: ast.Module) -> Iterator[Finding]:
    """Yield the names that only rename a value of the theme: bound at module level or imported."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[-1] == "_theme":
            for alias in node.names:
                name = alias.asname or alias.name
                yield Finding(path, node.lineno, name, ALIAS, name)
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        if node.value is None or _theme_value(node.value) is None:
            continue
        for name in _assigned_names(node):
            yield Finding(path, node.lineno, name, ALIAS, name)


def _calls_with_function(node: ast.AST, function: str = "") -> Iterator[tuple[str, ast.Call]]:
    """Yield each call under *node* with the name of the function around it."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield from _calls_with_function(child, child.name)
        elif isinstance(child, ast.Call):
            yield function, child
            yield from _calls_with_function(child, function)
        else:
            yield from _calls_with_function(child, function)


def _call_findings(path: str, tree: ast.Module) -> Iterator[Finding]:
    """Yield the look-setting calls of *tree*, each with the function it sits in."""
    for function, node in _calls_with_function(tree):
        name = _call_name(node.func)
        kind = _CALLS.get(name)
        if kind is not None:
            yield Finding(path, node.lineno, name, kind, name, function)


def scan_source(source: str, *, path: str) -> list[Finding]:
    """Return every finding in *source*, in line order, the exempt ones dropped."""
    tree = ast.parse(source, filename=path)
    findings = [
        *_literal_findings(path, tree),
        *_colour_value_findings(path, tree),
        *_font_findings(path, tree),
        *_role_property_findings(path, tree),
        *_alias_findings(path, tree),
        *_call_findings(path, tree),
    ]
    return sorted(finding for finding in findings if _is_finding(finding))


def _is_finding(finding: Finding) -> bool:
    """Return whether a teacher's look is written here: not a home, not exempt."""
    homes = HOMES.get(finding.path)
    if homes is not None and finding.kind in homes:
        return False
    return (finding.path, finding.function, finding.text) not in EXEMPT


def scanned_files(root: Path) -> list[Path]:
    """Return every module the inventory reads, the homes among them."""
    return [path for entry in SCANNED for path in sorted((root / entry).rglob("*.py"))]


def scan_file(path: Path, *, root: Path) -> list[Finding]:
    """Return the findings of one module, with *path* made relative to *root*."""
    relative = path.relative_to(root).as_posix()
    return scan_source(path.read_text(encoding="utf-8"), path=relative)


def scan(root: Path) -> list[Finding]:
    """Return every finding under *root*."""
    findings: list[Finding] = []
    for path in scanned_files(root):
        findings.extend(scan_file(path, root=root))
    return findings


def write_csv(findings: Iterable[Finding], out: Path) -> None:
    """Write *findings* as the migration checklist."""
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "line", "sink", "class", "text"])
        for finding in findings:
            writer.writerow([finding.path, finding.line, finding.sink, finding.kind, finding.text])


def output_path(out: Path) -> Path:
    """Return where to write *out*: a relative path is the folder the command was started in.

    ``bazel run`` changes into the runfiles, which are no place for a file anyone looks for.
    """
    if out.is_absolute():
        return out
    return Path(os.environ.get("BUILD_WORKING_DIRECTORY", Path.cwd())) / out


def main(argv: list[str] | None = None) -> int:
    """Write the inventory CSV; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="the repository root")
    parser.add_argument("--out", type=Path, default=Path("style.csv"), help="the CSV to write")
    arguments = parser.parse_args(argv)
    findings = scan(arguments.root)
    out = output_path(arguments.out)
    write_csv(findings, out)
    print(f"{len(findings)} findings in {len({f.path for f in findings})} files → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
