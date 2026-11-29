"""Extract Given/When/Then test specifications from tagged pytest test functions.

Scans test files for functions decorated with @pytest.mark.use_case("UC_NAME"),
extracts their Given/When/Then docstrings, and emits a structured RST page
grouped by use case name.  A file without a tag is skipped, so the caller can
hand in every test file of the suite.  When TRLC use-cases files are supplied
via --use-cases (once per file), each section also includes the use-case
description, under the title of the TRLC section that holds it.

Usage:
    python tools/extract_test_specs.py [test_file ...] --output path/to/test_specs.rst
    python tools/extract_test_specs.py [test_file ...] --output path/to/test_specs.rst \\
        --use-cases docs/requirements/use_cases.trlc \\
        --use-cases docs/requirements/evaluation_tools.trlc
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
import sys
import textwrap

# ---------------------------------------------------------------------------
# TRLC use cases
# ---------------------------------------------------------------------------

_SECTION = re.compile(r'section\s+"([^"]+)"\s*\{')
_USE_CASE_BLOCK = re.compile(r"UseCase\s+(\w+)\s*\{([^}]*)\}", re.DOTALL)
_TRIPLE_DESCRIPTION = re.compile(r"description\s*=\s*'''(.*?)'''", re.DOTALL)
_SINGLE_DESCRIPTION = re.compile(r'description\s*=\s*"(.*?)"', re.DOTALL)


@dataclass(frozen=True)
class UseCase:
    """A UseCase of a TRLC file: its name, the section that holds it, its description."""

    name: str
    section: str
    description: str


def _section_at(sections: list[tuple[int, str]], offset: int) -> str:
    """Return the title of the last section that opens before *offset*."""
    title = ""
    for start, name in sections:
        if start > offset:
            break
        title = name
    return title


def _description(body: str) -> str:
    """Return the description of a UseCase block as one paragraph."""
    match = _TRIPLE_DESCRIPTION.search(body) or _SINGLE_DESCRIPTION.search(body)
    if match is None:
        return ""
    # Dedent and collapse internal whitespace to a single paragraph.
    cleaned = textwrap.dedent(match.group(1)).strip()
    return re.sub(r"\s*\n\s*", " ", cleaned)


def parse_use_cases(paths: list[Path]) -> dict[str, UseCase]:
    """Return {use_case_name: UseCase} for the TRLC files in *paths*, in file order.

    A file that cannot be read is left out with a warning; the others still count.

    Raises:
        ValueError: when two blocks name the same use case.
    """
    found: dict[str, UseCase] = {}
    where: dict[str, Path] = {}
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            print(f"warning: cannot read {path}: {exc}", file=sys.stderr)
            continue
        sections = [(match.start(), match.group(1)) for match in _SECTION.finditer(text)]
        for block in _USE_CASE_BLOCK.finditer(text):
            name = block.group(1)
            if name in where:
                raise ValueError(f"UseCase {name} is defined in {where[name]} and in {path}")
            where[name] = path
            found[name] = UseCase(
                name=name,
                section=_section_at(sections, block.start()),
                description=_description(block.group(2)),
            )
    return found


# ---------------------------------------------------------------------------
# Test-spec collection
# ---------------------------------------------------------------------------


def _use_case_name(decorator: ast.expr) -> str | None:
    """Return the use_case argument string if *decorator* is @pytest.mark.use_case(...)."""
    if not isinstance(decorator, ast.Call):
        return None
    func = decorator.func
    if (
        isinstance(func, ast.Attribute)
        and func.attr == "use_case"
        and isinstance(func.value, ast.Attribute)
        and func.value.attr == "mark"
    ):
        if decorator.args and isinstance(decorator.args[0], ast.Constant):
            return str(decorator.args[0].value)
    return None


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def tagged_use_cases(paths: list[Path]) -> list[tuple[str, int, str]]:
    """Return (file, line, use case name) for every use_case tag of the test functions."""
    found: list[tuple[str, int, str]] = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, _FUNCTIONS):
                continue
            for decorator in node.decorator_list:
                name = _use_case_name(decorator)
                if name is not None:
                    found.append((str(path), decorator.lineno, name))
    return found


def _parse_gwt(docstring: str) -> tuple[str, str, str]:
    """Extract Given/When/Then lines from a docstring."""
    given = when = then = ""
    for line in docstring.splitlines():
        stripped = line.strip()
        if stripped.startswith("Given"):
            given = stripped[len("Given") :].strip()
        elif stripped.startswith("When"):
            when = stripped[len("When") :].strip()
        elif stripped.startswith("Then"):
            then = stripped[len("Then") :].strip()
    return given, when, then


def collect_specs(test_files: list[Path]) -> dict[str, list[tuple[str, str, str, str]]]:
    """Return {use_case_name: [(func_name, given, when, then), ...]} from *test_files*."""
    specs: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    for path in test_files:
        try:
            source = path.read_text(encoding="utf-8")
        except OSError as exc:
            print(f"warning: cannot read {path}: {exc}", file=sys.stderr)
            continue
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            print(f"warning: syntax error in {path}: {exc}", file=sys.stderr)
            continue
        for node in ast.walk(tree):
            if not isinstance(node, _FUNCTIONS):
                continue
            if not node.name.startswith("test_"):
                continue
            for dec in node.decorator_list:
                uc = _use_case_name(dec)
                if uc is None:
                    continue
                raw_doc = ast.get_docstring(node) or ""
                doc = textwrap.dedent(raw_doc).strip()
                given, when, then = _parse_gwt(doc)
                specs[uc].append((node.name, given, when, then))
    return dict(specs)


# ---------------------------------------------------------------------------
# RST renderer
# ---------------------------------------------------------------------------


def _underline(text: str, char: str) -> str:
    return char * len(text)


def _human_name(use_case_id: str) -> str:
    """Convert 'Batch_OCR_Processing' → 'Batch OCR Processing'."""
    return use_case_id.replace("_", " ")


def _buckets(
    specs: dict[str, list[tuple[str, str, str, str]]], use_cases: dict[str, UseCase]
) -> list[tuple[str, list[str]]]:
    """Return [(section title, its use cases)] in TRLC order; untitled ones come last."""
    sections: dict[str, list[str]] = {}
    untitled: list[str] = []
    for use_case in use_cases.values():
        if use_case.section:
            sections.setdefault(use_case.section, [])
    for name in specs:
        section = use_cases[name].section if name in use_cases else ""
        if section:
            sections[section].append(name)
        else:
            untitled.append(name)
    groups = [(title, names) for title, names in sections.items() if names]
    if untitled:
        groups.append(("", untitled))
    return groups


def render_rst(
    specs: dict[str, list[tuple[str, str, str, str]]],
    use_cases: dict[str, UseCase] | None = None,
) -> str:
    title = "Test Specifications"
    lines: list[str] = [
        _underline(title, "="),
        title,
        _underline(title, "="),
        "",
        "This page lists all automated test cases that verify the application's "
        "functional requirements. Tests are grouped by the requirement they cover. "
        "Each entry shows the test scenario in Given / When / Then form.",
        "",
    ]

    for section, names in _buckets(specs, use_cases or {}):
        if section:
            lines += [section, _underline(section, "="), ""]
        for uc_id in sorted(names):
            human = _human_name(uc_id)
            lines += [human, _underline(human, "-"), ""]

            # Include the requirement description when available.
            description = use_cases[uc_id].description if use_cases and uc_id in use_cases else ""
            if description:
                lines += [f"*{description}*", ""]

            for func_name, given, when, then in specs[uc_id]:
                # Use a definition-list style: term on its own line, body indented.
                lines.append(f"**{func_name}**")
                lines.append("")
                if given:
                    lines.append(f"   :Given: {given}")
                if when:
                    lines.append(f"   :When: {when}")
                if then:
                    lines.append(f"   :Then: {then}")
                lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="Test source files to scan")
    parser.add_argument("--output", type=Path, required=True, help="Output RST file path")
    parser.add_argument(
        "--use-cases",
        type=Path,
        action="append",
        default=[],
        metavar="TRLC_FILE",
        help="a TRLC file, once per file; each section includes its use cases' descriptions",
    )
    args = parser.parse_args(argv)

    try:
        use_cases = parse_use_cases(args.use_cases)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    specs = collect_specs(args.files)
    rst = render_rst(specs, use_cases)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rst, encoding="utf-8")
    print(f"Wrote {len(specs)} use-case section(s) to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
