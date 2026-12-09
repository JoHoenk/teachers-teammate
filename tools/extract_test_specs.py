"""Extract Given/When/Then test specifications from tagged pytest test functions.

Scans test files for functions decorated with @pytest.mark.criterion("CRITERION_NAME"),
@pytest.mark.use_case("UC_NAME") or @pytest.mark.rule("RULE_NAME"), extracts their
Given/When/Then docstrings, and emits a structured RST page grouped by use case and by rule.  A
file without a tag is skipped, so the caller can hand in every test file of the suite.  When TRLC
files are supplied via --use-cases and --rules (once per file), each section also includes the
description, under the title of the TRLC section that holds it.

A use case with criteria lists each of them with its tests and walkthrough steps; one without
either reads **open**.  A use case without criteria lists the tests that carry its name.

The counts it prints name, per criterion, use case and rule, the tests that carry the tag in each
folder of ``tests/`` and the steps of the journeys that name it, as ``<journey>/<step>``.

Usage:
    python tools/extract_test_specs.py [test_file ...] --output path/to/test_specs.rst
    python tools/extract_test_specs.py [test_file ...] --output path/to/test_specs.rst \\
        --use-cases docs/requirements/use_cases.trlc \\
        --use-cases docs/requirements/evaluation_tools.trlc \\
        --rules docs/requirements/rules.trlc \\
        --walkthrough tests/e2e/_journey_teacher.py \\
        --walkthrough tests/e2e/_journey_upgrade.py   # once per journey module
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys
import textwrap

# ---------------------------------------------------------------------------
# TRLC requirements
# ---------------------------------------------------------------------------

_SECTION = re.compile(r'section\s+"([^"]+)"\s*\{')
#: A block's body up to its closing brace; a brace inside a string does not close it.
_BODY = r"""((?:'''.*?'''|"(?:\\.|[^"\\])*"|'(?!'')|[^}"'])*)"""
_USE_CASE_BLOCK = re.compile(rf"UseCase\s+(\w+)\s*\{{{_BODY}\}}", re.DOTALL)
_RULE_BLOCK = re.compile(rf"Rule\s+(\w+)\s*\{{{_BODY}\}}", re.DOTALL)
_CRITERION_BLOCK = re.compile(rf"Criterion\s+(\w+)\s*\{{{_BODY}\}}", re.DOTALL)
_TRIPLE_DESCRIPTION = re.compile(r"description\s*=\s*'''(.*?)'''", re.DOTALL)
_SINGLE_DESCRIPTION = re.compile(r'description\s*=\s*"(.*?)"', re.DOTALL)
_OF_USE_CASE = re.compile(r"\buse_case\s*=\s*(\w+)")


@dataclass(frozen=True)
class UseCase:
    """A UseCase of a TRLC file: its name, the section that holds it, its description."""

    name: str
    section: str
    description: str


@dataclass(frozen=True)
class Rule:
    """A Rule of a TRLC file: the product promise every use case has to keep."""

    name: str
    section: str
    description: str


@dataclass(frozen=True)
class Criterion:
    """One thing a use case promises, as a test names it."""

    name: str
    use_case: str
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
    """Return the description of a TRLC block as one paragraph."""
    match = _TRIPLE_DESCRIPTION.search(body) or _SINGLE_DESCRIPTION.search(body)
    if match is None:
        return ""
    # Dedent and collapse internal whitespace to a single paragraph.
    cleaned = textwrap.dedent(match.group(1)).strip()
    return re.sub(r"\s*\n\s*", " ", cleaned)


def _blocks(paths: list[Path], pattern: re.Pattern[str]) -> list[tuple[str, str, str]]:
    """Return ``(name, section, block body)`` for every block of *pattern*, in file order.

    A file that cannot be read is left out with a warning; the others still count.

    Raises:
        ValueError: when two blocks name the same object.
    """
    found: list[tuple[str, str, str]] = []
    where: dict[str, Path] = {}
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            print(f"warning: cannot read {path}: {exc}", file=sys.stderr)
            continue
        sections = [(match.start(), match.group(1)) for match in _SECTION.finditer(text)]
        for block in pattern.finditer(text):
            name = block.group(1)
            if name in where:
                raise ValueError(f"{name} is defined in {where[name]} and in {path}")
            where[name] = path
            found.append((name, _section_at(sections, block.start()), block.group(2)))
    return found


def parse_use_cases(paths: list[Path]) -> dict[str, UseCase]:
    """Return {use_case_name: UseCase} for the TRLC files in *paths*, in file order."""
    return {
        name: UseCase(name=name, section=section, description=_description(body))
        for name, section, body in _blocks(paths, _USE_CASE_BLOCK)
    }


def parse_rules(paths: list[Path]) -> dict[str, Rule]:
    """Return {rule_name: Rule} for the TRLC files in *paths*, in file order."""
    return {
        name: Rule(name=name, section=section, description=_description(body))
        for name, section, body in _blocks(paths, _RULE_BLOCK)
    }


def parse_criteria(paths: list[Path]) -> dict[str, Criterion]:
    """Return {criterion_name: Criterion} for the TRLC files in *paths*, in file order."""
    found: dict[str, Criterion] = {}
    for name, _section, body in _blocks(paths, _CRITERION_BLOCK):
        owner = _OF_USE_CASE.search(body)
        found[name] = Criterion(
            name=name,
            use_case=owner.group(1) if owner else "",
            description=_description(body),
        )
    return found


def _assigned(node: ast.stmt) -> ast.expr | None:
    """Return the value a module-level assignment of *node* writes, ``None`` for anything else."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        return node.value
    if isinstance(node, ast.AnnAssign) and node.value is not None:
        return node.value
    return None


def _target_of(node: ast.stmt) -> ast.expr | None:
    """Return what a module-level assignment writes to, ``None`` for anything else."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        return node.targets[0]
    if isinstance(node, ast.AnnAssign):
        return node.target
    return None


#: The step tuples of a journey: the teacher's, the proofreading ones, the platform ones, the
#: upgrade's.
_STEP_TUPLES = ("STEPS", "PROOFREADING_STEPS", "PLATFORM_STEPS", "UPGRADE_STEPS")


def walkthrough_steps(path: Path) -> set[str]:
    """Return the name of every step the journey module *path* defines."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in tree.body:
        value = _assigned(node)
        if value is None or getattr(_target_of(node), "id", "") not in _STEP_TUPLES:
            continue
        for item in getattr(value, "elts", ()):
            first = getattr(item, "elts", [])
            if first and isinstance(first[0], ast.Constant):
                names.add(str(first[0].value))
    return names


def parse_walkthrough(path: Path) -> dict[str, list[str]]:
    """Return ``{step name: the criteria it names}`` from a journey's CRITERIA mapping.

    A journey module imports Qt and the app, so it is read rather than imported.

    Raises:
        ValueError: when the file holds no CRITERIA mapping of names.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        value = _assigned(node)
        if value is None or getattr(_target_of(node), "id", "") != "CRITERIA":
            continue
        mapping: dict[str, list[str]] = {}
        for step, names in ast.literal_eval(value).items():
            mapping[str(step)] = [str(name) for name in names]
        return mapping
    raise ValueError(f"{path} holds no CRITERIA mapping")


def journey_of(path: Path) -> str:
    """Return the journey a module stands for: ``_journey_teacher.py`` is ``teacher``."""
    return path.stem.removeprefix("_journey_")


def journey_steps(paths: Sequence[Path]) -> set[str]:
    """Return every step of the journey modules *paths* as ``<journey>/<step>``.

    Steps of two journeys may share a name (``start``, ``log``), so a step is known by its journey.
    """
    return {f"{journey_of(path)}/{step}" for path in paths for step in walkthrough_steps(path)}


def parse_journeys(paths: Sequence[Path]) -> dict[str, list[str]]:
    """Return ``{<journey>/<step>: the criteria it names}`` from the journey modules *paths*."""
    return {
        f"{journey_of(path)}/{step}": names
        for path in paths
        for step, names in parse_walkthrough(path).items()
    }


# ---------------------------------------------------------------------------
# Test-spec collection
# ---------------------------------------------------------------------------


def _mark_name(decorator: ast.expr, marker: str) -> str | None:
    """Return the string argument if *decorator* is ``@pytest.mark.<marker>(...)``."""
    if not isinstance(decorator, ast.Call):
        return None
    func = decorator.func
    if (
        isinstance(func, ast.Attribute)
        and func.attr == marker
        and isinstance(func.value, ast.Attribute)
        and func.value.attr == "mark"
    ):
        if decorator.args and isinstance(decorator.args[0], ast.Constant):
            return str(decorator.args[0].value)
    return None


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def tagged(paths: list[Path], marker: str) -> list[tuple[str, int, str]]:
    """Return (file, line, name) for every ``@pytest.mark.<marker>`` of the test functions."""
    found: list[tuple[str, int, str]] = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, _FUNCTIONS):
                continue
            for decorator in node.decorator_list:
                name = _mark_name(decorator, marker)
                if name is not None:
                    found.append((str(path), decorator.lineno, name))
    return found


def tagged_use_cases(paths: list[Path]) -> list[tuple[str, int, str]]:
    """Return (file, line, use case name) for every use_case tag of the test functions."""
    return tagged(paths, "use_case")


def tagged_rules(paths: list[Path]) -> list[tuple[str, int, str]]:
    """Return (file, line, rule name) for every rule tag of the test functions."""
    return tagged(paths, "rule")


@dataclass(frozen=True)
class TestSpec:
    """One tagged test: its function, the file it lives in, its Given/When/Then."""

    function: str
    path: str
    given: str
    when: str
    then: str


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


def collect_specs(test_files: list[Path], marker: str = "use_case") -> dict[str, list[TestSpec]]:
    """Return {name: [TestSpec, ...]} for the tests tagged with *marker* in *test_files*."""
    specs: dict[str, list[TestSpec]] = defaultdict(list)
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
            if not isinstance(node, _FUNCTIONS) or not node.name.startswith("test_"):
                continue
            for decorator in node.decorator_list:
                name = _mark_name(decorator, marker)
                if name is None:
                    continue
                doc = textwrap.dedent(ast.get_docstring(node) or "").strip()
                given, when, then = _parse_gwt(doc)
                specs[name].append(
                    TestSpec(
                        function=node.name,
                        path=str(path),
                        given=given,
                        when=when,
                        then=then,
                    )
                )
    return dict(specs)


def folder_of(path: str | Path) -> str:
    """Return the folder of *path* below ``tests/``, ``""`` when it is not in there."""
    parts = Path(path).parts
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "tests":
            rest = parts[index + 1 : -1]
            return rest[0] if rest else ""
    return ""


# ---------------------------------------------------------------------------
# RST renderer
# ---------------------------------------------------------------------------


def _underline(text: str, char: str) -> str:
    return char * len(text)


def _human_name(name: str) -> str:
    """Convert 'Batch_OCR_Processing' → 'Batch OCR Processing'."""
    return name.replace("_", " ")


@dataclass(frozen=True)
class _Part:
    """One half of the page: the requirement blocks, and the tagged tests that verify them."""

    title: str
    objects: Mapping[str, UseCase | Rule]
    specs: Mapping[str, list[TestSpec]]
    criteria: Mapping[str, list[Criterion]] = field(default_factory=dict)
    criterion_specs: Mapping[str, list[TestSpec]] = field(default_factory=dict)
    steps: Mapping[str, list[str]] = field(default_factory=dict)


def _buckets(objects: Mapping[str, UseCase | Rule], listed: list[str]):
    """Return [(section title, its names)] in TRLC order; the untitled ones come last."""
    sections: dict[str, list[str]] = {}
    untitled: list[str] = []
    for obj in objects.values():
        if obj.section:
            sections.setdefault(obj.section, [])
    for name in listed:
        section = objects[name].section if name in objects else ""
        if section:
            sections[section].append(name)
        else:
            untitled.append(name)
    groups = [(title, names) for title, names in sections.items() if names]
    if untitled:
        groups.append(("", untitled))
    return groups


def _criterion_lines(criterion: Criterion, part: _Part) -> list[str]:
    """Return the RST lines of one criterion: its sentence, then what verifies it."""
    lines = [f"``{criterion.name}``", "", criterion.description, ""]
    proofs = [
        f"* ``{folder_of(spec.path) or 'tests'}`` · **{spec.function}**"
        + (f" — Then {spec.then}" if spec.then else "")
        for spec in part.criterion_specs.get(criterion.name, [])
    ]
    proofs += [f"* journey step ``{step}``" for step in part.steps.get(criterion.name, [])]
    return lines + (proofs or ["**open**"]) + [""]


def _spec_lines(spec: TestSpec) -> list[str]:
    """Return the RST lines of one test, in Given / When / Then form."""
    lines = [f"**{spec.function}**", ""]
    for label, text in (("Given", spec.given), ("When", spec.when), ("Then", spec.then)):
        if text:
            lines.append(f"   :{label}: {text}")
    return [*lines, ""]


def _render_part(part: _Part) -> list[str]:
    """Return the RST lines of *part*: its title, then a block per listed requirement."""
    lines: list[str] = [part.title, _underline(part.title, "="), ""]
    listed = list(part.criteria) + [name for name in part.specs if name not in part.criteria]
    for section, names in _buckets(part.objects, listed):
        if section and section != part.title:
            lines += [section, _underline(section, "="), ""]
        for name in sorted(names):
            human = _human_name(name)
            lines += [human, _underline(human, "-"), ""]

            description = part.objects[name].description if name in part.objects else ""
            if description:
                lines += [f"*{description}*", ""]

            for criterion in part.criteria.get(name, []):
                lines += _criterion_lines(criterion, part)
            if name not in part.criteria:
                for spec in part.specs[name]:
                    lines += _spec_lines(spec)
    return lines


def render_rst(
    specs: dict[str, list[TestSpec]],
    use_cases: dict[str, UseCase] | None = None,
    rule_specs: dict[str, list[TestSpec]] | None = None,
    rules: dict[str, Rule] | None = None,
    criteria: dict[str, Criterion] | None = None,
    criterion_specs: dict[str, list[TestSpec]] | None = None,
    steps: dict[str, list[str]] | None = None,
) -> str:
    """Return the RST page of the tagged tests, grouped by their requirement."""
    title = "Test Specifications"
    lines: list[str] = [
        _underline(title, "="),
        title,
        _underline(title, "="),
        "",
        "This page lists the automated tests that verify the application's functional "
        "requirements. Each use case names its criteria, and each criterion the tests and "
        "walkthrough steps that verify it. A product rule lists its tests in "
        "Given / When / Then form.",
        "",
    ]
    by_use_case: dict[str, list[Criterion]] = defaultdict(list)
    for criterion in (criteria or {}).values():
        by_use_case[criterion.use_case].append(criterion)
    lines += _render_part(
        _Part(
            "Use Cases",
            use_cases or {},
            specs,
            criteria=by_use_case,
            criterion_specs=criterion_specs or {},
            steps=steps or {},
        )
    )
    if rules or rule_specs:
        lines += _render_part(_Part("Product Rules", rules or {}, rule_specs or {}))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Counts
# ---------------------------------------------------------------------------


def count_lines(
    names: list[str],
    specs: dict[str, list[TestSpec]],
    steps_of: dict[str, list[str]],
) -> list[str]:
    """Return one line per name in *names*: its test count per folder and its walkthrough steps."""
    lines: list[str] = []
    for name in names:
        folders = Counter(folder_of(spec.path) or "tests" for spec in specs.get(name, []))
        per_folder = ", ".join(f"{folder} {count}" for folder, count in sorted(folders.items()))
        steps = steps_of.get(name, [])
        line = f"  {name}: {per_folder or 'no test'}"
        if steps:
            line += f"; walkthrough: {', '.join(steps)}"
        lines.append(line)
    return lines


def steps_of(walkthrough: dict[str, list[str]]) -> dict[str, list[str]]:
    """Return the reverse of *walkthrough*: a requirement name → the steps that name it."""
    found: dict[str, list[str]] = defaultdict(list)
    for step, names in walkthrough.items():
        for name in names:
            found[name].append(step)
    return dict(found)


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
        help="a TRLC file, once per file; its use cases and their criteria",
    )
    parser.add_argument(
        "--rules",
        type=Path,
        action="append",
        default=[],
        metavar="TRLC_FILE",
        help="a TRLC file of product rules, once per file; adds the Product Rules part",
    )
    parser.add_argument(
        "--walkthrough",
        type=Path,
        action="append",
        default=[],
        metavar="FILE",
        help="a journey module, once per journey; its CRITERIA mapping names the steps that cover "
        "a criterion",
    )
    args = parser.parse_args(argv)

    try:
        use_cases = parse_use_cases(args.use_cases)
        criteria = parse_criteria(args.use_cases)
        rules = parse_rules(args.rules)
        walkthrough = parse_journeys(args.walkthrough)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    specs = collect_specs(args.files)
    criterion_specs = collect_specs(args.files, marker="criterion")
    rule_specs = collect_specs(args.files, marker="rule")
    steps = steps_of(walkthrough)
    rst = render_rst(specs, use_cases, rule_specs, rules, criteria, criterion_specs, steps)

    with_criteria = {criterion.use_case for criterion in criteria.values()}
    for title, names, tagged_specs in (
        ("criteria", list(criteria) or sorted(criterion_specs), criterion_specs),
        ("use cases", [name for name in use_cases or specs if name not in with_criteria], specs),
        ("rules", list(rules) or sorted(rule_specs), rule_specs),
    ):
        print(f"{title}:", file=sys.stderr)
        for line in count_lines(names, tagged_specs, steps):
            print(line, file=sys.stderr)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rst, encoding="utf-8")
    print(
        f"Wrote {len(criteria)} criteria, {len(specs)} use-case and {len(rule_specs)} rule "
        f"section(s) to {args.output}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
