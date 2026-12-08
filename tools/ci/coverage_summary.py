"""Line coverage per layer, read from the lcov reports the weekly coverage job writes.

The job measures twice: the whole suite, and the end-to-end set (``tests/integration`` and the
walks).  The first report says what any test reaches, the second what a teacher's flow reaches; a
module only the first reaches is where a refactor can change behaviour with the suite green.

The layers are the ones of ``docs/architecture.md``: a module under ``teachers_teammate/<layer>/``
belongs to that layer, and a module directly in ``teachers_teammate/`` is core.  The tables are what
the job puts into its summary.  No figure gates anything; only a report that is missing or has no
line reached fails the job.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
import sys

#: The app's package, which is what coverage measures.
PACKAGE = "teachers_teammate"

#: The layers, innermost first, as the folders under the package name them.
LAYERS = (
    "pkg",
    "domain",
    "texts",
    "core",
    "infrastructure",
    "application",
    "gui",
)

#: The layers whose unit-only modules the job names: where the policy and the window live.
DEEP = ("application", "gui")

#: How many of those modules the job names.
MODULES = 20

#: How the script is called.
USAGE = "usage: coverage_summary.py [--e2e <e2e.dat>] <all.dat>"


@dataclass(frozen=True)
class Layer:
    """One layer's lines: how many there are, any test reached, and a walk reached."""

    name: str
    found: int = 0
    hit: int = 0
    e2e: int = 0

    @property
    def share(self) -> float:
        """Return the covered share, ``0.0`` for a layer no line of which was measured."""
        return self.hit / self.found if self.found else 0.0


@dataclass(frozen=True)
class Module:
    """One module's lines: all, those any test reached, and those of them no walk did."""

    name: str
    found: int = 0
    hit: int = 0
    unit_only: int = 0


def layer_of(source: str) -> str:
    """Return the layer *source* belongs to: its folder under the package, or core."""
    parts = Path(source).parts
    if PACKAGE not in parts:
        return ""
    after = parts[parts.index(PACKAGE) + 1 :]
    if not after:
        return ""
    if len(after) == 1:
        return "core"
    return after[0] if after[0] in LAYERS else "core"


def records(lcov: str) -> Iterator[tuple[str, set[int], set[int]]]:
    """Yield ``(source, found, hit)`` for every file of the report: its lines by number."""
    source = ""
    found: set[int] = set()
    hit: set[int] = set()
    for line in lcov.splitlines():
        if line.startswith("SF:"):
            source, found, hit = line[3:], set(), set()
        elif line.startswith("DA:"):
            number, count = line[3:].split(",")[:2]
            found.add(int(number))
            if int(count):
                hit.add(int(number))
        elif line.startswith("end_of_record"):
            yield source, found, hit
            source = ""


def reached(lcov: str) -> dict[str, set[int]]:
    """Return ``source -> lines reached`` for every file the report holds."""
    return {source: hit for source, _, hit in records(lcov)}


def within(source: str) -> str:
    """Return *source* relative to the package, so a row reads the same in every report."""
    parts = Path(source).parts
    if PACKAGE not in parts:
        return source
    return "/".join(parts[parts.index(PACKAGE) + 1 :])


def summarize(lcov: str, e2e: str | None = None, order: Iterable[str] = LAYERS) -> list[Layer]:
    """Return one :class:`Layer` per layer of *order*, each with its lines summed.

    *e2e* is the report of the end-to-end set: a file it does not name was reached by no walk.
    """
    totals = {name: [0, 0, 0] for name in order}
    walked = reached(e2e) if e2e is not None else {}
    for source, found, hit in records(lcov):
        layer = layer_of(source)
        if layer in totals:
            totals[layer][0] += len(found)
            totals[layer][1] += len(hit)
            totals[layer][2] += len(walked.get(source, ()))
    return [Layer(name, *totals[name]) for name in order]


def unit_only_modules(
    all_tests: str, e2e: str, layers: Iterable[str] = DEEP, limit: int = MODULES
) -> list[Module]:
    """Return the *limit* modules of *layers* with the most lines only the unit tests reach.

    The more such lines, the more a refactor can change there with the suite green.  A walk imports
    a module it does not exercise, so the lines count, not whether it touched the module at all.
    """
    walked = reached(e2e)
    modules = [
        Module(within(source), len(found), len(hit), len(hit - walked.get(source, set())))
        for source, found, hit in records(all_tests)
        if layer_of(source) in layers
    ]
    modules = [module for module in modules if module.unit_only]
    modules.sort(key=lambda module: (-module.unit_only, module.name))
    return modules[:limit]


def table(layers: Iterable[Layer]) -> str:
    """Return *layers* as a markdown table, one row per layer and one for all of them."""
    rows = list(layers)
    found = sum(layer.found for layer in rows)
    hit = sum(layer.hit for layer in rows)
    out = ["| Layer | Lines | Covered | Share |", "| --- | --- | --- | --- |"]
    out += [f"| {layer.name} | {layer.found} | {layer.hit} | {layer.share:.0%} |" for layer in rows]
    total = Layer("all", found, hit)
    out.append(f"| **{total.name}** | {total.found} | {total.hit} | {total.share:.0%} |")
    return "\n".join(out)


def compared(layers: Iterable[Layer]) -> str:
    """Return *layers* as a markdown table of all tests against the end-to-end set."""
    rows = list(layers)
    found = sum(layer.found for layer in rows)
    hit = sum(layer.hit for layer in rows)
    e2e = sum(layer.e2e for layer in rows)
    out = ["| Layer | Lines | All tests | End to end |", "| --- | --- | --- | --- |"]
    out += [
        f"| {layer.name} | {layer.found} | {_cell(layer.hit, layer.found)} "
        f"| {_cell(layer.e2e, layer.found)} |"
        for layer in rows
    ]
    total = Layer("all", found, hit, e2e)
    out.append(
        f"| **{total.name}** | {total.found} | {_cell(total.hit, total.found)} "
        f"| {_cell(total.e2e, total.found)} |"
    )
    return "\n".join(out)


def module_table(modules: Iterable[Module]) -> str:
    """Return *modules* as a markdown table: its lines, and those only the unit tests reach."""
    out = ["| Module | Lines | Reached by all | Only unit tests |", "| --- | --- | --- | --- |"]
    out += [
        f"| {module.name} | {module.found} | {module.hit} | {module.unit_only} |"
        for module in modules
    ]
    return "\n".join(out)


def _cell(hit: int, found: int) -> str:
    """Return *hit* lines of *found* as one cell: the count and its share."""
    return f"{hit} ({hit / found:.0%})" if found else "0"


def _report(path: str) -> str | None:
    """Return the lcov report at *path*, or ``None`` after saying why it cannot be used."""
    report = Path(path)
    if not report.is_file():
        print(f"no coverage report at {report}", file=sys.stderr)
        return None
    lcov = report.read_text(encoding="utf-8")
    if not any(hit for _, _, hit in records(lcov)):
        print(f"the report at {report} reached no line of {PACKAGE}", file=sys.stderr)
        return None
    return lcov


def main(argv: list[str]) -> int:
    """Print the tables of the lcov reports *argv* names; 1 if one is missing or reached no line."""
    if len(argv) == 1:
        e2e_path, all_path = "", argv[0]
    elif len(argv) == 3 and argv[0] == "--e2e":
        e2e_path, all_path = argv[1], argv[2]
    else:
        print(USAGE, file=sys.stderr)
        return 2

    all_tests = _report(all_path)
    if all_tests is None:
        return 1
    walked = None
    if e2e_path:
        walked = _report(e2e_path)
        if walked is None:
            return 1

    print("### Line coverage per layer")
    print()
    print(compared(summarize(all_tests, walked)) if walked else table(summarize(all_tests)))
    if walked:
        print()
        print("### The modules with the most lines only the unit tests reach")
        print()
        print(module_table(unit_only_modules(all_tests, walked)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
