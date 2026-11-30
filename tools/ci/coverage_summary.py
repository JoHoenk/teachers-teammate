"""Line coverage per layer, read from the lcov report ``bazel coverage`` writes.

The layers are the ones of ``docs/architecture.md``: a module under ``teachers_teammate/<layer>/``
belongs to that layer, and a module directly in ``teachers_teammate/`` is core.  The table is what
the weekly coverage job puts into its summary; nothing here decides whether a build passes.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
import sys

#: The app's package, which is what coverage instruments.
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


@dataclass(frozen=True)
class Layer:
    """One layer's lines: how many there are and how many a test reached."""

    name: str
    found: int = 0
    hit: int = 0

    @property
    def share(self) -> float:
        """Return the covered share, ``0.0`` for a layer no line of which was instrumented."""
        return self.hit / self.found if self.found else 0.0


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


def records(lcov: str) -> Iterator[tuple[str, int, int]]:
    """Yield ``(source, found, hit)`` for every file the report holds."""
    source = ""
    found = hit = 0
    for line in lcov.splitlines():
        if line.startswith("SF:"):
            source, found, hit = line[3:], 0, 0
        elif line.startswith("LF:"):
            found = int(line[3:] or 0)
        elif line.startswith("LH:"):
            hit = int(line[3:] or 0)
        elif line.startswith("end_of_record"):
            yield source, found, hit
            source = ""


def summarize(lcov: str, order: Iterable[str] = LAYERS) -> list[Layer]:
    """Return one :class:`Layer` per layer of *order*, each with its lines summed."""
    totals = {name: [0, 0] for name in order}
    for source, found, hit in records(lcov):
        layer = layer_of(source)
        if layer in totals:
            totals[layer][0] += found
            totals[layer][1] += hit
    return [Layer(name, *totals[name]) for name in order]


def table(layers: Iterable[Layer]) -> str:
    """Return *layers* as a markdown table, one row per layer and one for all of them."""
    rows = list(layers)
    found = sum(layer.found for layer in rows)
    hit = sum(layer.hit for layer in rows)
    lines = ["| Layer | Lines | Covered | Share |", "| --- | --- | --- | --- |"]
    lines += [
        f"| {layer.name} | {layer.found} | {layer.hit} | {layer.share:.0%} |" for layer in rows
    ]
    total = Layer("all", found, hit)
    lines.append(f"| **{total.name}** | {total.found} | {total.hit} | {total.share:.0%} |")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    """Print the table of the lcov report at *argv[0]*; 1 when it cannot be read."""
    if len(argv) != 1:
        print("usage: coverage_summary.py <lcov.dat>", file=sys.stderr)
        return 2
    report = Path(argv[0])
    if not report.is_file():
        print(f"no coverage report at {report}", file=sys.stderr)
        return 1
    print("### Line coverage per layer")
    print()
    print(table(summarize(report.read_text(encoding="utf-8"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
