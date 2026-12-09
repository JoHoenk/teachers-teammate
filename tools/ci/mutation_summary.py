"""What the mutation run left alive, read from mutmut's own cache.

The weekly mutation job runs `mutmut` over the four places where a behaviour can change with the
suite green: `domain/proofreading/`, `domain/text.py`, `application/run/` and
`application/anonymization.py`.  A mutation testing tool changes each of them, one small edit at a
time, and runs the tests of its layer: a mutant the tests do not notice is a line whose behaviour
no test holds.

mutmut writes one `<module>.meta` file per module it mutated into its mutants folder, holding the
exit code of the tests for every mutant.  This script turns those files into the job's summary: a
table per module, then the mutants no selected test noticed.  Nothing gates a merge; the numbers say where
a refactor can change behaviour unseen (`docs/testing.md` → "Mutation testing").
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import json
from pathlib import Path
import sys

#: mutmut's own table of what the exit code of its test run means, from `mutmut/stats.py`.  Copied
#: because the tools do not depend on mutmut; any other code counts as suspicious.
STATUS_BY_EXIT_CODE = {
    None: "not checked",
    0: "survived",
    1: "killed",
    2: "interrupted",
    3: "killed",
    5: "no tests",
    24: "timeout",
    33: "no tests",
    34: "skipped",
    35: "suspicious",
    36: "timeout",
    37: "caught by type check",
    152: "timeout",
    255: "timeout",
    -24: "timeout",
    -11: "segfault",
    -9: "segfault",
}

#: The statuses that mean a test or the type checker noticed the mutation.
KILLED = frozenset({"killed", "caught by type check"})

#: The status that means no selected test did.
SURVIVED = "survived"

#: The status of a mutant no test was run against.
NOT_CHECKED = "not checked"

#: How many survivors of one module the summary lists.
SURVIVORS_PER_MODULE = 10

#: How the script is called.
USAGE = "usage: mutation_summary.py <mutants-dir> [<mutants-dir> ...]"


@dataclass(frozen=True)
class Mutant:
    """One mutant: the module it changes, the line it changes there, and what the tests said."""

    module: str
    line: int
    status: str
    name: str


@dataclass(frozen=True)
class Module:
    """One module's mutants, counted by what the tests said of them."""

    name: str
    mutants: tuple[Mutant, ...]

    @property
    def total(self) -> int:
        """Return how many mutants the module has."""
        return len(self.mutants)

    @property
    def killed(self) -> int:
        """Return how many of them a test or the type checker noticed."""
        return sum(1 for mutant in self.mutants if mutant.status in KILLED)

    @property
    def survived(self) -> int:
        """Return how many of them no selected test noticed."""
        return sum(1 for mutant in self.mutants if mutant.status == SURVIVED)

    @property
    def without_tests(self) -> int:
        """Return how many of them the selected tests never reached."""
        return sum(1 for mutant in self.mutants if mutant.status == "no tests")

    @property
    def not_checked(self) -> int:
        """Return how many of them the run never got to, as when its clean run failed."""
        return sum(1 for mutant in self.mutants if mutant.status == NOT_CHECKED)

    @property
    def other(self) -> int:
        """Return how many of them ended another way: a timeout, a skipped or a suspicious run."""
        return self.total - self.killed - self.survived - self.without_tests - self.not_checked

    @property
    def share(self) -> float:
        """Return the killed share of the checked mutants, ``0.0`` when none was checked."""
        checked = self.total - self.not_checked
        return self.killed / checked if checked else 0.0

    @property
    def survivors(self) -> tuple[Mutant, ...]:
        """Return only the mutants no selected test noticed."""
        return tuple(mutant for mutant in self.mutants if mutant.status == SURVIVED)


def status_of(exit_code: int | None) -> str:
    """Return what the tests said of a mutant from their *exit_code*."""
    return STATUS_BY_EXIT_CODE.get(exit_code, "suspicious")


def mutants_in(root: Path) -> Iterator[Mutant]:
    """Yield every mutant of the meta files under *root*, the folder mutmut writes them to."""
    for meta in sorted(root.rglob("*.meta")):
        if not meta.is_file():
            continue
        module = meta.relative_to(root).as_posix()[: -len(".meta")]
        found = json.loads(meta.read_text(encoding="utf-8"))
        spans = found.get("source_span_by_key", {})
        for name, exit_code in found.get("exit_code_by_key", {}).items():
            span = spans.get(name, [0])
            yield Mutant(module, span[0], status_of(exit_code), name)


def modules_in(root: Path) -> list[Module]:
    """Return one :class:`Module` per mutated module of *root*, the widest first."""
    by_module: dict[str, list[Mutant]] = {}
    for mutant in mutants_in(root):
        by_module.setdefault(mutant.module, []).append(mutant)
    modules = [Module(name, tuple(found)) for name, found in by_module.items()]
    modules.sort(key=lambda module: (-module.total, module.name))
    return modules


def table(modules: Iterable[Module]) -> str:
    """Return *modules* as a markdown table, one row per module and one for all of them."""
    rows = list(modules)
    total = Module("all", tuple(mutant for module in rows for mutant in module.mutants))
    out = [
        "| Module | Mutants | Killed | Survived | No tests | Not checked | Other |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    out += [
        f"| {module.name} | {module.total} | {module.killed} | {module.survived} "
        f"| {module.without_tests} | {module.not_checked} | {module.other} |"
        for module in rows
    ]
    out.append(
        f"| **{total.name}** | {total.total} | {total.killed} ({total.share:.0%}) "
        f"| {total.survived} | {total.without_tests} | {total.not_checked} | {total.other} |"
    )
    return "\n".join(out)


def survivor_table(modules: Iterable[Module], limit: int = SURVIVORS_PER_MODULE) -> str:
    """Return the survivors of *modules* as a markdown table, at most *limit* of each module."""
    out = ["| Module | Line | Mutant |", "| --- | --- | --- |"]
    for module in modules:
        survivors = module.survivors
        out += [f"| {module.name} | {m.line} | `{m.name}` |" for m in survivors[:limit]]
        if len(survivors) > limit:
            out.append(f"| {module.name} | | {len(survivors) - limit} more |")
    if len(out) == 2:
        return "No mutant survived."
    return "\n".join(out)


def why_nothing(root: Path, modules: Iterable[Module]) -> str | None:
    """Return why the run of *root* says nothing about its *modules*, ``None`` if it does."""
    if not root.is_dir():
        return "no mutants folder"
    mutants = [mutant for module in modules for mutant in module.mutants]
    if not mutants:
        return "holds no mutant"
    if all(mutant.status == NOT_CHECKED for mutant in mutants):
        return "no mutant was checked"
    return None


def main(argv: list[str]) -> int:
    """Print the tables of the mutants folders *argv* names; 1 if any one has no result."""
    if not argv:
        print(USAGE, file=sys.stderr)
        return 2
    modules: list[Module] = []
    failed = False
    for argument in argv:
        found = modules_in(Path(argument))
        modules += found
        reason = why_nothing(Path(argument), found)
        if reason:
            print(f"{argument}: {reason}", file=sys.stderr)
            failed = True

    if modules:
        print("### Mutation testing per module")
        print()
        print(table(modules))
        print()
        print("### The mutants no selected test noticed")
        print()
        print(survivor_table(modules))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
