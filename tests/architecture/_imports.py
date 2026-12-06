"""What a scan of the imports reads: the module an ``import from`` names.

Three guards read imports — the layers, the names that have one home, and the private names of
``gui/`` — and all of them have to resolve a relative import the same way, or a module they look at
is filed under the wrong home.  The resolution lives here once.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = "teachers_teammate"


def absolute_module(node: ast.ImportFrom, relative_to: list[str]) -> str:
    """Return the dotted module an ``import from`` names, its relative levels resolved.

    *relative_to* is the dotted path below the package of the module the import stands in.
    """
    if not node.level:
        return node.module or ""
    base = [PACKAGE, *relative_to]
    base = base[: len(base) - (node.level - 1)]
    return ".".join([*base, *([node.module] if node.module else [])])


def names_a_module(dotted: str, package: Path) -> bool:
    """Return whether *dotted* names a module of *package* rather than a name inside one."""
    path = package.joinpath(*dotted.split(".")[1:])
    return path.with_suffix(".py").is_file() or path.is_dir()
