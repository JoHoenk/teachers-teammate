"""One id per source file: the queue, the store and the run key a file by the same string.

The id is the file's resolved path, and it is spelled in one place: ``source_id_of`` in the
application, and the store's counterpart of it.  From there it travels on the run's events, so a
row, a stored result and a run meet on the same string.  A module that resolves a path of its own
makes a second id, which can differ from the first -- a symlinked folder, a case-folding file
system -- and the three no longer meet.  This test reads the sources and fails on a new site.
"""

from __future__ import annotations

import ast

from tests._repo import repo_root

PACKAGE = "teachers_teammate"

#: The sites that may spell a resolved path, with why each one may.
SPELLED_BY: dict[str, str] = {
    "teachers_teammate/application/documents/_queue.py": "source_id_of: where a source id is made",
    "teachers_teammate/infrastructure/storage_root.py": (
        "source_path_of: the store's counterpart of the queue's id, made where the store is"
    ),
    "teachers_teammate/gui/_settings_file.py": (
        "a path in the settings file, spelled as the teacher's machine has it, not a source id"
    ),
}


def _spells_a_resolved_path(tree: ast.AST) -> list[int]:
    """Return the lines of *tree* that turn a resolved path into a string."""
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id != "str" or len(node.args) != 1:
            continue
        inner = node.args[0]
        if (
            isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Attribute)
            and inner.func.attr == "resolve"
        ):
            lines.append(node.lineno)
    return lines


def test_a_source_id_is_spelled_in_one_place_only() -> None:
    """
    Given  the sources of the package
    When   every ``str(… .resolve())`` in them is looked for
    Then   exactly the sites this test names spell one, so no second id is made
    """
    package = repo_root() / PACKAGE
    spelling: set[str] = set()
    unlisted: list[str] = []
    for path in sorted(package.rglob("*.py")):
        where = str(path.relative_to(package.parent))
        for line in _spells_a_resolved_path(ast.parse(path.read_text(encoding="utf-8"))):
            spelling.add(where)
            if where not in SPELLED_BY:
                unlisted.append(f"{where}:{line}")

    assert not unlisted, (
        "A file's id is made once, where the queue and the store make it:\n" + "\n".join(unlisted)
    )
    assert spelling == set(SPELLED_BY), (
        "A site that is allowed to spell an id no longer does, so it leaves the list: "
        f"{sorted(set(SPELLED_BY) - spelling)}"
    )
