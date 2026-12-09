"""The build's digest list names exactly the scripts CI runs in a shipped bundle.

``--_run_script`` runs a file inside the app's own process, so a bundle runs only the files whose
digest its build recorded (``teachers_teammate/frozen_modes.py``).  This test keeps that list
equal to the scripts the workflows and the install tests hand to an installed copy, and to the
modules those scripts import from beside themselves: a script added to CI and not to the list
fails here, and so does one the list keeps after CI dropped it.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import re

from tests._repo import repo_root
from tools.build import run_scripts

#: What a command line hands to ``--_run_script``: the word after it, quoted or not.
_RUN = re.compile(r"""--_run_script\s+["']?([^\s"']+)""")

#: The install tests, which walk the shipped package rather than a checkout.
_PACKAGING = ("test_deb_install.sh", "test_macos_install.sh")


def _scripts_in(text: str) -> set[str]:
    """Return the file names of the scripts *text* runs with ``--_run_script``."""
    return {Path(match.group(1)).name for match in _RUN.finditer(text)}


def _ci_files() -> list[Path]:
    """Return the CI files that start an installed app on a script."""
    root = repo_root()
    workflows = sorted((root / ".github" / "workflows").glob("*.yml"))
    return [*workflows, *(root / "tools" / "packaging" / name for name in _PACKAGING)]


def _beside(script: Path) -> set[Path]:
    """Return the modules *script* imports from its own folder, as paths."""
    imported: set[str] = set()
    for node in ast.walk(ast.parse(script.read_text(encoding="utf-8"), filename=str(script))):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    beside = {script.parent / f"{name}.py" for name in imported}
    return {path for path in beside if path.is_file()}


def test_the_list_names_exactly_the_scripts_ci_runs() -> None:
    """
    Given  the workflows, the install tests, and the scripts the build records digests for
    When   the scripts each of them hands to ``--_run_script`` are compared
    Then   the two sets are the same: no script CI runs is refused, and none is listed in vain
    """
    found: set[str] = set()
    for path in _ci_files():
        found |= _scripts_in(path.read_text(encoding="utf-8"))

    assert found, "no CI file runs --_run_script"
    assert found == {script.name for script in run_scripts.SCRIPTS}


def test_the_list_carries_the_modules_the_scripts_import_beside_them() -> None:
    """
    Given  the scripts CI runs in a bundle, and the modules they reach from their own folder
    When   the two lists are compared, a module's own imports taken into account
    Then   they are the same, so a module a container mounts beside its script has a digest too
    """
    beside: set[Path] = set()
    reached = set(run_scripts.SCRIPTS)
    while found := {module for script in reached for module in _beside(script)} - beside:
        beside |= found
        reached |= found

    assert beside, "no script imports a module from its own folder"
    assert beside == set(run_scripts.MODULES)


def test_the_list_carries_every_file_with_its_digest() -> None:
    """
    Given  the files the build records: the scripts and the modules beside them
    When   the digest list is written
    Then   it has one ``<sha256>  <name>`` line each, the digest of the file as it is in the tree
    """
    lines = [line.split() for line in run_scripts.digest_list().splitlines()]

    assert run_scripts.RUNNABLE == (*run_scripts.SCRIPTS, *run_scripts.MODULES)
    assert [fields[1] for fields in lines] == [file.name for file in run_scripts.RUNNABLE]
    for fields, file in zip(lines, run_scripts.RUNNABLE, strict=True):
        assert fields[0] == hashlib.sha256(file.read_bytes()).hexdigest()
