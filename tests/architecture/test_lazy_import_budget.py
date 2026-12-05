"""The application layer imports nothing inside a function.

``application/`` imports its collaborators at the top of a module: a module-level import costs
nothing extra, and it keeps a service's collaborators visible.  An import inside a function costs a
``# noqa: PLC0415`` and hides what the module needs, so there is none: a collaborator comes in
through the constructor (a ``Protocol`` in ``application/ports.py``), and a package that must not
be imported at start-up is named where the add-on packages decide whether it may be.
"""

from __future__ import annotations

from tests._repo import layer_dir

LAYER = "application"
MARKER = "# noqa: PLC0415"


def _suppressions() -> dict[str, int]:
    """Return ``{module: count}`` of the lazy-import suppressions of the layer, biggest first."""
    found: dict[str, int] = {}
    layer = layer_dir(LAYER)
    for path in sorted(layer.rglob("*.py")):
        count = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if MARKER in line)
        if count:
            found[path.relative_to(layer).as_posix()] = count
    return dict(sorted(found.items(), key=lambda item: (-item[1], item[0])))


def test_the_application_layer_imports_nothing_inside_a_function() -> None:
    """
    Given  the modules of ``teachers_teammate/application/``
    When   their ``# noqa: PLC0415`` suppressions are counted
    Then   there are none: a collaborator is given through the constructor, an add-on package is
           named where the add-on packages are decided
    """
    found = _suppressions()
    breakdown = "\n".join(f"  {count:3d}  {module}" for module, count in found.items())

    assert found == {}, (
        f"application/ carries {sum(found.values())} imports inside a function.\n"
        f"Give the service the collaborator through its constructor (a Protocol in\n"
        f"application/ports.py) instead of importing it inside the method.\n"
        f"{breakdown}"
    )
