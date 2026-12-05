"""The test targets of ``tests/BUILD``: one ``app_test()`` call per test file.

A suite in ``tests/BUILD`` takes its tests by tag, so no suite lists its tests one by one, and
``app_test()`` (``tests/defs.bzl``) derives the target's name and its folder tag from the file it
runs. What keeps that honest is this test: a file no target runs, a target that runs a file that is
not there, or a call that writes a folder tag itself would otherwise fall out of every suite
silently.
"""

from __future__ import annotations

from ._test_targets import BUILD, calls, suites

#: The tags that name a folder of ``tests/``: one suite per folder takes every test that has it.
FOLDER_TAGS = (
    "domain",
    "adapters",
    "services",
    "architecture",
    "release",
    "harness",
    "gui",
    "integration",
    "tools",
)

#: The layer of each folder that names one: the layer itself and everything below it.  The three
#: kind folders — the tree, the release, the suite — name a subject, so their tests may import
#: any layer.
LAYER_FOLDERS = {
    "domain": frozenset({"", "pkg", "domain", "core", "texts"}),
    "adapters": frozenset({"", "pkg", "domain", "core", "texts", "infrastructure"}),
    "services": frozenset(
        {
            "",
            "pkg",
            "domain",
            "core",
            "ports",
            "texts",
            "engines",
            "infrastructure",
            "application",
            "documents",
            "cli",
        }
    ),
}


def test_every_test_file_is_run_by_exactly_one_target() -> None:
    """
    Given  the test files of ``tests/`` and the ``app_test()`` calls of its BUILD file
    When   each file is looked for among the files the calls run
    Then   every file has exactly one target, and no target runs a file that is not there
    """
    files = {path.relative_to(BUILD.parent).as_posix() for path in BUILD.parent.rglob("test_*.py")}
    runs = {target.src for target in calls().values()}

    assert sorted(runs - files) == [], "these targets run no test file"
    assert sorted(files - runs) == [], "these test files no target runs"


def test_no_target_writes_a_folder_tag_itself() -> None:
    """
    Given  every ``app_test()`` call of ``tests/BUILD``
    When   its tags are read
    Then   none names a folder: the macro derives that one from the file's folder, so the test
           lands in its own folder's suite and in no other
    """
    wrong = {
        name: target.tags for name, target in calls().items() if set(target.tags) & set(FOLDER_TAGS)
    }

    assert wrong == {}, "these calls write a folder tag the macro already adds"


def test_a_layer_folder_holds_no_test_of_a_layer_above_it() -> None:
    """
    Given  the test targets of the folders that name a layer
    When   each target's highest layer is held against its folder
    Then   the folder is that layer or one below it, so a test that reaches further up is in
           ``adapters/``, ``services/`` or a folder that names its subject
    """
    wrong = {
        name: (target.src, target.level)
        for name, target in calls().items()
        if target.src.split("/")[0] in LAYER_FOLDERS
        and target.level not in LAYER_FOLDERS[target.src.split("/")[0]]
    }

    assert wrong == {}, "these tests sit in a folder below the layer they import"


def test_every_folder_has_its_suite() -> None:
    """
    Given  the folder tags the suites of ``tests/BUILD`` select on
    When   they are held against the folders of the test files
    Then   each folder has one, so no folder's tests fall out of every suite
    """
    folders = {
        path.relative_to(BUILD.parent).as_posix().split("/")[0]
        for path in BUILD.parent.rglob("test_*.py")
    }
    tagged = {tag for tags in suites().values() for tag in tags if tag in FOLDER_TAGS}

    assert tagged == folders
