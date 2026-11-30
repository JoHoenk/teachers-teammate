"""Bazel targets for the teacher-facing text inventory.

``inventory.py`` is both a program (a maintainer writes the migration CSV with it) and a
library, so the ratchet test can scan the sources without a second copy of the sink tables.
Standard library only: the test that uses it needs nothing but this library.
"""

load("@rules_python//python:defs.bzl", "py_binary", "py_library")

py_library(
    name = "user_text_lib",
    srcs = [
        "__init__.py",
        "allowlist.py",
        "inventory.py",
    ],
    visibility = ["//visibility:public"],
)

py_binary(
    name = "inventory",
    srcs = ["inventory.py"],
    # The sources it scans: ``bazel run`` starts in the runfiles, where they sit under the
    # paths ``SCANNED`` names.
    data = ["//teachers_teammate:app_sources"],
    main = "inventory.py",
    visibility = ["//visibility:public"],
    deps = [":user_text_lib"],
)

# Every source of this package, for the tests that scan the tools (//tools:all_sources).
filegroup(
    name = "all_sources",
    srcs = glob(["**/*.py"]),
    visibility = ["//visibility:public"],
)
