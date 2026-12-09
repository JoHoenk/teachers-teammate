load("@rules_python//python:defs.bzl", "py_library")

py_library(
    name = "lint_lib",
    srcs = glob(["*.py"]),
    tags = ["manual"],
    visibility = ["//visibility:public"],
)

py_library(
    name = "ci_tools_lib",
    srcs = [
        "__init__.py",
        "changed_paths.py",
        "check_lint_coverage.py",
        "check_setuptools_wheel.py",
        "coverage_summary.py",
        "mutation_summary.py",
        "target_groups.py",
    ],
    visibility = ["//visibility:public"],
)

# Every source of this package, for the tests that scan the tools (//tools:all_sources).
filegroup(
    name = "all_sources",
    srcs = glob(["**/*.py"]),
    visibility = ["//visibility:public"],
)
