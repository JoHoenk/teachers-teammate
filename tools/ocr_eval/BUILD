"""Bazel targets for the OCR evaluation tooling: reading models compared on one page set.

Three libraries, innermost first, each importing only the ones before it:

* `records`: the record format and what reads it back (`presets`, `records`, `runs`, `report`),
  no page and no engine; `validate` and `report` need nothing more.
* `pages`: the page set, which `tools/dev`'s line probes read too.
* `lib`: the rest — the preparation, the engines, the scores, the cache, the run, the screen,
  the suspects.  It measures a model's run with the proofreading tool's protocol
  (`//tools/evaluation:run`'s `measure`): the server probe, the card's sampler, the CPU-only guard.

`cli` is the command line a developer starts.  The tool is never part of a wheel, a build or a
gate.
"""

load("@rules_python//python:defs.bzl", "py_binary", "py_library")

# The app below the GUI: the preparation, the reader, the Ollama client, the answer handling and
# the model catalog.  `infrastructure_lib` brings the layers below it.
_APP = ["//teachers_teammate:infrastructure_lib"]

_RECORDS_SRCS = [
    "__init__.py",
    "presets.py",
    "records.py",
    "report.py",
    "runs.py",
]

_PAGES_SRCS = ["pages.py"]

py_library(
    name = "records",
    srcs = _RECORDS_SRCS,
    visibility = ["//visibility:public"],
    deps = [
        "//teachers_teammate:domain_lib",
        "//tools/evaluation:core",
        "//tools/evaluation:store",
    ],
)

py_library(
    name = "pages",
    srcs = _PAGES_SRCS,
    visibility = ["//visibility:public"],
    deps = _APP + [
        ":records",
        "//tools/evaluation:core",
        "@ocr_test_dependencies//pillow:pkg",
        "@ocr_test_dependencies//pypdfium2:pkg",
    ],
)

# What the rest needs at start-up: the ocr_formats parsers (lxml, markdown_it), the server client
# (ollama), the preparation and the readings (numpy, opencv, pillow), where the readings sit
# (platformdirs), the character distance a page is scored with (rapidfuzz), and python-docx, which
# the app's composition imports for a run's document.
_RUNTIME = [
    "@ocr_test_dependencies//lxml:pkg",
    "@ocr_test_dependencies//markdown_it_py:pkg",
    "@ocr_test_dependencies//numpy:pkg",
    "@ocr_test_dependencies//ollama:pkg",
    "@ocr_test_dependencies//opencv_python_headless:pkg",
    "@ocr_test_dependencies//pillow:pkg",
    "@ocr_test_dependencies//platformdirs:pkg",
    "@ocr_test_dependencies//pydantic:pkg",
    "@ocr_test_dependencies//pypdfium2:pkg",
    "@ocr_test_dependencies//psutil:pkg",
    "@ocr_test_dependencies//python_docx:pkg",
    "@ocr_test_dependencies//pyyaml:pkg",
    "@ocr_test_dependencies//rapidfuzz:pkg",
]

py_library(
    name = "lib",
    srcs = glob(
        ["*.py"],
        exclude = _RECORDS_SRCS + _PAGES_SRCS,
    ),
    visibility = ["//visibility:public"],
    deps = _APP + [
        # The app's page readers.
        "//teachers_teammate:composition_lib",
        ":pages",
        ":records",
        "//tools/evaluation:core",
        "//tools/evaluation:run",
        "//tools/evaluation:store",
    ] + _RUNTIME,
)

# Developer tool (needs a running Ollama server and the developer's own page set; not run in CI)
# that reads a page set with one engine and writes the numbers to the store.  See
# evaluations/TOOLS.md.
py_binary(
    name = "cli",
    srcs = ["cli.py"],
    main = "cli.py",
    visibility = ["//visibility:public"],
    deps = [":lib"],
)

# Every module of the package, for the tests that scan the tools' sources.
filegroup(
    name = "all_sources",
    srcs = glob(["*.py"]),
    visibility = ["//visibility:public"],
)
