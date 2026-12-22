"""Bazel build targets for the test suite.

A test target is one ``app_test()`` call that names the test file: the macro in ``defs.bzl``
derives the target's name, its folder tag and ``run_test.py`` from it.

Running tests
─────────────
  * Lint targets (ruff / ty / shellcheck):
        bazel test //:lint

  * Run a single test file:
        bazel test //tests:test_config

  * Run the fast suite (the pure layers and the scanners):
        bazel test //tests:fast_tests

  * Everything at once:
        bazel test //tests/...
"""

load("@rules_python//python:defs.bzl", "py_library")
load(":defs.bzl", "app_test")

# The BUILD file itself, for //tests:test_test_targets: it holds the targets to the folders.
exports_files(["BUILD"])

# ── Shared library used by lint targets ───────────────────────────────────

# Every test source, for the tests that scan the tree they run in. Not a test.
filegroup(
    name = "all_sources",
    srcs = glob(["**/*.py"]),
    visibility = ["//visibility:public"],
)

# Every test file of the package, so //tests:test_test_targets can hold them to the targets that
# run them (a target's own data names only what it runs), and //docs:test_specs_rst can read the
# tags of all of them.
filegroup(
    name = "test_sources",
    srcs = glob(["**/test_*.py"]),
    visibility = ["//docs:__pkg__"],
)

# The journeys, whose CRITERIA mapping names the criteria a step verifies, for the page of test
# specifications: no journey is a test file, so no target runs one as a test.
exports_files(
    [
        "e2e/_journey_keys.py",
        "e2e/_journey_maintenance.py",
        "e2e/_journey_names.py",
        "e2e/_journey_privacy.py",
        "e2e/_journey_setup.py",
        "e2e/_journey_teacher.py",
        "e2e/_journey_upgrade.py",
        "e2e/_journey_worksheets.py",
        "e2e/walkthrough.py",
    ],
    visibility = ["//docs:__pkg__"],
)

# Full pip dep set for the lint aspects (ruff/ty) so test sources resolve
# their third-party imports. tests_lib is consumed only by lint targets, never
# the wheel, so depending on pip packages here is safe.
_TESTS_TYPED_DEPS = [
    "@ocr_test_dependencies//hypothesis:pkg",
    "@ocr_test_dependencies//langchain_core:pkg",
    "@ocr_test_dependencies//lxml:pkg",
    "@ocr_test_dependencies//markdown_it_py:pkg",
    "@ocr_test_dependencies//numpy:pkg",
    "@ocr_test_dependencies//ollama:pkg",
    "@ocr_test_dependencies//opencv_python_headless:pkg",
    "@ocr_test_dependencies//pillow:pkg",
    "@ocr_test_dependencies//platformdirs:pkg",
    "@ocr_test_dependencies//psutil:pkg",
    "@ocr_test_dependencies//pypdfium2:pkg",
    "@ocr_test_dependencies//pyside6_essentials:pkg",
    "@ocr_test_dependencies//pytest:pkg",
    "@ocr_test_dependencies//pytest_mock:pkg",
    "@ocr_test_dependencies//pytest_qt:pkg",
    "@ocr_test_dependencies//python_docx:pkg",
    "@ocr_test_dependencies//pyyaml:pkg",
    "@ocr_test_dependencies//qdarkstyle:pkg",
    "@ocr_test_dependencies//requests:pkg",
    "@ocr_test_dependencies//shiboken6:pkg",
    "@ocr_test_dependencies//spacy:pkg",
]

# The developer tools the tests drive: a test that runs `tools/packaging/latest_release.py` imports
# it, and the linter only resolves an import whose sources are those of a declared dep.
# `//tools:scripts_lib` holds every script of `tools/` and the evaluation layers below them.
_TESTS_DEVELOPER_TOOLS = [
    "//tools:scripts_lib",
    "//tools/build:lint_lib",
    "//tools/ci:lint_lib",
    "//tools/dev:lint_lib",
    "//tools/licenses:lint_lib",
    "//tools/ocr_eval:lib",
    "//tools/packaging:lint_lib",
    "//tools/release:lint_lib",
    "//tools/style:style_lib",
    "//tools/user_text:user_text_lib",
]

py_library(
    name = "tests_lib",
    srcs = glob(
        [
            "*.py",
            "domain/*.py",
            "adapters/*.py",
            "services/*.py",
            "architecture/*.py",
            "release/*.py",
            "harness/*.py",
            "gui/*.py",
            "integration/*.py",
            "tools/*.py",
            "fakes/*.py",
            "e2e/*.py",
        ],
    ),
    visibility = ["//visibility:public"],
    deps = [
        "//teachers_teammate:gui_lib_typed",
        "//teachers_teammate:ocr_lib_typed",
    ] + _TESTS_DEVELOPER_TOOLS + _TESTS_TYPED_DEPS,
)

# ── Shared dep groups ─────────────────────────────────────────────────────
#
# Each app_test() call declares only what its test actually needs so that Bazel can give
# precise cache keys and run targets in parallel with minimal overhead. What every test needs
# (``COMMON_SRCS`` and ``COMMON_DEPS``) is in defs.bzl, where the macro adds it.

# The layers of //teachers_teammate (see the comment there). A test lists the layer it imports
# and nothing above it, so an edit elsewhere in the package does not rerun it: gui_layer_lib for
# the windows, infrastructure_lib for the pipeline stages, domain_lib for the pure rules, ...
# Each one brings the layers below it. Never put //teachers_teammate:ocr_lib or :gui_lib here
# again: they hold the whole package and every test would rerun on every edit.
_PKG_LIB = ["//teachers_teammate:pkg_lib"]

_DOMAIN_LIB = ["//teachers_teammate:domain_lib"]

_CORE_LIB = ["//teachers_teammate:core_lib"]

_TEXTS_LIB = ["//teachers_teammate:texts_lib"]

_INFRASTRUCTURE_LIB = ["//teachers_teammate:infrastructure_lib"]

_APPLICATION_LIB = ["//teachers_teammate:application_lib"]

# The documents: the queue, checking one, the teacher's writes and export.
_DOCUMENTS_LIB = ["//teachers_teammate:documents_lib"]

# The AI resources: the servers, the models, the advice and the setup plan.
_AI_RESOURCES_LIB = ["//teachers_teammate:ai_resources_lib"]

_ENGINES_LIB = ["//teachers_teammate:engines_lib"]

_RUN_LIB = ["//teachers_teammate:run_lib"]

_COMPOSITION_LIB = ["//teachers_teammate:composition_lib"]

_CLI_LIB = ["//teachers_teammate:cli_lib"]

_LANGCHAIN_DEPS = ["@ocr_test_dependencies//langchain_core:pkg"]

_IMAGE_DEPS = ["@ocr_test_dependencies//pillow:pkg"]

_PDF_DEPS = ["@ocr_test_dependencies//pypdfium2:pkg"]

# pyyaml: the built-in reader reads its recogniser's character list with it.
_CV_DEPS = [
    "@ocr_test_dependencies//numpy:pkg",
    "@ocr_test_dependencies//opencv_python_headless:pkg",
    "@ocr_test_dependencies//pyyaml:pkg",
]

# infrastructure/ocr_formats reads the HTML of an OCR answer with lxml, next to the Markdown read
# that the domain does (markdown-it-py, in every test through COMMON_DEPS).  A test that hands the
# engines the app's notation reader, or imports the ``fake_ollama``, carries it.
_FORMAT_DEPS = ["@ocr_test_dependencies//lxml:pkg"]

# The engines' layer, with lxml for the notation reader the tests hand it.
_ENGINES_DEPS = _FORMAT_DEPS + _ENGINES_LIB

# The developer tools' shared deps.  lxml: text mode tidies the answer through
# ocr_formats, and the protocol fingerprint asks the app's corrector in both modes.
_TOOL_DEPS = _FORMAT_DEPS + _INFRASTRUCTURE_LIB

# The built-in reader's pinned model files (MODULE.bazel), for the tests that run the real
# models. conftest.reader_store() links them into a ModelStore; without them those tests skip.
_READER_MODEL_DATA = [
    "@ppocr_small_det_onnx//file",
    "@ppocr_small_det_yml//file",
    "@ppocr_small_rec_onnx//file",
    "@ppocr_small_rec_yml//file",
]

# The page models' pinned files (turn, flatten), for the tests that run the real models.
# conftest.page_models_store() links them into a ModelStore; without them those tests skip.
_PAGE_MODEL_DATA = [
    "@doc_ori_onnx//file",
    "@doc_ori_yml//file",
    "@uvdoc_onnx//file",
    "@uvdoc_yml//file",
]

_PAGE_MODEL_ENV = {
    "DOC_ORI_ONNX": "$(rlocationpath @doc_ori_onnx//file)",
    "DOC_ORI_YML": "$(rlocationpath @doc_ori_yml//file)",
    "UVDOC_ONNX": "$(rlocationpath @uvdoc_onnx//file)",
    "UVDOC_YML": "$(rlocationpath @uvdoc_yml//file)",
}

_READER_MODEL_ENV = {
    "PPOCR_SMALL_DET_ONNX": "$(rlocationpath @ppocr_small_det_onnx//file)",
    "PPOCR_SMALL_DET_YML": "$(rlocationpath @ppocr_small_det_yml//file)",
    "PPOCR_SMALL_REC_ONNX": "$(rlocationpath @ppocr_small_rec_onnx//file)",
    "PPOCR_SMALL_REC_YML": "$(rlocationpath @ppocr_small_rec_yml//file)",
}

# Both sets, for the test that walks the app with the real reader and the real page models.
_MODEL_ENV = dict(list(_READER_MODEL_ENV.items()) + list(_PAGE_MODEL_ENV.items()))

# ── Individual py_test targets ────────────────────────────────────────────

_REQUESTS_DEPS = [
    "@ocr_test_dependencies//httpx:pkg",
    "@ocr_test_dependencies//requests:pkg",
]

# rapidfuzz: where a page's lines stand in the text that was read from it, aligned once per
# document by infrastructure/text_alignment.py, which imports it when it aligns: a test whose
# run makes places needs it.
_ALIGN_DEPS = ["@ocr_test_dependencies//rapidfuzz:pkg"]

_GUI_DEPS = [
    "@ocr_test_dependencies//psutil:pkg",
    "@ocr_test_dependencies//pyside6_essentials:pkg",
    "@ocr_test_dependencies//shiboken6:pkg",
    "@ocr_test_dependencies//pytest_qt:pkg",
    "@ocr_test_dependencies//qdarkstyle:pkg",
]

# The run's adapters are imported at module level by the modules this serves: docx_builder
# (→ python-docx), preprocessing (→ opencv-python-headless), correction (→ langchain-core),
# ocr_processor + ollama_client (→ requests), and input_providers (→ pypdfium2).
# Any test that imports a run module needs all of these.
_PIPELINE_DEPS = (
    _FORMAT_DEPS +
    _LANGCHAIN_DEPS +
    _IMAGE_DEPS +
    _PDF_DEPS +
    _CV_DEPS +
    _REQUESTS_DEPS +
    _ALIGN_DEPS + [
        "@ocr_test_dependencies//python_docx:pkg",
    ]
)

# ── Shared fakes and helpers ──────────────────────────────────────────────
#
# A test lists the helper it imports as a dep, so a change to that helper reruns only the tests
# that import it. ``fakes/memory_settings.py`` stays in ``COMMON_SRCS``: ``conftest.py`` imports
# it for every test.

# The calls of app_test() below, for the tests that hold its targets to the files and the layers.
py_library(
    name = "properties",
    srcs = ["_properties.py"],
    deps = ["@ocr_test_dependencies//hypothesis:pkg"],
)

py_library(
    name = "catalog_patch",
    srcs = ["_catalog.py"],
)

py_library(
    name = "test_targets",
    srcs = ["architecture/_test_targets.py"],
)

# The string literals of a module: what the tests that scan for a spelled name read.
py_library(
    name = "source_strings",
    srcs = ["architecture/_strings.py"],
)

py_library(
    name = "import_resolution",
    srcs = ["architecture/_imports.py"],
)

py_library(
    name = "fake_addon_packages",
    srcs = ["fakes/fake_addon_packages.py"],
    deps = _COMPOSITION_LIB + _APPLICATION_LIB,
)

py_library(
    name = "fake_client_factory",
    srcs = ["fakes/fake_client_factory.py"],
    deps = _INFRASTRUCTURE_LIB,
)

py_library(
    name = "fake_corrector",
    srcs = ["fakes/fake_corrector.py"],
    deps = _INFRASTRUCTURE_LIB,
)

py_library(
    name = "fake_hardware_probe",
    srcs = ["fakes/fake_hardware_probe.py"],
    deps = _APPLICATION_LIB,
)

py_library(
    name = "fake_keyring",
    srcs = ["fakes/fake_keyring.py"],
)

py_library(
    name = "fake_ollama",
    srcs = ["fakes/fake_ollama.py"],
    deps = _ENGINES_DEPS + _INFRASTRUCTURE_LIB,
)

py_library(
    name = "fake_name_models",
    srcs = ["fakes/fake_name_models.py"],
    deps = _APPLICATION_LIB,
)

py_library(
    name = "fake_ollama_program",
    srcs = ["fakes/fake_ollama_program.py"],
    deps = _APPLICATION_LIB,
)

py_library(
    name = "fake_ollama_server",
    srcs = ["fakes/fake_ollama_server.py"],
    deps = _APPLICATION_LIB + [
        ":fake_ollama_program",
        ":fake_server_discovery",
    ] + _AI_RESOURCES_LIB,
)

py_library(
    name = "fake_server_discovery",
    srcs = ["fakes/fake_server_discovery.py"],
    deps = _APPLICATION_LIB,
)

py_library(
    name = "fake_port",
    srcs = ["fakes/fake_port.py"],
    deps = _INFRASTRUCTURE_LIB,
)

py_library(
    name = "fake_process",
    srcs = ["fakes/fake_process.py"],
)

py_library(
    name = "fake_page_reader",
    srcs = ["fakes/fake_page_reader.py"],
    deps = _DOMAIN_LIB,
)

py_library(
    name = "fake_reader",
    srcs = ["fakes/fake_reader.py"],
    deps = _DOMAIN_LIB,
)

py_library(
    name = "fake_model_files",
    srcs = ["fakes/fake_model_files.py"],
    deps = _APPLICATION_LIB,
)

py_library(
    name = "fake_provider_plugins",
    srcs = ["fakes/fake_provider_plugins.py"],
    deps = _APPLICATION_LIB,
)

py_library(
    name = "fake_result_cache",
    srcs = ["fakes/fake_result_cache.py"],
    deps = _APPLICATION_LIB + _PKG_LIB,
)

py_library(
    name = "fake_input_reader",
    srcs = ["fakes/fake_input_reader.py"],
    deps = _APPLICATION_LIB + _CORE_LIB,
)

py_library(
    name = "fake_document_writer",
    srcs = ["fakes/fake_document_writer.py"],
    deps = _APPLICATION_LIB + _DOMAIN_LIB,
)

py_library(
    name = "fake_settings_store",
    srcs = ["fakes/fake_settings_store.py"],
    deps = _INFRASTRUCTURE_LIB,
)

py_library(
    name = "fake_secret_store",
    srcs = ["fakes/fake_secret_store.py"],
    deps = _DOMAIN_LIB,
)

# The worker a test hands the window: the shape of ``OCRWorker``, saying the events it is given.
py_library(
    name = "scripted_worker",
    srcs = ["fakes/scripted_worker.py"],
    deps = _RUN_LIB + ["@ocr_test_dependencies//pyside6_essentials:pkg"],
)

py_library(
    name = "addon_helpers",
    srcs = ["adapters/_addon_helpers.py"],
    deps = _INFRASTRUCTURE_LIB + ["@ocr_test_dependencies//pytest:pkg"],
)

py_library(
    name = "eval_store",
    srcs = ["tools/_eval_store.py"],
    deps = _DOMAIN_LIB + [
        "//tools/evaluation:core",
        "//tools/evaluation:store",
    ],
)

py_library(
    name = "service_helpers",
    srcs = ["services/_service_helpers.py"],
    deps = _RUN_LIB + _COMPOSITION_LIB + _APPLICATION_LIB + _INFRASTRUCTURE_LIB + [
        ":fake_hardware_probe",
        ":fake_input_reader",
        ":fake_ollama_program",
        ":fake_ollama_server",
        ":fake_result_cache",
        ":fake_server_discovery",
        "@ocr_test_dependencies//pytest:pkg",
    ] + _AI_RESOURCES_LIB,
)

py_library(
    name = "docx_text",
    srcs = ["integration/_docx.py"],
    deps = ["@ocr_test_dependencies//python_docx:pkg"],
)

py_library(
    name = "gpu_agent",
    srcs = ["tools/_gpu_agent.py"],
    deps = ["//tools/evaluation:run"],
)

# The app's connections over a scripted client, so a tool check sends the app's request to a
# scripted answer instead of a server.
py_library(
    name = "scripted_ports",
    srcs = ["tools/_scripted_ports.py"],
    deps = [
        "//teachers_teammate:application_lib",
        "//teachers_teammate:domain_lib",
        "//teachers_teammate:infrastructure_lib",
    ],
)

# The request bodies every evaluation setup sends, one digest per request: they must stay what a
# saved run measured.
py_library(
    name = "request_goldens",
    srcs = ["tools/_request_goldens.py"],
)

# The walk's files: the entry, the driver that drives the window, and the guards and journeys the
# entry imports beside itself.  A test that runs a walk mounts all of them.
_WALK_SRCS = [
    "e2e/__init__.py",
    "e2e/_drivers.py",
    "e2e/_journey_keys.py",
    "e2e/_journey_maintenance.py",
    "e2e/_journey_names.py",
    "e2e/_journey_privacy.py",
    "e2e/_journey_setup.py",
    "e2e/_journey_teacher.py",
    "e2e/_journey_upgrade.py",
    "e2e/_journey_worksheets.py",
    "e2e/_stand_in.py",
    "e2e/_walk.py",
    "e2e/walkthrough.py",
]

# What a test of one journey shares: the child process that walks it, the entry it is run by, and
# the proofreading stand-in that process answers with (`serve_stand_in.answers_for`).
_WALK_RUNNER_SRCS = [
    "e2e/walk_checked.py",
    "fakes/serve_stand_in.py",
    "gui/_walk_runner.py",
]

# How a test and the walkthrough reach the main window.
py_library(
    name = "gui_drivers",
    srcs = [
        "e2e/__init__.py",
        "e2e/_drivers.py",
    ],
    deps = _GUI_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

py_library(
    name = "gui_harness",
    srcs = ["gui/_gui_harness.py"],
    deps = _RUN_LIB + _COMPOSITION_LIB + _GUI_DEPS + [
        ":gui_drivers",
        ":scripted_worker",
        "//teachers_teammate:gui_layer_lib",
        "@ocr_test_dependencies//pytest:pkg",
    ] + _AI_RESOURCES_LIB,
)

app_test(
    "adapters/test_file_discovery.py",
    deps = _PIPELINE_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_config.py",
    deps = _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_settings_store.py",
    deps = _INFRASTRUCTURE_LIB,
)

app_test(
    "architecture/test_settings_schema.py",
    size = "medium",
    deps = _RUN_LIB + _GUI_DEPS +
           _PIPELINE_DEPS +
           _CLI_LIB + [
        "//teachers_teammate:gui_layer_lib",
    ] + _AI_RESOURCES_LIB,
)

app_test(
    "adapters/test_language.py",
    data = ["//:requirements_addons_lock.txt"],
    env = {"ADDON_LOCK": "$(rlocationpath //:requirements_addons_lock.txt)"},
    deps = _INFRASTRUCTURE_LIB + _TEXTS_LIB,
)

app_test(
    "services/test_cli.py",
    deps = _RUN_LIB + _COMPOSITION_LIB + _PIPELINE_DEPS + _CLI_LIB + [":fake_secret_store"] + _AI_RESOURCES_LIB,
)

app_test(
    "services/test_cli_composition.py",
    deps = _PIPELINE_DEPS + _CLI_LIB,
)

app_test(
    "services/test_step_runner.py",
    deps = _ENGINES_DEPS + [":fake_port"],
)

app_test(
    "domain/test_page_layout.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_request_options.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_word_diff.py",
    deps = _DOMAIN_LIB,
)

# The hunks of the word diff: applied to the raw text they give the corrected one, and their spans
# of both texts are in bounds, in order and disjoint.
app_test(
    "domain/test_word_diff_properties.py",
    deps = _DOMAIN_LIB + ["//tests:properties"],
)

app_test(
    "domain/test_task_text.py",
    size = "medium",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_sentences.py",
    deps = _DOMAIN_LIB,
)

# The sentences of a page: every word in one span, every span inside the text.
app_test(
    "domain/test_sentences_properties.py",
    deps = _DOMAIN_LIB + ["//tests:properties"],
)

app_test(
    "domain/test_text_loss.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_edits.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_edit_agreement.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_model_comparison.py",
    deps = _DOMAIN_LIB,
)

# The compared results on disk: what went in comes back, and a file of another shape is no
# result.  The cache's count, the retention and *Delete stored results* cover its folder.
app_test(
    "adapters/test_compare_store.py",
    deps = _INFRASTRUCTURE_LIB,
)

# The teacher's verdicts on compared changes: one file per text in the data root, holding a span,
# a hash and a verdict, never a word of the document.
app_test(
    "adapters/test_option_mark_store.py",
    deps = _INFRASTRUCTURE_LIB,
)

# The one JSON record file of every store: what a missing, damaged, newer and locked file each get,
# and the bytes the policy of the store that owns it writes.
app_test(
    "adapters/test_json_record_file.py",
    deps = _INFRASTRUCTURE_LIB,
)

# The service behind the comparison window: the models to choose from, one model's answer (with
# the server's memory watched through the fake), and the comparison of the stored ones.
app_test(
    "services/test_comparison_service.py",
    deps = _COMPOSITION_LIB + _RUN_LIB + _PIPELINE_DEPS + ["@ocr_test_dependencies//ollama:pkg"] + _APPLICATION_LIB + [
        ":fake_ollama",
        ":fake_ollama_program",
        ":fake_server_discovery",
    ] + _AI_RESOURCES_LIB,
)

# The engines' API: the spec a config gives, and the unit a run and a comparison proofread with.
app_test(
    "services/test_text_engines.py",
    deps = _COMPOSITION_LIB + _RUN_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + [
        ":fake_ollama",
        ":fake_page_reader",
        "@ocr_test_dependencies//ollama:pkg",
    ],
)

# The proofreading step of the engines: hiding the names, proofreading, restoring them.
app_test(
    "services/test_proofread_text.py",
    deps = _ENGINES_DEPS + _TEXTS_LIB,
)

app_test(
    "domain/test_added_marks.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_review_v2.py",
    deps = _DOMAIN_LIB,
)

# A review built from the word diff of a text fits that text; one whose quote drifted does not.
app_test(
    "domain/test_review_fits_properties.py",
    deps = _DOMAIN_LIB + ["//tests:properties"],
)

app_test(
    "domain/test_carry_reading_fix.py",
    deps = _DOMAIN_LIB,
)

# The catalogue of messages: one factory per key in ``messages.py``, one renderer per key
# in ``texts/messages.py``, and a golden list of the key values a stored result keeps.
app_test(
    "domain/test_messages.py",
    data = ["//teachers_teammate:all_sources"],
    deps = _DOMAIN_LIB + _TEXTS_LIB + ["//tests:properties"],
)

app_test(
    "adapters/test_markdown_shield.py",
    deps = _FORMAT_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "domain/test_offset_map.py",
    deps = _DOMAIN_LIB,
)

# The map of replaced runs: a position outside a run comes back to itself, one inside to its start.
app_test(
    "domain/test_offset_map_properties.py",
    deps = _DOMAIN_LIB + ["//tests:properties"],
)

app_test(
    "services/test_check_items.py",
    deps = _DOCUMENTS_LIB,
)

app_test(
    "services/test_merged_view.py",
    deps = _FORMAT_DEPS + _DOCUMENTS_LIB,
)

app_test(
    "services/test_check_document.py",
    deps = _FORMAT_DEPS + _DOCUMENTS_LIB,
)

app_test(
    "domain/test_teacher_work.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_document_texts.py",
    deps = _DOMAIN_LIB,
)

# The canonical notation: a document rendered and read back is the same document, and what the
# notation cannot hold (a raw HTML block, a fence) is one plain paragraph.
app_test(
    "domain/test_markdown_parse.py",
    deps = _DOMAIN_LIB + ["//tests:properties"],
)

app_test(
    "adapters/test_atomic_file.py",
    deps = _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_sending_answers_file.py",
    deps = _INFRASTRUCTURE_LIB,
)

app_test(
    "services/test_sending_answers_service.py",
    deps = _APPLICATION_LIB,
)

app_test(
    "adapters/test_document_store.py",
    deps = _FORMAT_DEPS + _INFRASTRUCTURE_LIB,
)

# The one way into the results a run stores: a run creates its folder, a reader creates nothing.
app_test(
    "adapters/test_result_cache.py",
    deps = _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_teacher_work_store.py",
    deps = _INFRASTRUCTURE_LIB,
)

# A service is built in one place, so every adapter shares its caches.
app_test(
    "architecture/test_service_construction.py",
    data = ["//teachers_teammate:all_sources"],
)

# Every reader shows the merged view, never a DocumentState text of its own.
app_test(
    "architecture/test_teacher_work_readers.py",
    data = ["//teachers_teammate:all_sources"],
)

app_test(
    "domain/test_quotes.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_paragraph_gaps.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_correction_prompts_steps.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "services/test_exchange_schemas.py",
    deps = _ENGINES_DEPS + [":fake_port"],
)

app_test(
    "services/test_prompt_pin.py",
    deps = _ENGINES_DEPS,
)

app_test(
    "services/test_exchange_corrector.py",
    deps = _ENGINES_DEPS + [":fake_port"],
)

app_test(
    "services/test_exchange_text_first.py",
    deps = _LANGCHAIN_DEPS + _INFRASTRUCTURE_LIB + _ENGINES_DEPS + [":fake_port"],
)

# Two essays with a long gap between, against a model that reads such a gap as two texts.
app_test(
    "adapters/test_exchange_paragraph_gaps.py",
    deps = _FORMAT_DEPS + _INFRASTRUCTURE_LIB + ["@ocr_test_dependencies//ollama:pkg"] + [
        ":fake_ollama",
    ],
)

app_test(
    "adapters/test_request_profile.py",
    deps = _FORMAT_DEPS + _ENGINES_LIB + _INFRASTRUCTURE_LIB + ["//tests:catalog_patch"],
)

app_test(
    "services/test_evaluation.py",
    deps = _LANGCHAIN_DEPS +
           _ENGINES_DEPS +
           _INFRASTRUCTURE_LIB + [
        "@ocr_test_dependencies//ollama:pkg",
    ] + [
        ":fake_ollama",
        ":fake_port",
    ],
)

app_test(
    "adapters/test_input_providers.py",
    deps = _IMAGE_DEPS + _PDF_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_llm_factory.py",
    deps = _LANGCHAIN_DEPS + _INFRASTRUCTURE_LIB,
)

# The LangChain port: which errors count as the provider rejecting a request.
app_test(
    "adapters/test_langchain_port.py",
    deps = _LANGCHAIN_DEPS + _ENGINES_DEPS + _INFRASTRUCTURE_LIB,
)

# The Ollama port: what a request cost, and how it ended.
app_test(
    "adapters/test_ollama_port.py",
    deps = _INFRASTRUCTURE_LIB + [
        "@ocr_test_dependencies//ollama:pkg",
    ] + [":fake_ollama"],
)

app_test(
    "adapters/test_ocr_processor.py",
    deps = _LANGCHAIN_DEPS +
           _IMAGE_DEPS +
           _REQUESTS_DEPS +
           _INFRASTRUCTURE_LIB + [
        "@ocr_test_dependencies//ollama:pkg",
    ] + [":fake_ollama"],
)

app_test(
    "services/test_ocr_formats.py",
    deps = _FORMAT_DEPS + _INFRASTRUCTURE_LIB + _APPLICATION_LIB + ["//tests:properties"],
)

app_test(
    "domain/test_ocr_text.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "adapters/test_preprocessor.py",
    deps = _IMAGE_DEPS + _CV_DEPS + _INFRASTRUCTURE_LIB,
)

# The service's memory and policy, over the fake server port: no request leaves the test.
app_test(
    "services/test_ollama_server_service.py",
    deps = _APPLICATION_LIB + [
        ":fake_ollama_program",
        ":fake_ollama_server",
        ":fake_server_discovery",
    ] + _AI_RESOURCES_LIB,
)

# The adapter over a server that speaks the API on loopback.
app_test(
    "adapters/test_ollama_server_client.py",
    deps = _REQUESTS_DEPS + ["@ocr_test_dependencies//ollama:pkg"] + _INFRASTRUCTURE_LIB + [
        ":fake_ollama",
    ],
)

app_test(
    "domain/test_ollama_address.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_ollama_snapshot.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "services/test_ollama_discovery.py",
    deps = _REQUESTS_DEPS + _APPLICATION_LIB + [":fake_ollama"],
)

app_test(
    "adapters/test_ollama_install.py",
    deps = _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_ollama_client.py",
    deps = _REQUESTS_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_ollama_host.py",
    deps = _REQUESTS_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_ollama_stream.py",
    deps = _REQUESTS_DEPS + _INFRASTRUCTURE_LIB + ["@ocr_test_dependencies//ollama:pkg"],
)

# The fake Ollama server, checked against the ``ollama`` client the app is locked to: a bump
# that changes a response model fails here, not as a hang in the walkthrough.
app_test(
    "harness/test_fake_memory_settings.py",
    deps = _GUI_DEPS,
)

app_test(
    "harness/test_fake_ollama.py",
    deps = _REQUESTS_DEPS + ["@ocr_test_dependencies//ollama:pkg"] + _ENGINES_DEPS +
           _INFRASTRUCTURE_LIB + [
        ":fake_ollama",
    ],
)

app_test(
    "adapters/test_providers.py",
    deps = _LANGCHAIN_DEPS + _INFRASTRUCTURE_LIB + _TEXTS_LIB + [
        ":fake_ollama",
        "@ocr_test_dependencies//ollama:pkg",
    ],
)

# This project's releases: which one is newer than this build, and the page a banner may open.
app_test(
    "domain/test_releases_domain.py",
    deps = _DOMAIN_LIB,
)

# The one HTTPS request the update check makes: GitHub's feed, and the failure it reports.
app_test(
    "adapters/test_release_feed.py",
    deps = _INFRASTRUCTURE_LIB,
)

# The update check as a service: the feed, the version rule and the one line a failure writes.
app_test(
    "services/test_release_service.py",
    deps = _APPLICATION_LIB,
)

# The engines of text recognition, their models, and the reader's model files.
app_test(
    "services/test_page_preview.py",
    deps = _COMPOSITION_LIB + _PIPELINE_DEPS + _APPLICATION_LIB,
)

app_test(
    "services/test_reader_service.py",
    deps = _COMPOSITION_LIB + _PIPELINE_DEPS + _APPLICATION_LIB,
)

# Personal-info removal: the anonymizer cache, the anonymized texts and the spaCy models.
app_test(
    "services/test_anonymization_service.py",
    deps = _APPLICATION_LIB + _INFRASTRUCTURE_LIB + [":fake_name_models"],
)

# The keys of the online services: what the app holds, and what the environment has.
app_test(
    "services/test_api_keys.py",
    deps = _PIPELINE_DEPS + _APPLICATION_LIB + [":fake_secret_store"],
)

# This computer's hardware, the model catalog, the classifications and the ratings.
app_test(
    "services/test_recommendation_service.py",
    deps = _APPLICATION_LIB + [
        ":fake_hardware_probe",
        ":fake_ollama_server",
        ":fake_provider_plugins",
        ":fake_secret_store",
    ] + _AI_RESOURCES_LIB,
)

# Which services a picker offers, where each runs, and what it still misses.
app_test(
    "services/test_service_offers.py",
    deps = _APPLICATION_LIB + [
        ":fake_ollama_server",
        ":fake_provider_plugins",
        ":fake_secret_store",
    ] + _AI_RESOURCES_LIB,
)

# What each provider is, and what it needs.
app_test(
    "services/test_provider_service.py",
    deps = _APPLICATION_LIB + [":fake_secret_store"] + _AI_RESOURCES_LIB,
)

# The models each provider offers, cached per provider and address.
app_test(
    "services/test_provider_models.py",
    deps = _COMPOSITION_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + [
        ":fake_ollama_server",
        ":fake_provider_plugins",
        ":fake_secret_store",
    ] + _AI_RESOURCES_LIB,
)

app_test(
    "adapters/test_providers_mistral_curation.py",
    data = ["//tests/fixtures:mistral_models.json"],
    deps = _LANGCHAIN_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "integration/test_pipeline_txt.py",
    deps = _COMPOSITION_LIB + _RUN_LIB + _PIPELINE_DEPS + _INFRASTRUCTURE_LIB + [
        ":fake_corrector",
        ":fake_page_reader",
    ],
)

app_test(
    "integration/test_update_check.py",
    deps = _COMPOSITION_LIB + _PIPELINE_DEPS,
)

# The one test that talks to the network: the weekly `Real Ollama` job runs it against a real
# server, and `manual` keeps it out of every run that has none.
app_test(
    "integration/test_real_ollama.py",
    tags = ["manual"],
    deps = _CLI_LIB + _PIPELINE_DEPS + _INFRASTRUCTURE_LIB + [
        "@ocr_test_dependencies//ollama:pkg",
    ],
)

app_test(
    "integration/test_pipeline_preview.py",
    deps = _COMPOSITION_LIB + _RUN_LIB + _PIPELINE_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_docx_builder.py",
    deps = _PIPELINE_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_docx_comments.py",
    deps = _PIPELINE_DEPS + _INFRASTRUCTURE_LIB,
)

# The library internals the app reaches into, against the versions it is locked to.
app_test(
    "adapters/test_library_internals.py",
    deps = [
        "@ocr_test_dependencies//ollama:pkg",
        "@ocr_test_dependencies//python_docx:pkg",
    ],
)

app_test(
    "integration/test_run_narrative.py",
    deps = _COMPOSITION_LIB + _RUN_LIB + _PIPELINE_DEPS + _INFRASTRUCTURE_LIB + [":fake_reader"],
)

app_test(
    "integration/test_pipeline_run.py",
    deps = _COMPOSITION_LIB + _RUN_LIB + _PIPELINE_DEPS + _INFRASTRUCTURE_LIB + ["@ocr_test_dependencies//ollama:pkg"] + [
        ":fake_client_factory",
        ":fake_corrector",
        ":fake_ollama",
        ":fake_page_reader",
        ":fake_reader",
    ],
)

# A run stores the places of a scan's lines, and the Check tab marks through them.
app_test(
    "integration/test_pipeline_scan_marks.py",
    deps = _RUN_LIB + _COMPOSITION_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + ["@ocr_test_dependencies//ollama:pkg"] + [
        ":fake_ollama",
        ":fake_reader",
    ],
)

app_test(
    "adapters/test_storage_policy.py",
    deps = _INFRASTRUCTURE_LIB,
)

app_test(
    "services/test_stored_results.py",
    deps = _PIPELINE_DEPS + _DOCUMENTS_LIB + [
        ":fake_result_cache",
        ":service_helpers",
    ] + _AI_RESOURCES_LIB,
)

app_test(
    "services/test_data_location.py",
    deps = _PIPELINE_DEPS + _APPLICATION_LIB + _TEXTS_LIB,
)

app_test(
    "services/test_sent_text.py",
    deps = _PIPELINE_DEPS + _DOCUMENTS_LIB,
)

app_test(
    "domain/test_domain_policy.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "release/test_check_linux_bundle.py",
    deps = ["//tools/build:build_tools_lib"] + _PKG_LIB,
)

app_test(
    "release/test_check_macos_bundle.py",
    deps = ["//tools/build:build_tools_lib"] + _PKG_LIB,
)

app_test(
    "release/test_install_nsis.py",
    deps = ["//tools/build:build_tools_lib"],
)

app_test(
    "release/test_run_bundle.py",
    deps = ["//tools/build:build_tools_lib"],
)

app_test(
    "release/test_check_plain_start.py",
    data = ["//teachers_teammate:all_sources"],
    deps = ["//tools/build:build_tools_lib"] + _INFRASTRUCTURE_LIB,
)

app_test(
    "release/test_check_desktop_entry.py",
    deps = ["//tools/packaging:packaging_tools_lib"],
)

# The groups CI runs on separate machines (tools/ci/target_groups.py): every test in exactly one.
app_test(
    "release/test_target_groups.py",
    deps = ["//tools/ci:ci_tools_lib"],
)

# The paths whose change makes a pull request build the bundles (tools/ci/changed_paths.py), and
# the two places that name them.
app_test(
    "release/test_changed_paths.py",
    data = [
        "//:repo_config",
        "//docs:markdown",
    ],
    deps = ["//tools/ci:ci_tools_lib"],
)

# The table the weekly coverage job writes into its summary.
app_test(
    "release/test_coverage_summary.py",
    deps = ["//tools/ci:ci_tools_lib"],
)

# The tables the weekly mutation job writes into its summary.
app_test(
    "release/test_mutation_summary.py",
    deps = ["//tools/ci:ci_tools_lib"],
)

app_test(
    "architecture/test_check_lint_coverage.py",
    deps = ["//tools/ci:ci_tools_lib"],
)

app_test(
    "release/test_check_setuptools_wheel.py",
    deps = ["//tools/ci:ci_tools_lib"],
)

app_test(
    "release/test_latest_release.py",
    deps = ["//tools/packaging:packaging_tools_lib"],
)

app_test(
    "release/test_windows_installer_floor.py",
    data = ["//tools/packaging:windows.nsi"],
    env = {"WINDOWS_NSI": "$(rlocationpath //tools/packaging:windows.nsi)"},
)

app_test(
    "release/test_frozen_entry.py",
    deps = _INFRASTRUCTURE_LIB + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "release/test_windows_installer_script.py",
    data = [
        "//docs:privacy.md",
        "//tools/packaging:windows.nsi",
    ],
    env = {
        "PRIVACY_PAGE": "$(rlocationpath //docs:privacy.md)",
        "WINDOWS_NSI": "$(rlocationpath //tools/packaging:windows.nsi)",
    },
)

app_test(
    "release/test_packaging_walkthrough.py",
    data = [
        "//tools/packaging:test_deb_install.sh",
        "//tools/packaging:test_macos_install.sh",
        "//tools/packaging:test_windows_installer.ps1",
    ],
    env = {
        "DEB_INSTALL_SCRIPT": "$(rlocationpath //tools/packaging:test_deb_install.sh)",
        "MACOS_INSTALL_SCRIPT": "$(rlocationpath //tools/packaging:test_macos_install.sh)",
        "WINDOWS_INSTALLER_SCRIPT": "$(rlocationpath //tools/packaging:test_windows_installer.ps1)",
    },
)

app_test(
    "release/test_run_scripts.py",
    data = [
        "//:repo_config",
        "//tools/packaging:test_deb_install.sh",
        "//tools/packaging:test_macos_install.sh",
    ],
    deps = ["//tools/build:build_tools_lib"],
)

app_test(
    "harness/test_walkthrough_folder.py",
    extra_srcs = _WALK_SRCS,
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "harness/test_walkthrough_journeys.py",
    data = ["//:repo_config"],
    extra_srcs = _WALK_SRCS,
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

# The walk of the installed wheel's command line, against this checkout's.
app_test(
    "harness/test_cli_walk.py",
    extra_srcs = [
        "e2e/cli_walk.py",
        "fakes/serve_stand_in.py",
        "e2e/_stand_in.py",
    ],
    deps = _CLI_LIB + _PIPELINE_DEPS + [
        ":fake_ollama",
        "@ocr_test_dependencies//ollama:pkg",
    ],
)

# The stand-in a bundle walk proofreads against, and the walk's read of the file it writes.
app_test(
    "harness/test_stand_in.py",
    extra_srcs = _WALK_SRCS + ["fakes/serve_stand_in.py"],
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + [
        ":fake_ollama",
        "//teachers_teammate:gui_layer_lib",
        "@ocr_test_dependencies//ollama:pkg",
    ],
)

app_test(
    "harness/test_walkthrough_platform.py",
    extra_srcs = _WALK_SRCS,
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "harness/test_walkthrough_upgrade.py",
    extra_srcs = _WALK_SRCS,
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "release/test_update_banner_script.py",
    extra_srcs = [
        "e2e/__init__.py",
        "e2e/update_banner.py",
    ],
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "release/test_addon_constraints.py",
    deps = ["//tools/build:build_tools_lib"] + _DOMAIN_LIB,
)

app_test(
    "domain/test_texts_types.py",
    deps = _TEXTS_LIB,
)

# The ratchet on class and function size over every layer: the sources come in as data because
# the test parses them with ``ast``.
app_test(
    "architecture/test_class_size.py",
    data = ["//teachers_teammate:all_sources"],
)

# No default stands in for a forgotten argument.
app_test(
    "architecture/test_no_hidden_defaults.py",
    data = [
        "//teachers_teammate:all_sources",
        "//tools:all_sources",
    ],
)

# The window keeps no log pane: the log file holds the record, the status bar the last line.
app_test(
    "architecture/test_no_log_pane.py",
    data = ["//teachers_teammate:all_sources"],
)

# A file's id is spelled once, where the queue and the store make it.
app_test(
    "architecture/test_one_source_id.py",
    data = ["//teachers_teammate:all_sources"],
)

# A start-up failure is worded for a teacher: each entry point installs the wording first.
app_test(
    "architecture/test_wording_is_installed.py",
    data = ["//teachers_teammate:all_sources"],
    deps = _PIPELINE_DEPS + _CLI_LIB,
)

app_test(
    "architecture/test_layer_imports.py",
    data = [
        "//teachers_teammate:BUILD",
        "//teachers_teammate:all_sources",
        "//tools:all_sources",
    ],
    deps = [":import_resolution"],
)

# The text engines and the run are one component each: nothing outside calls a module of their own
# that the package does not name, apart from the tests listed in the test, which test its parts.
app_test(
    "architecture/test_component_apis.py",
    size = "medium",
    data = [
        ":all_sources",
        "//teachers_teammate:all_sources",
        "//tools:all_sources",
    ],
    extra_srcs = ["architecture/test_layer_imports.py"],
    deps = [":import_resolution"],
)

# One job is put together in one place, and the composition root decides nothing of a job.
app_test(
    "architecture/test_one_job_builder.py",
    data = [
        "//teachers_teammate:all_sources",
        "//tools:all_sources",
    ],
)

app_test(
    "adapters/test_subprocess_env.py",
    data = ["//teachers_teammate:all_sources"],
    deps = _INFRASTRUCTURE_LIB,
)

app_test(
    "architecture/test_thread_kinds.py",
    data = ["//teachers_teammate:all_sources"],
)

# The layer's lazy imports only go down: the count of `# noqa: PLC0415` is the ratchet.
app_test(
    "architecture/test_lazy_import_budget.py",
    data = ["//teachers_teammate:all_sources"],
)

# The suite's own doubles only go down: those that name no use case, the fixed waits, and the
# files that patch OllamaClient or gpu_detector, or hand every service group one stub.
app_test(
    "architecture/test_double_budgets.py",
    data = [":all_sources"],
)

# A helper written out in two test files: it has one home, and this test finds the next copy.
app_test(
    "architecture/test_duplicate_helpers.py",
    data = [":all_sources"],
)

# How far a GUI test reaches inside the window, and how many sentences it writes itself: all
# numbers may only go down.
app_test(
    "architecture/test_gui_reach.py",
    data = [":all_sources"],
)

# A shared GUI helper is a module with a public name: the count of private names one GUI module
# imports from another only falls.
app_test(
    "architecture/test_gui_private_names.py",
    data = ["//teachers_teammate:all_sources"],
    deps = [":import_resolution"],
)

# A ``py_library`` never compiles its sources: this test parses every module, so a file no Python 3
# parses fails here rather than in the one test that imports it.
app_test(
    "architecture/test_every_module_parses.py",
    data = [
        ":all_sources",
        "//teachers_teammate:all_sources",
        "//tools:all_sources",
    ],
)

# The network guard the whole suite runs under, held to what it refuses and lets through.
app_test(
    "harness/test_fetched_models.py",
    deps = _INFRASTRUCTURE_LIB,
)

app_test(
    "harness/test_network_guard.py",
    deps = _INFRASTRUCTURE_LIB + ["@ocr_test_dependencies//ollama:pkg"] + [":fake_ollama"],
)

# The log file leaves the app: a line names a file and a stage, never a document's text.
app_test(
    "architecture/test_log_lines_carry_no_text.py",
    data = ["//teachers_teammate:all_sources"],
)

# An `except` that only passes says nothing to whoever reads the log.
app_test(
    "architecture/test_silent_handlers.py",
    data = ["//teachers_teammate:all_sources"],
)

# Every cache of the package is either emptied by *Delete stored results* or declared harmless.
app_test(
    "architecture/test_owned_caches.py",
    data = ["//teachers_teammate:all_sources"],
    deps = _FORMAT_DEPS + _INFRASTRUCTURE_LIB + _DOCUMENTS_LIB,
)

app_test(
    "adapters/test_logging_setup.py",
    deps = _RUN_LIB + _FORMAT_DEPS + _ALIGN_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_qt_log.py",
    deps = _INFRASTRUCTURE_LIB,
)

# A stage word, the Ollama address and an imported name live in one module each.
app_test(
    "architecture/test_names_have_one_home.py",
    data = ["//teachers_teammate:all_sources"],
    deps = [":source_strings"],
)

# A plug-in's id is named in the factory and in the labels only: the count only falls.
app_test(
    "architecture/test_plugin_id_branches.py",
    data = ["//teachers_teammate:all_sources"],
    deps = [":source_strings"],
)

app_test(
    "architecture/test_user_text_centralised.py",
    data = ["//teachers_teammate:app_sources"],
    deps = [
        ":source_strings",
        "//tools/user_text:user_text_lib",
    ] + _PKG_LIB,
)

app_test(
    "architecture/test_styles_centralised.py",
    data = ["//teachers_teammate:app_sources"],
    deps = ["//tools/style:style_lib"] + _PKG_LIB,
)

app_test(
    "release/test_inventory_tool.py",
    deps = ["//tools/licenses:licenses_lib"] + _DOMAIN_LIB,
)

# The committed store, checked offline: the rows are the closures of the locks, every license
# passes the deny rules, every bundle row has a text, and the compiled outputs are fresh.  A
# Dependabot bump of either lock is red here until tools/licenses/inventory.py runs.
app_test(
    "release/test_license_inventory.py",
    data = [
        "//:.python-version",
        "//:LICENSE",
        "//:NOTICE",
        "//:license_store",
        "//:pyproject.toml",
        "//:requirements_addons_lock.txt",
        "//:requirements_lock.txt",
        "//teachers_teammate:assets",
        "//teachers_teammate:wheel.bzl",
        "//tools/build:requirements_addons_platform.txt",
        "//tools/build:requirements_platform.txt",
        "//tools/packaging:make_deb.sh",
        "//tools/packaging:windows.nsi",
    ],
    env = {
        "LICENSE_DEB": "$(rlocationpath //tools/packaging:make_deb.sh)",
        "LICENSE_NSI": "$(rlocationpath //tools/packaging:windows.nsi)",
        "LICENSE_PYPROJECT": "$(rlocationpath //:pyproject.toml)",
        "LICENSE_WHEEL_BZL": "$(rlocationpath //teachers_teammate:wheel.bzl)",
    },
    deps = [
        "//tools/build:build_tools_lib",
        "//tools/licenses:artifact_checks_lib",
        "//tools/licenses:licenses_lib",
        "//tools/release:release_tools_lib",
    ] + _INFRASTRUCTURE_LIB + _TEXTS_LIB,
)

# Every criterion, use_case and rule tag names a requirement of docs/requirements: a renamed or
# invented name would drop its tests off the page of test specifications silently.
app_test(
    "architecture/test_use_case_names.py",
    data = [
        ":all_sources",
        ":test_sources",
        "//docs/requirements:trlc_files",
    ],
    deps = ["//tools:extract_test_specs"],
)

# Every collected test says what it needs in a Given, a When and a Then: its docstring is what
# the page of test specifications shows.
app_test(
    "architecture/test_test_docstrings.py",
    data = [":test_sources"],
)

# The targets of this file: one per test file, each tagged by its folder, which is what the
# suites below take.
app_test(
    "architecture/test_test_targets.py",
    data = [
        "BUILD",
        ":test_sources",
    ],
    env = {"TESTS_BUILD": "$(rlocationpath BUILD)"},
    deps = [":test_targets"],
)

# Every criterion, evaluation use case and product rule has a test above the adapter layer.
app_test(
    "architecture/test_requirement_levels.py",
    data = [
        "BUILD",
        ":all_sources",
        ":test_sources",
        "//docs/requirements:trlc_files",
    ],
    env = {"TESTS_BUILD": "$(rlocationpath BUILD)"},
    deps = [
        ":test_targets",
        "//tools:extract_test_specs",
    ],
)

# The three locks against one another: a package two of them pin differently is a conflict no
# single pip-compile run can see.
app_test(
    "release/test_lock_agreement.py",
    data = [
        "//:requirements_addons_lock.txt",
        "//:requirements_dev_lock.txt",
        "//:requirements_lock.txt",
    ],
    env = {"LOCKS_ROOT": "$(rlocationpath //:requirements_lock.txt)"},
    visibility = ["//:__pkg__"],
)

app_test(
    "release/test_fetch_models.py",
    deps = _REQUESTS_DEPS + ["//tools/build:build_tools_lib"] + _INFRASTRUCTURE_LIB,
)

app_test(
    "release/test_place_models.py",
    deps = ["//tools/build:build_tools_lib"] + _DOMAIN_LIB,
)

app_test(
    "release/test_addon_lock.py",
    deps = ["//tools/build:build_tools_lib"] + _PKG_LIB,
)

app_test(
    "release/test_check_pins.py",
    deps = ["//tools/build:build_tools_lib"],
)

app_test(
    "release/test_make_constraints.py",
    deps = ["//tools/build:build_tools_lib"],
)

app_test(
    "release/test_make_venv.py",
    deps = ["//tools/build:build_tools_lib"],
)

app_test(
    "release/test_make_version_resource.py",
    data = ["//tools/packaging:windows.nsi"],
    env = {"WINDOWS_NSI": "$(rlocationpath //tools/packaging:windows.nsi)"},
    deps = ["//tools/build:build_tools_lib"] + _PKG_LIB,
)

# The wheel Bazel builds must hold every module, the assets and the help pages, and say what
# pyproject.toml says. Builds the wheel, so it is the slowest of the release tests; the wheel's
# install is checked on the release dry run (build_wheel.yml).
app_test(
    "release/test_wheel.py",
    data = [
        "//:LICENSE",
        "//:NOTICE",
        "//:pyproject.toml",
        "//docs:advanced_user_guide.md",
        "//docs:index.md",
        "//docs:using_the_app.md",
        "//teachers_teammate:__init__.py",
        "//teachers_teammate:all_sources",
        "//teachers_teammate:teachers_teammate_wheel",
    ],
    env = {
        "DOCS_INDEX": "$(rlocationpath //docs:index.md)",
        "PACKAGE_INIT": "$(rlocationpath //teachers_teammate:__init__.py)",
        "PYPROJECT": "$(rlocationpath //:pyproject.toml)",
        "WHEEL": "$(rlocationpath //teachers_teammate:teachers_teammate_wheel)",
    },
    deps = ["@ocr_test_dependencies//packaging:pkg"] + _DOMAIN_LIB,
)

app_test(
    "release/test_check_smoke.py",
    deps = ["//tools/build:build_tools_lib"] + _PKG_LIB,
)

# What a finished download carries, held against the tree: the test drives the comparison with a
# fixture folder, so the rule the build checks is the rule the test pins.
app_test(
    "release/test_artifact_licenses.py",
    deps = ["//tools/licenses:artifact_checks_lib"],
)

app_test(
    "release/test_release_tag.py",
    deps = ["//tools/release:release_tools_lib"] + _PKG_LIB,
)

app_test(
    "release/test_release_stamp_versions.py",
    deps = ["//tools/release:release_tools_lib"] + _PKG_LIB,
)

# `.python-version` is the one place the Python version is written down (rules_python reads it for
# the toolchain, setup-python in CI, build.sh/build.bat name the same minor).  This target holds
# the interpreter the tests run on to it.
app_test(
    "release/test_python_version.py",
    data = ["//:.python-version"],
    env = {"PYTHON_VERSION_FILE": "$(rlocationpath //:.python-version)"},
)

app_test(
    "domain/test_input_payload.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_run_summary.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "adapters/test_power.py",
    deps = _PIPELINE_DEPS + _INFRASTRUCTURE_LIB + [":fake_process"],
)

app_test(
    "services/test_state_repository.py",
    deps = _FORMAT_DEPS + _INFRASTRUCTURE_LIB + _APPLICATION_LIB,
)

app_test(
    "services/test_task_marks.py",
    deps = _RUN_LIB + _FORMAT_DEPS + _INFRASTRUCTURE_LIB + _APPLICATION_LIB,
)

app_test(
    "services/test_task_text_service.py",
    deps = _RUN_LIB + _FORMAT_DEPS + _INFRASTRUCTURE_LIB + _APPLICATION_LIB,
)

app_test(
    "services/test_task_text_pass.py",
    deps = _RUN_LIB + _TEXTS_LIB,
)

app_test(
    "services/test_export_service.py",
    deps = _COMPOSITION_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + [
        ":fake_input_reader",
        ":fake_result_cache",
    ],
)

# The run: the files it runs, the keep-awake hold and the preview.
app_test(
    "services/test_run_service.py",
    deps = _COMPOSITION_LIB + _RUN_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + ["@ocr_test_dependencies//ollama:pkg"] + [
        ":fake_ollama",
        ":service_helpers",
    ] + _AI_RESOURCES_LIB,
)

# The checks a run passes before it starts.
app_test(
    "services/test_run_checks.py",
    deps = _RUN_LIB + _COMPOSITION_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + _TEXTS_LIB + [
        ":fake_addon_packages",
        ":fake_hardware_probe",
        ":fake_ollama_program",
        ":service_helpers",
    ] + _AI_RESOURCES_LIB,
)

app_test(
    "domain/test_run_rules.py",
    deps = _CORE_LIB,
)

# What the store says about a document.
app_test(
    "domain/test_document_edits.py",
    deps = _DOMAIN_LIB,
)

# What a reader is given of a stored document.
app_test(
    "domain/test_document_view.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_text.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "services/test_documents_service.py",
    deps = _RUN_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + [
        ":fake_hardware_probe",
        ":service_helpers",
    ] + _AI_RESOURCES_LIB,
)

# The writes: the teacher's texts and decisions.
app_test(
    "services/test_commands_service.py",
    deps = _RUN_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + [":service_helpers"] + _AI_RESOURCES_LIB,
)

# Where each step of a run takes place.
app_test(
    "services/test_data_flow_service.py",
    deps = _PIPELINE_DEPS + _APPLICATION_LIB + [":service_helpers"] + _AI_RESOURCES_LIB,
)

# Every engine declares its own facts, and each answer the branches gave reads them back.
app_test(
    "services/test_ocr_engines_properties.py",
    deps = _COMPOSITION_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + ["//tests:properties"],
)

app_test(
    "services/test_setup_plan.py",
    # ``application.ai_resources`` also holds ``SetupService``, which asks the reader service and
    # so the pipeline (the docx builder included).
    deps = _PIPELINE_DEPS + _APPLICATION_LIB + _AI_RESOURCES_LIB,
)

app_test(
    "release/test_addon_pins.py",
    deps = ["//tools/build:build_tools_lib"],
)

app_test(
    "release/test_addon_requirements.py",
    data = [
        "//:pyproject.toml",
        "//:requirements_addons_lock.txt",
    ],
    env = {
        "ADDON_LOCK": "$(rlocationpath //:requirements_addons_lock.txt)",
        "PYPROJECT": "$(rlocationpath //:pyproject.toml)",
    },
    deps = _DOMAIN_LIB,
)

app_test(
    "adapters/test_addon_folder.py",
    deps = _INFRASTRUCTURE_LIB + [":addon_helpers"],
)

app_test(
    "adapters/test_pip_addons.py",
    deps = _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_addon_imports.py",
    deps = _INFRASTRUCTURE_LIB + [":addon_helpers"],
)

app_test(
    "adapters/test_addon_pip.py",
    deps = _INFRASTRUCTURE_LIB + [
        ":addon_helpers",
        ":fake_process",
    ],
)

app_test(
    "adapters/test_addon_staging.py",
    deps = _INFRASTRUCTURE_LIB + [":addon_helpers"],
)

# The proofreading options the GUI shows: the steps that run and the notation note.
app_test(
    "services/test_correction_options.py",
    deps = _PIPELINE_DEPS + _APPLICATION_LIB,
)

# The Setup Assistant's facts and plan: what it asks the computer.
app_test(
    "services/test_setup_service.py",
    deps = _COMPOSITION_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + _AI_RESOURCES_LIB,
)

# The settings file of this start: which one it is, and whether it is a first start.
app_test(
    "services/test_settings_service.py",
    deps = _COMPOSITION_LIB + _PIPELINE_DEPS + _INFRASTRUCTURE_LIB + _APPLICATION_LIB,
)

# The add-ons: what of them is installed, and the installs themselves.
app_test(
    "services/test_addons_service.py",
    deps = _COMPOSITION_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + ["@ocr_test_dependencies//ollama:pkg"] + [
        ":fake_addon_packages",
        ":fake_ollama",
    ],
)

app_test(
    "adapters/test_spacy_models.py",
    deps = _INFRASTRUCTURE_LIB,
)

# The smoke test imports every lazily loaded module of the app, so it needs the whole runtime
# set — including the packages no other unit test imports (ollama, keyring).
# ``medium``: the smoke test now also builds the Setup Assistant and waits for its plan, which
# has a 30 s timeout of its own, so the 60 s of ``small`` is too tight on a loaded runner.
app_test(
    "release/test_frozen_modes.py",
    size = "medium",
    data = ["//tools/build:teachers-teammate.spec"],
    env = {"BUILD_SPEC": "$(rlocationpath //tools/build:teachers-teammate.spec)"},
    extra_srcs = ["gui/_settings_stubs.py"],
    deps = _GUI_DEPS + _PIPELINE_DEPS + [
        "//teachers_teammate:gui_layer_lib",
        "@ocr_test_dependencies//keyring:pkg",
        "@ocr_test_dependencies//ollama:pkg",
    ] + [":fake_keyring"] + _AI_RESOURCES_LIB,
)

app_test(
    "adapters/test_gpu_detector.py",
    deps = _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_diagnostics.py",
    deps = _INFRASTRUCTURE_LIB,
)

# The speed test: one run's request per step, over a fake server.
app_test(
    "services/test_speed_test.py",
    deps = _COMPOSITION_LIB + _RUN_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + [
        ":fake_ollama",
        ":fake_ollama_program",
        ":fake_server_discovery",
        "@ocr_test_dependencies//ollama:pkg",
    ] + _AI_RESOURCES_LIB,
)

app_test(
    "services/test_speed_estimates.py",
    deps = _FORMAT_DEPS + _APPLICATION_LIB + ["@ocr_test_dependencies//ollama:pkg"] + [
        ":fake_ollama",
        ":fake_ollama_program",
        ":fake_ollama_server",
        ":fake_server_discovery",
    ] + _AI_RESOURCES_LIB,
)

app_test(
    "adapters/test_speed_store.py",
    deps = _INFRASTRUCTURE_LIB,
)

app_test(
    "services/test_run_samples.py",
    deps = _RUN_LIB + _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_test_page.py",
    deps = _IMAGE_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "domain/test_performance_estimate.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_speed_test_texts.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_model_catalog.py",
    deps = _CORE_LIB,
)

app_test(
    "domain/test_model_fit.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_provider_table.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_hardware_profile.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_model_tags.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "services/test_chunking_corrector.py",
    deps = _ENGINES_DEPS,
)

app_test(
    "domain/test_text_chunks.py",
    deps = _DOMAIN_LIB,
)

# The split for a request's budget: the pieces join back, and one that is too long holds no break.
app_test(
    "domain/test_text_chunks_properties.py",
    deps = _DOMAIN_LIB + ["//tests:properties"],
)

# The core layer of the new evaluation tooling: the formats round-trip, an unknown field survives a
# read and a write, a changed reference moves the key hash and not the question hash, character
# offsets round-trip through the tokenizer, and the axes build the compare key and the file name.
# The store's writer is here for the round trips: the format layer reads, the store writes.
app_test(
    "tools/test_evaluation_core.py",
    deps = [
        "//tools/evaluation:core",
        "//tools/evaluation:metrics",
        "//tools/evaluation:store",
    ],
)

# The one scoring path: its numbers are pinned as golden values, and the fallback rule, the marks a
# model added and an accepted alternative of the key are counted as the report counts them.
app_test(
    "tools/test_evaluation_score.py",
    deps = _DOMAIN_LIB + [
        "//tools/evaluation:core",
        "//tools/evaluation:metrics",
        "//tools/evaluation:report",
    ],
)

# The input layer: the corpora, the labels of their M2 files, and the manifest.  The M2 files are
# written in the test, so no learner corpus has to be present; the one corpus that is in the
# repository (invented-fr) is read as it is.
app_test(
    "tools/test_evaluation_input.py",
    deps = [
        "//tools/evaluation:core",
        "//tools/evaluation:input",
        "//tools/evaluation:metrics",
    ],
)

# The test-set builder: a committed set is never edited, and importing the builder does not load
# the app.  The recipe of the fake set is added to the registry, so no learner corpus is needed.
app_test(
    "tools/test_evaluation_prepare_testset.py",
    deps = [
        "//tools:prepare_gec_testset_lib",
        "//tools/evaluation:core",
        "//tools/evaluation:input",
        "//tools/evaluation:store",
    ],
)

# The store layer: the layout, the reader and the writer, every rule of the format, and the marks.
# It reads and writes files and nothing above it.
app_test(
    "tools/test_evaluation_store.py",
    deps = [
        ":eval_store",
        "//tools/evaluation:core",
        "//tools/evaluation:input",
        "//tools/evaluation:metrics",
        "//tools/evaluation:store",
    ],
)

# The converter: the old folders read as they are.  The unit tests build a small old store; the
# acceptance tests run over the real folders and are skipped unless GEC_RESULTS names them and
# GEC_EVALS the private store that holds the manifests.
app_test(
    "tools/test_evaluation_convert_v1.py",
    deps = _DOMAIN_LIB + _FORMAT_DEPS + [
        "//tools/evaluation:convert",
        "//tools/evaluation:core",
        "//tools/evaluation:metrics",
        "//tools/evaluation:report",
        "//tools/evaluation:run",
        "//tools/evaluation:store",
    ],
)

# The report layer's foundation: the loader and its score cache, the groups, the summaries and the
# paired bootstrap.  The store is built in the test, so the old package is not a dependency here.
app_test(
    "tools/test_evaluation_report.py",
    deps = [
        ":eval_store",
        "//tools/evaluation:core",
        "//tools/evaluation:metrics",
        "//tools/evaluation:report",
        "//tools/evaluation:store",
    ],
)

# The report layer's tables and `compare --along`: the by-error view, the sweep, the passes, the
# false alarms, the performance, and the axis selection a comparison reads.  The store is built in
# the test, so the old package is not a dependency here.
app_test(
    "tools/test_evaluation_report_tables.py",
    deps = [
        "//tools/evaluation:core",
        "//tools/evaluation:metrics",
        "//tools/evaluation:report",
        "//tools/evaluation:store",
    ],
)

# The report's views: the model and band tables, the selection of the runs a command reads, and the
# spot-check sheet a teacher marks.  The store is built in the test, so the old package is not a
# dependency here.
app_test(
    "tools/test_evaluation_report_views.py",
    deps = [
        "//tools/evaluation:core",
        "//tools/evaluation:metrics",
        "//tools/evaluation:report",
        "//tools/evaluation:store",
    ] + [":eval_store"],
)

# The fit and page time table: the verdict of every tier from the size records and the full-exchange
# runs, and the markdown a report prints.
app_test(
    "tools/test_evaluation_fit_table.py",
    deps = [
        "//tools/evaluation:core",
        "//tools/evaluation:report",
    ],
)

# The marks workflow end to end: a sheet printed from a stored run, filled in, read back as marks,
# checked, and then counted by the gate or turned into the key's accepted alternatives.  The old
# blind sheet's key is imported the same way.  The store is built in the test.
app_test(
    "tools/test_evaluation_marks_workflow.py",
    deps = [
        "//tools/evaluation:convert",
        "//tools/evaluation:core",
        "//tools/evaluation:metrics",
        "//tools/evaluation:report",
        "//tools/evaluation:store",
    ] + [":eval_store"],
)

# The four command lines, one block per tool: the temperature a gate reads, the series a command
# chooses, the options a command refuses before printing, and what ``validate`` says with its exit
# code.  The store is built in the test, so no file on disk is read.
app_test(
    "tools/test_evaluation_cli.py",
    deps = [
        "//tools:evaluate",
        "//tools:prepare_gec_testset",
        "//tools:report",
        "//tools:store",
        "//tools:verify_model_catalog",
        "//tools/evaluation:core",
        "//tools/evaluation:metrics",
        "//tools/evaluation:run",
        "//tools/evaluation:store",
    ],
)

# The page's model: the texts of a store keyed by their test set, so two sets that both hold
# ``de-01`` are two texts, each diffed against its own source.  The store is built in the test.
app_test(
    "tools/test_evaluation_viewer.py",
    deps = [
        "//tools/evaluation:core",
        "//tools/evaluation:metrics",
        "//tools/evaluation:report",
        "//tools/evaluation:store",
        "//tools/evaluation:viewer",
    ],
)

# Gate 2's floors: the outcome of one model on its own numbers, per language, and the explanation
# check a teacher's marks decide.  The store is built in the test, so the old package is not a
# dependency here.
app_test(
    "tools/test_evaluation_gates.py",
    deps = [
        ":eval_store",
        "//tools/evaluation:core",
        "//tools/evaluation:metrics",
        "//tools/evaluation:report",
        "//tools/evaluation:store",
    ],
)

# The run layer's log: one line per thing that happened, so a long run can be read afterwards.
app_test(
    "tools/test_evaluation_run_log.py",
    deps = ["//tools/evaluation:run"],
)

# The client of the graphics-memory agent: the wire format, the windows and the errors, against a
# server the test starts itself.
app_test(
    "tools/test_evaluation_agent_client.py",
    deps = ["//tools/evaluation:run"] + [":gpu_agent"],
)

# The graphics-memory agent itself: the script it writes, the interpreter it picks and the samples
# it reads back.  Nothing here starts a real agent.
app_test(
    "tools/test_evaluation_gpu_agent.py",
    deps = ["//tools/evaluation:run"] + [":gpu_agent"],
)

# The protocol table and the stamp a run is made with: the fingerprints, the versions and what a
# changed table refuses.
app_test(
    "tools/test_evaluation_protocol.py",
    deps = _FORMAT_DEPS + [
        "//tools/evaluation:core",
        "//tools/evaluation:run",
    ] + ["//tests:catalog_patch"],
)

# What a run measures: the header, the session line, the sampler record and the performance of an
# answer.
app_test(
    "tools/test_evaluation_measure.py",
    deps = _FORMAT_DEPS + [
        ":fake_ollama",
        ":fake_process",
        "//tools/evaluation:core",
        "//tools/evaluation:run",
        "//tools/evaluation:store",
        "@ocr_test_dependencies//ollama:pkg",
    ],
)

# The commit a run records: read from the checkout, from the workspace Bazel names, and out of the
# repository's own files when git refuses.
app_test(
    "tools/test_evaluation_revision.py",
    deps = [
        "//tools/evaluation:core",
    ],
)

# The sessions of one run (the header file and the resume check) and the layering of the offline
# modules.
app_test(
    "tools/test_evaluation_session.py",
    deps = _FORMAT_DEPS + [
        "//tools/evaluation:core",
        "//tools/evaluation:run",
        "//tools/evaluation:store",
    ],
)

# The run loop: the planning, the resume check, the seed per repeat, the warm-up, the header and the
# sampler, with every seam replaced.
app_test(
    "tools/test_evaluation_runner.py",
    deps = _FORMAT_DEPS + [
        "//tools/evaluation:core",
        "//tools/evaluation:run",
        "//tools/evaluation:store",
    ] + ["//tests:catalog_patch"],
)

# The path a run walks, end to end: a scripted corrector writes a run file, the report scores it,
# ``compare`` and ``gate`` read it and the check passes it.  The store is built in the test and no
# request leaves it.
app_test(
    "tools/test_evaluation_workflow.py",
    deps = _FORMAT_DEPS + [
        "//tools/evaluation:core",
        "//tools/evaluation:metrics",
        "//tools/evaluation:report",
        "//tools/evaluation:run",
        "//tools/evaluation:store",
    ] + [":eval_store"],
)

# The new tools against the reports the old ones froze: the same numbers, or a listed difference.
# The comparison runs everywhere on tables written in the test; the frozen reports are read only
# when GEC_RESULTS and GEC_REFERENCE name them.
app_test(
    "tools/test_evaluation_reference.py",
    deps = _FORMAT_DEPS + [
        "//tools:report",
        "//tools/evaluation:core",
        "//tools/evaluation:report",
        "//tools/evaluation:store",
    ],
)

# The comparison that writes an answer as it arrives: the chunking, the fallback and the failure.
app_test(
    "tools/test_evaluation_comparison.py",
    deps = _FORMAT_DEPS + _TEXTS_LIB + [
        "//tools/evaluation:core",
        "//tools/evaluation:run",
    ],
)

# The progress display: the line, the estimate, the waiting thread and the wiring into the loop.
# The runner's own helpers are shared, so its test file is a source here too.
app_test(
    "tools/test_evaluation_progress.py",
    extra_srcs = ["tools/test_evaluation_runner.py"],
    deps = _FORMAT_DEPS + [
        "//tools/evaluation:core",
        "//tools/evaluation:run",
        "//tools/evaluation:store",
    ] + ["//tests:catalog_patch"],
)

# The app's own corrector as the run layer builds it, and the guard that it stays the app's: the
# test also builds the app's corrector through the stage builder, which needs the pipeline
# libraries.
app_test(
    "tools/test_evaluation_app_corrector.py",
    deps = _COMPOSITION_LIB + _RUN_LIB + _FORMAT_DEPS + _LANGCHAIN_DEPS + _IMAGE_DEPS + _PDF_DEPS + _CV_DEPS +
           _REQUESTS_DEPS + [
        "//tools/evaluation:core",
        "//tools/evaluation:run",
        "@ocr_test_dependencies//python_docx:pkg",
    ],
)

# The request bodies each evaluation setup sends: recorded before the tools moved onto the
# Engine API, and unchanged by the move.
app_test(
    "tools/test_evaluation_request_goldens.py",
    deps = _PIPELINE_DEPS + [
        ":request_goldens",
        "//tools/evaluation:core",
        "//tools/evaluation:run",
    ],
)

# The pass/fail rule a check is judged by: the verdicts, the thresholds and the retry ladder.
app_test(
    "tools/test_evaluation_check_rule.py",
    deps = ["//tools/evaluation:checks"],
)

# Gate 1: the saved answers, the smoke gate that opens them and the first try judged from them.
app_test(
    "tools/test_evaluation_gate_one.py",
    deps = _FORMAT_DEPS + [
        "//tools/evaluation:checks",
        "//tools/evaluation:core",
        "//tools/evaluation:run",
    ],
)

# The machines the evaluations ran on: the registry, its ids, and what it refuses.
app_test(
    "tools/test_evaluation_machines.py",
    data = ["//evaluations:records"],
    deps = ["//tools/evaluation:core"],
)

# The model fit: whether a model's window, its memory and its answer length suit the app.
app_test(
    "tools/test_evaluation_model_fit.py",
    deps = [
        "//tools/evaluation:checks",
        "//tools/evaluation:core",
        "//tools/evaluation:run",
    ],
)

# The smoke check: the fixtures, the steps it walks, the decision it reaches, and the command
# line that runs it (`verify_model_catalog smoke`).  Medium: the replay of the saved gate-1
# answers alone takes half a minute.
app_test(
    "tools/test_evaluation_smoke.py",
    size = "medium",
    deps = _FORMAT_DEPS + [
        ":scripted_ports",
        "//tools:verify_model_catalog",
        "//tools/evaluation:checks",
        "//tools/evaluation:core",
        "//tools/evaluation:run",
    ],
)

# The structured output check: the fixtures, the review budget and the margin it warns about.
app_test(
    "tools/test_evaluation_structured_check.py",
    deps = _FORMAT_DEPS + [
        ":scripted_ports",
        "//tools/evaluation:checks",
        "//tools/evaluation:core",
        "//tools/evaluation:run",
    ],
)

# The command line of ``verify_model_catalog structured-output``: the header, the default window,
# the saved answers and the re-run that judges them again.
app_test(
    "tools/test_evaluation_verify_model_catalog.py",
    data = ["//evaluations:records"],
    deps = _FORMAT_DEPS + [
        ":fake_ollama",
        ":scripted_ports",
        "//tools:verify_model_catalog",
        "//tools/evaluation:checks",
        "//tools/evaluation:core",
        "//tools/evaluation:run",
    ],
)

# The developer tool that asks the global and the EU Mistral endpoint which models they serve: the
# comparison and the command line, with the endpoints' answers faked.
app_test(
    "tools/test_compare_mistral_regions.py",
    deps = _APPLICATION_LIB + [
        ":fake_provider_plugins",
        "//tools/dev:compare_mistral_regions_lib",
    ],
)

# The developer tool that measures what a reading model costs on one page: the pure parts, so no
# server and no page image.  The tool itself imports the image preprocessor, hence the CV deps.
app_test(
    "tools/test_ocr_page_tokens.py",
    deps = _TOOL_DEPS + _CV_DEPS + _IMAGE_DEPS + ["//tools/dev:ocr_page_tokens"],
)

# The developer tool that asks whether the reader's rows line up with the written lines of a page:
# the scoring, the report and which transcription each page of a PDF is read against, on rows,
# transcriptions and pages written in the test, so no reader model and no real page.  The tool
# imports the reader, the preprocessor and the PDF provider, hence the CV, image and PDF deps.
app_test(
    "tools/test_page_lines.py",
    deps = _TOOL_DEPS + _CV_DEPS + _IMAGE_DEPS + _PDF_DEPS + ["//tools/dev:page_lines"],
)

# The developer tool that writes the line measure's references from a Chandra OCR run: how a
# block's lines are read and where a transcription is put, on output and pages written in the
# test, so no model and no Chandra.  The tool imports the line measure, hence its deps.
app_test(
    "tools/test_chandra_gt.py",
    deps = _TOOL_DEPS + _CV_DEPS + _IMAGE_DEPS + _PDF_DEPS + ["//tools/dev:chandra_gt"],
)

# One spelling per fact: the text id, the shared words (``ollama``, ``errors``, ``correct``) and the
# host of a run each live once, in ``core``.  The search reads the syntax tree, so a docstring that
# explains a rule is not a second copy of it.
app_test(
    "tools/test_evaluation_shared_names.py",
    data = [
        "//tools:all_sources",
        "//tools/dev:all_sources",
    ],
)

# The layers of the evaluation tooling: an import that reaches above its own layer fails here, with
# the file and the line, instead of failing the build with the name of a target.
app_test(
    "tools/test_evaluation_layers.py",
    data = [
        "//tools:all_sources",
        "//tools/dev:all_sources",
    ],
)

# The OCR evaluation tooling, one block per part of it: the page set, its scores, the presets, the
# candidates, the readings' cache, the record, the report, a run with a fake engine, and the three
# commands.  No test starts a server, reads a real page set or touches the network.
app_test(
    "tools/test_ocr_eval_pages.py",
    deps = [
        "//tools/evaluation:core",
        "//tools/ocr_eval:pages",
    ],
)

app_test(
    "tools/test_ocr_eval_metrics.py",
    deps = ["//tools/ocr_eval:lib"],
)

app_test(
    "tools/test_ocr_eval_presets.py",
    deps = ["//tools/ocr_eval:lib"],
)

app_test(
    "tools/test_ocr_eval_candidates.py",
    deps = ["//tools/ocr_eval:lib"],
)

app_test(
    "tools/test_ocr_eval_readings.py",
    deps = [
        "//tools/evaluation:core",
        "//tools/ocr_eval:lib",
    ],
)

app_test(
    "tools/test_ocr_eval_records.py",
    deps = [
        "//tools/evaluation:core",
        "//tools/ocr_eval:records",
    ],
)

app_test(
    "tools/test_ocr_eval_report.py",
    deps = ["//tools/ocr_eval:records"],
)

app_test(
    "tools/test_ocr_eval_run.py",
    deps = ["//tools/ocr_eval:lib"],
)

app_test(
    "tools/test_ocr_eval_cli.py",
    deps = _COMPOSITION_LIB + [
        "//tools/evaluation:core",
        "//tools/ocr_eval:lib",
    ],
)

app_test(
    "tools/test_ocr_eval_engine.py",
    deps = ["//tools/ocr_eval:lib"] + [
        ":fake_ollama",
        ":fake_page_reader",
    ],
)

app_test(
    "tools/test_ocr_eval_screen.py",
    deps = [
        ":fake_ollama_server",
        "//tools/ocr_eval:lib",
    ] + _AI_RESOURCES_LIB,
)

app_test(
    "tools/test_ocr_eval_suspects.py",
    deps = ["//tools/ocr_eval:lib"],
)

# Every tool binary starts: `--help` exits 0, and so does each subcommand's `--help`.  The binaries
# are data, so the test starts them the way a person does, with the runfiles Bazel gives them.
app_test(
    "tools/test_tool_binaries.py",
    size = "medium",
    data = [
        "//tools:evaluate",
        "//tools:extract_test_specs",
        "//tools:prepare_gec_testset",
        "//tools:report",
        "//tools:store",
        "//tools:verify_model_catalog",
        "//tools/dev:chandra_gt",
        "//tools/dev:compare_mistral_regions",
        "//tools/dev:ocr_page_tokens",
        "//tools/dev:page_lines",
        "//tools/evaluation:gpu_agent",
        "//tools/ocr_eval:cli",
    ],
)

# The probe's lazy import of the page readers, which ``--help`` never reaches.
app_test(
    "tools/test_tool_page_readers.py",
    size = "medium",
    data = ["//tools/dev:ocr_page_tokens"],
)

# The sources mirror, without the network: the listings, the digests, the set and the gh commands.
app_test(
    "tools/test_mirror_sources.py",
    deps = ["//tools/release:release_tools_lib"],
)

# The records live in a repository of their own: no run file, manifest, size record, machine or
# marks file is in this one, because they hold the corpora's text.
app_test(
    "tools/test_no_eval_records.py",
    data = [
        ":all_sources",
        "//:AGENTS.md",
        "//docs:markdown",
        "//evaluations:records",
        "//teachers_teammate:all_sources",
        "//tools:all_sources",
        "//tools/dev:all_sources",
    ],
)

app_test(
    "tools/test_extract_test_specs.py",
    deps = ["//tools:extract_test_specs"],
)

# The diagrams name what the code has: the exception tree, and every diagram a page shows.
app_test(
    "tools/test_diagrams.py",
    data = [
        "//docs:diagrams",
        "//docs:markdown",
        "//teachers_teammate:all_sources",
    ],
    deps = _PKG_LIB,
)

# The repository explains itself: no source, document or record points into git-ignored notes.
app_test(
    "tools/test_no_plan_references.py",
    data = [
        ":all_sources",
        "//:AGENTS.md",
        "//:repo_config",
        "//docs:markdown",
        "//evaluations:records",
        "//teachers_teammate:all_sources",
        "//tools:all_sources",
        "//tools/dev:all_sources",
    ],
    deps = _PKG_LIB,
)

app_test(
    "domain/test_context_budget.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_model_listing.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "services/test_freshness.py",
    deps = _REQUESTS_DEPS + _FORMAT_DEPS + _RUN_LIB + _INFRASTRUCTURE_LIB + ["//tests:catalog_patch"],
)

app_test(
    "domain/test_cache_keys.py",
    deps = _CORE_LIB,
)

app_test(
    "adapters/test_cache_keys_golden.py",
    deps = _REQUESTS_DEPS + _FORMAT_DEPS + _ENGINES_LIB + _INFRASTRUCTURE_LIB,
)

app_test(
    "services/test_file_processor.py",
    deps = _REQUESTS_DEPS + _ENGINES_DEPS + _ALIGN_DEPS + _RUN_LIB + _INFRASTRUCTURE_LIB + _TEXTS_LIB + [
        ":fake_document_writer",
        ":fake_input_reader",
        ":fake_page_reader",
        ":fake_port",
        "@ocr_test_dependencies//python_docx:pkg",
    ],
)

app_test(
    "adapters/test_preview_image_store.py",
    deps = _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_input_provider_factory.py",
    deps = _PDF_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "services/test_scan_places.py",
    deps = _ALIGN_DEPS + _ENGINES_DEPS,
)

app_test(
    "services/test_page_reading.py",
    deps = _ALIGN_DEPS + _ENGINES_DEPS + _INFRASTRUCTURE_LIB + [":fake_page_reader"],
)

app_test(
    "adapters/test_input_files.py",
    deps = _PDF_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "services/test_preprocess_service.py",
    deps = _RUN_LIB + _INFRASTRUCTURE_LIB + [":fake_input_reader"],
)

app_test(
    "services/test_stages.py",
    deps = _RUN_LIB + ["//tests:properties"] + [
        ":fake_model_files",
        ":fake_page_reader",
    ],
)

app_test(
    "services/test_engines_for.py",
    deps = _COMPOSITION_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + [":fake_page_reader"],
)

app_test(
    "services/test_run_files.py",
    deps = _FORMAT_DEPS + _REQUESTS_DEPS + _ALIGN_DEPS + _RUN_LIB + _TEXTS_LIB,
)

app_test(
    "services/test_run_timing.py",
    deps = _RUN_LIB + _APPLICATION_LIB,
)

# A GUI test builds real widgets and a real window, and a loaded runner runs a dozen of them at
# once: the 60 s a ``small`` test gets is not enough headroom, so every ``test_gui_*`` is
# ``medium``.  A timeout is a flake, and a flake hides the failure it should report.
app_test(
    "gui/test_gui_config_panel.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_readiness.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_check_page.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_results_table.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + _AI_RESOURCES_LIB,
)

# The panel's settings and the run they make, without a widget.
app_test(
    "gui/test_panel_values.py",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

# The queue's rules without a widget: what a run takes, opens and marks, and how it is drawn.
app_test(
    "gui/test_queue_model.py",
    deps = _GUI_DEPS + _PIPELINE_DEPS + [
        ":gui_harness",
        "//teachers_teammate:gui_layer_lib",
    ],
)

app_test(
    "gui/test_gui_what_is_sent.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_check_controller.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

py_library(
    name = "gui_main_window_helpers",
    srcs = ["gui/_main_window_helpers.py"],
    deps = _RUN_LIB + _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + [
        ":fake_settings_store",
        ":gui_drivers",
        ":gui_harness",
        ":scripted_worker",
        "//teachers_teammate:gui_layer_lib",
        "@ocr_test_dependencies//pytest:pkg",
    ] + _AI_RESOURCES_LIB,
)

# The main window's tests by topic: one file per part of the window, so each runs on its own.
_MAIN_WINDOW_DEPS = _GUI_DEPS + _PIPELINE_DEPS + [
    "//teachers_teammate:gui_layer_lib",
    ":fake_settings_store",
    ":gui_harness",
    ":gui_main_window_helpers",
]

app_test(
    "gui/test_gui_main_window_run.py",
    size = "medium",
    deps = _RUN_LIB + _MAIN_WINDOW_DEPS + _AI_RESOURCES_LIB + _CLI_LIB,
)

app_test(
    "gui/test_gui_main_window_stop_and_close.py",
    size = "medium",
    deps = _MAIN_WINDOW_DEPS + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_main_window_check.py",
    size = "medium",
    deps = _MAIN_WINDOW_DEPS + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_main_window_settings.py",
    size = "medium",
    deps = _RUN_LIB + _COMPOSITION_LIB + _MAIN_WINDOW_DEPS + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_main_window_export.py",
    size = "medium",
    deps = _MAIN_WINDOW_DEPS + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_main_window_readiness.py",
    size = "medium",
    deps = _RUN_LIB + _MAIN_WINDOW_DEPS + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_main_window_update.py",
    size = "medium",
    deps = _MAIN_WINDOW_DEPS + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_compare_window.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_long_job.py",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_ollama_status_line.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_worker.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_error_hooks.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_errors.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_prompt_dialog.py",
    size = "medium",
    extra_srcs = ["gui/_settings_stubs.py"],
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + _AI_RESOURCES_LIB,
)

# Where the API keys are kept: the system keychain, else the app's settings file.  No window:
# the store reads QSettings without one.
app_test(
    "services/test_credential_store.py",
    deps = _COMPOSITION_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + [
        ":fake_keyring",
        ":fake_secret_store",
    ],
)

app_test(
    "gui/test_gui_general_page.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + [
        ":gui_harness",
        "//teachers_teammate:gui_layer_lib",
    ] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_run_controller.py",
    size = "medium",
    deps = _RUN_LIB + _MAIN_WINDOW_DEPS + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_run_log.py",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_run_session.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_run_start.py",
    size = "medium",
    deps = _RUN_LIB + _GUI_DEPS + _PIPELINE_DEPS + _CLI_LIB + [
        ":fake_ollama",
        ":gui_harness",
        "//teachers_teammate:gui_layer_lib",
        "@ocr_test_dependencies//ollama:pkg",
    ] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_run_status.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_settings_pages.py",
    size = "medium",
    extra_srcs = [
        "gui/_settings_stubs.py",
    ],
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [
        ":fake_keyring",
        ":gui_harness",
    ] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_settings_window.py",
    size = "medium",
    extra_srcs = [
        "gui/_settings_stubs.py",
    ],
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [
        ":fake_keyring",
        ":gui_harness",
    ] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_setup_assistant.py",
    size = "medium",
    extra_srcs = [
        "gui/_settings_stubs.py",
    ],
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":fake_keyring"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_setup_flow.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + _AI_RESOURCES_LIB,
)

# The whole wizard, end to end: the real pages, the real service, real threads, a real HTTP
# conversation with a fake Ollama and the real MainWindow writing a real ocr.toml.
app_test(
    "gui/test_gui_setup_walkthrough.py",
    size = "medium",
    extra_srcs = [
        "gui/_settings_stubs.py",
    ],
    tags = ["walkthrough"],
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + [
        "//teachers_teammate:gui_layer_lib",
        "@ocr_test_dependencies//ollama:pkg",
    ] + [
        ":fake_hardware_probe",
        ":fake_ollama",
        ":fake_ollama_program",
        ":gui_harness",
    ] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_setup_pages.py",
    size = "medium",
    extra_srcs = [
        "gui/_settings_stubs.py",
    ],
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_plain_map.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

# The plain map's round trip: a position that holds real text comes back as its offset.
app_test(
    "gui/test_gui_plain_map_properties.py",
    size = "medium",
    deps = _GUI_DEPS +
           _PIPELINE_DEPS + [
        "//teachers_teammate:gui_layer_lib",
        "//tests:properties",
    ],
)

app_test(
    "gui/test_gui_check_style.py",
    size = "medium",
    extra_srcs = ["gui/_wcag.py"],
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_theme.py",
    size = "medium",
    extra_srcs = ["gui/_wcag.py"],
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_text_views.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_check_body.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_scan_link.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_side_panel.py",
    size = "medium",
    extra_srcs = ["gui/_wcag.py"],
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_window_geometry.py",
    size = "medium",
    extra_srcs = [
        "gui/_settings_stubs.py",
    ],
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_scan_view.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_formatted_text.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_chart_widget.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_widgets.py",
    size = "medium",
    data = ["//teachers_teammate:assets"],
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "adapters/test_anonymizer.py",
    deps = _INFRASTRUCTURE_LIB + [":fake_model_files"],
)

app_test(
    "gui/test_gui_anonymizer_widget.py",
    size = "medium",
    extra_srcs = [
        "gui/_settings_stubs.py",
    ],
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_privacy_settings.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "domain/test_anonymization_mask.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "gui/test_gui_privacy_view.py",
    size = "medium",
    deps = _RUN_LIB + _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_dialogs.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_qsettings.py",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_addon_installer_dialog.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_update_check.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_ocr_config_selector.py",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_speed_panel.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_hardware_profile_selector.py",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_background.py",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_model_item_delegate.py",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_model_wording.py",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"],
)

app_test(
    "gui/test_gui_install_round.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_addons_tabs.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_addons_page.py",
    size = "medium",
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + [
        "//teachers_teammate:gui_layer_lib",
        "@ocr_test_dependencies//ollama:pkg",
    ] + [
        ":fake_ollama",
        ":gui_harness",
    ] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_lifecycle.py",
    size = "medium",
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_bootstrap.py",
    size = "medium",
    deps = _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [":gui_harness"] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_gui_start_up.py",
    size = "medium",
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + ["//teachers_teammate:gui_layer_lib"] + [
        ":gui_harness",
    ] + _AI_RESOURCES_LIB,
)

app_test(
    "gui/test_service_stubs.py",
    deps = _COMPOSITION_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + _AI_RESOURCES_LIB,
)

app_test(
    "integration/test_pipeline_proofreading.py",
    deps = _COMPOSITION_LIB + _RUN_LIB + _PIPELINE_DEPS + _INFRASTRUCTURE_LIB + ["@ocr_test_dependencies//ollama:pkg"] + [
        ":fake_ollama",
    ] + [":docx_text"],
)

# One request shape: a run, a comparison, the speed test and a tool send the same bytes.
app_test(
    "integration/test_one_request_shape.py",
    deps = _COMPOSITION_LIB + _RUN_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + [
        ":fake_ollama",
        ":fake_ollama_program",
        ":fake_server_discovery",
        "//tools/evaluation:core",
        "//tools/evaluation:run",
        "@ocr_test_dependencies//ollama:pkg",
    ] + _AI_RESOURCES_LIB,
)

app_test(
    "integration/test_log_holds_no_error_words.py",
    deps = _COMPOSITION_LIB + _RUN_LIB + _PIPELINE_DEPS + _APPLICATION_LIB + ["@ocr_test_dependencies//ollama:pkg"] + [
        ":fake_ollama",
    ],
)

app_test(
    "integration/test_pipeline_scenarios.py",
    data = _READER_MODEL_DATA,
    env = _READER_MODEL_ENV,
    deps = _COMPOSITION_LIB + _RUN_LIB + _PIPELINE_DEPS + _INFRASTRUCTURE_LIB + [
        ":fake_corrector",
        ":fake_page_reader",
    ],
)

app_test(
    "integration/test_pipeline_teacher_work.py",
    data = _READER_MODEL_DATA,
    env = _READER_MODEL_ENV,
    deps = _COMPOSITION_LIB + _RUN_LIB + _PIPELINE_DEPS + _INFRASTRUCTURE_LIB + [
        ":fake_corrector",
        ":fake_reader",
    ] + [":docx_text"],
)

app_test(
    "domain/test_install_item.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "domain/test_local_models.py",
    deps = _DOMAIN_LIB,
)

app_test(
    "adapters/test_model_store.py",
    deps = _REQUESTS_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_ppocr_detect.py",
    deps = _CV_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_ppocr_reading_order.py",
    deps = _CV_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_ppocr_recognise.py",
    deps = _CV_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_ppocr_engine.py",
    deps = _CV_DEPS + _REQUESTS_DEPS + _INFRASTRUCTURE_LIB + _TEXTS_LIB,
)

app_test(
    "integration/test_ppocr_models.py",
    size = "medium",
    data = ["//tests/fixtures:umlaut_line.png"] + _READER_MODEL_DATA,
    env = _READER_MODEL_ENV,
    deps = _PIPELINE_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "integration/test_ppocr_golden_reading.py",
    data = _READER_MODEL_DATA,
    env = _READER_MODEL_ENV,
    deps = _CV_DEPS + _IMAGE_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "tools/test_no_retired_engines.py",
    data = ["//teachers_teammate:all_sources"],
    deps = _PKG_LIB,
)

app_test(
    "tools/test_no_sentence_review_in_the_app.py",
    data = ["//teachers_teammate:all_sources"],
    deps = _PKG_LIB,
)

app_test(
    "adapters/test_preprocessing_auto.py",
    extra_srcs = ["adapters/preprocessing_auto_golden_data.py"],
    deps = _PIPELINE_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "adapters/test_preprocessing_auto_golden.py",
    extra_srcs = ["adapters/preprocessing_auto_golden_data.py"],
    deps = _PIPELINE_DEPS + _INFRASTRUCTURE_LIB,
)

app_test(
    "integration/test_page_models.py",
    size = "medium",
    data = _PAGE_MODEL_DATA,
    env = _PAGE_MODEL_ENV,
    extra_srcs = ["adapters/preprocessing_auto_golden_data.py"],
    deps = _PIPELINE_DEPS + _INFRASTRUCTURE_LIB,
)

# The whole app as a teacher uses it: the walkthrough script builds the real main window, runs
# the real reader and page models over three documents, and checks what the app did.  Large
# because the run over the documents is the slow part.
app_test(
    "gui/test_gui_main_walkthrough.py",
    size = "large",
    data = _READER_MODEL_DATA + _PAGE_MODEL_DATA,
    env = _MODEL_ENV,
    extra_srcs = _WALK_SRCS + [
        "e2e/walk_checked.py",
        "fakes/serve_stand_in.py",
    ],
    tags = ["walkthrough"],
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + [
        ":fake_ollama",
        "//teachers_teammate:gui_layer_lib",
        # The proofreading walk talks to the real ``ollama`` client.
        "@ocr_test_dependencies//ollama:pkg",
    ],
)

# The walk over the data an earlier version left: the same window, the same reader, and a
# settings file written by hand where an installer job has what the old version's walk left.
app_test(
    "gui/test_gui_upgrade_walk.py",
    size = "large",
    data = _READER_MODEL_DATA + _PAGE_MODEL_DATA,
    env = _MODEL_ENV,
    extra_srcs = _WALK_SRCS,
    tags = ["walkthrough"],
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + [
        "//teachers_teammate:gui_layer_lib",
        "//teachers_teammate:infrastructure_lib",
    ],
)

# A journey of its own: a teacher whose text leaves the computer, the questions the run asks, and
# what it sent.  Its documents are text files, so no reader model is needed, and no name model is
# installed: this is the walk a bundle runs, which has no add-on until one is installed.
app_test(
    "gui/test_gui_walk_privacy.py",
    size = "large",
    extra_srcs = _WALK_SRCS + _WALK_RUNNER_SRCS,
    tags = ["walkthrough"],
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + [
        ":fake_ollama",
        "//teachers_teammate:gui_layer_lib",
        "@ocr_test_dependencies//ollama:pkg",
    ],
)

# The key of an online service, saved in Settings, found after a start and removed.  The child runs
# with a home folder of its own, so the machine's secret store is never asked.
app_test(
    "gui/test_gui_walk_keys.py",
    size = "large",
    extra_srcs = _WALK_SRCS + _WALK_RUNNER_SRCS,
    tags = ["walkthrough"],
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + [
        ":fake_ollama",
        "//teachers_teammate:gui_layer_lib",
        "@ocr_test_dependencies//ollama:pkg",
    ],
)

# The same walk where the name model is installed: what it sent in place of the names, the address
# and the number, and the names hidden on the screen.  The model is a wheel the walk unpacks itself.
app_test(
    "gui/test_gui_walk_names.py",
    size = "large",
    data = ["@spacy_xx_ent_wiki_sm//file"],
    env = {"SPACY_XX_ENT_WIKI_SM": "$(rlocationpath @spacy_xx_ent_wiki_sm//file)"},
    extra_srcs = _WALK_SRCS + _WALK_RUNNER_SRCS,
    tags = ["walkthrough"],
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + [
        ":fake_ollama",
        "//teachers_teammate:gui_layer_lib",
        "@ocr_test_dependencies//ollama:pkg",
        "@ocr_test_dependencies//spacy:pkg",
    ],
)

# A journey of its own: the work a teacher does on a correction, the run by hand that replaces a
# stage, and what the stored results keep and drop.  Its documents are text files, so no reader
# model is needed.
app_test(
    "gui/test_gui_walk_maintenance.py",
    size = "large",
    extra_srcs = _WALK_SRCS + _WALK_RUNNER_SRCS,
    tags = ["walkthrough"],
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + [
        ":fake_ollama",
        "//teachers_teammate:gui_layer_lib",
        "@ocr_test_dependencies//ollama:pkg",
    ],
)

# A journey of its own: the assistant a first start opens, and the setup it leaves behind.  It writes
# no settings file, so the app opens the assistant by itself; typed texts keep the setup to one model,
# which the stand-in serves, so nothing is downloaded from the network.
app_test(
    "gui/test_gui_walk_setup.py",
    size = "large",
    extra_srcs = _WALK_SRCS + _WALK_RUNNER_SRCS,
    tags = ["walkthrough"],
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + [
        ":fake_ollama",
        "//teachers_teammate:gui_layer_lib",
        "@ocr_test_dependencies//ollama:pkg",
    ],
)

# A journey of its own: a worksheet's header, its tasks and its form labels are the same in every
# document, so a run leaves them alone.  Its documents are text files, so no reader model is needed.
app_test(
    "gui/test_gui_walk_worksheets.py",
    size = "large",
    extra_srcs = _WALK_SRCS + _WALK_RUNNER_SRCS,
    tags = ["walkthrough"],
    deps = _COMPOSITION_LIB + _GUI_DEPS + _PIPELINE_DEPS + [
        ":fake_ollama",
        "//teachers_teammate:gui_layer_lib",
        "@ocr_test_dependencies//ollama:pkg",
    ],
)

# What those scripts may import: they also run inside the shipped bundle, which carries no tests.
app_test(
    "harness/test_walkthrough_imports.py",
    extra_srcs = _WALK_SRCS + ["e2e/update_banner.py"],
    deps = _COMPOSITION_LIB,
)

# The tests that play the whole app (tag ``walkthrough``). CI runs them on a machine of their own
# (tools/ci/target_groups.py), so a growing walkthrough never slows the other groups.
test_suite(
    name = "walkthrough_tests",
    tags = ["walkthrough"],
)

# ── Test suite ────────────────────────────────────────────────────────────

# One suite per folder of ``tests/``, taken from the tag each ``py_test`` carries: a new test
# lands in its folder's suite by itself, and no list has to be kept in step.
# ``tests/architecture/test_test_targets.py`` holds the tags to the folders.
test_suite(
    name = "domain_tests",
    tags = ["domain"],
)

test_suite(
    name = "adapters_tests",
    tags = ["adapters"],
)

test_suite(
    name = "services_tests",
    tags = ["services"],
)

test_suite(
    name = "architecture_tests",
    tags = ["architecture"],
)

test_suite(
    name = "release_tests",
    tags = ["release"],
)

test_suite(
    name = "harness_tests",
    tags = ["harness"],
)

test_suite(
    name = "gui_tests",
    tags = ["gui"],
)

test_suite(
    name = "integration_tests",
    tags = ["integration"],
)

test_suite(
    name = "tools_tests",
    tags = ["tools"],
)

# The fast suite: the pure layers and the tests that scan the tree, no adapter, no window.
test_suite(
    name = "fast_tests",
    tests = [
        ":architecture_tests",
        ":domain_tests",
    ],
)

# Steps ② and ③ replayed on a stored run's step-① answers: the pieces, the exchange, the refusals,
# and ``evaluate replay`` against the fake server.
app_test(
    "tools/test_evaluation_replay.py",
    deps = _FORMAT_DEPS + _LANGCHAIN_DEPS + _REQUESTS_DEPS + [
        ":fake_ollama",
        ":fake_port",
        "//tools:evaluate",
        "//tools/evaluation:core",
        "//tools/evaluation:run",
        "//tools/evaluation:store",
        "@ocr_test_dependencies//ollama:pkg",
    ],
)
