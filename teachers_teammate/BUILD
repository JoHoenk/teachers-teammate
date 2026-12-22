load("@rules_python//python:defs.bzl", "py_library")
load("@rules_python//python:packaging.bzl", "py_package")
load(":wheel.bzl", "app_wheel")

# Exposed so the //:requirements* targets can stage it next to pyproject.toml when
# pip-compile expands the dynamic version (attr = teachers_teammate.__version__).
# wheel.bzl for the test that holds the wheel's license field to the app's license id.
# This BUILD for the test that holds every import to its library's deps.
exports_files(
    [
        "BUILD",
        "__init__.py",
        "wheel.bzl",
    ],
    visibility = [
        "//:__pkg__",
        "//tests:__pkg__",
    ],
)

# The package root and the exception types: what every layer below imports.
_PKG_SRCS = [
    "__init__.py",
    "exceptions.py",
    "messages.py",
]

# domain/: pure business concepts, no import from any other layer.
_DOMAIN_SRCS = [
    "domain/__init__.py",
    "domain/addon_packages.py",
    "domain/anonymization.py",
    "domain/correction_policy.py",
    "domain/context_budget.py",
    "domain/credentials.py",
    "domain/correction_prompts.py",
    "domain/data_location.py",
    "domain/document_edits.py",
    "domain/document_state.py",
    "domain/document_texts.py",
    "domain/document_view.py",
    "domain/engine_specs.py",
    "domain/evaluation.py",
    "domain/formatted_text.py",
    "domain/freshness.py",
    "domain/hardware_profile.py",
    "domain/input_payload.py",
    "domain/install_item.py",
    "domain/key_facts.py",
    "domain/language.py",
    "domain/local_models.py",
    "domain/markdown_parse.py",
    "domain/markdown_render.py",
    "domain/model_catalog.py",
    "domain/model_fit.py",
    "domain/model_listing.py",
    "domain/model_tags.py",
    "domain/name_models.py",
    "domain/ocr_engines.py",
    "domain/ocr_prompt.py",
    "domain/ocr_text.py",
    "domain/offset_map.py",
    "domain/ollama_address.py",
    "domain/ollama_discovery.py",
    "domain/ollama_snapshot.py",
    "domain/output_document.py",
    "domain/output_files.py",
    "domain/page_layout.py",
    "domain/page_preview.py",
    "domain/page_preparation.py",
    "domain/pdf_text_layer.py",
    "domain/performance_estimate.py",
    "domain/plain_text.py",
    "domain/prompt_text.py",
    "domain/review_prompts.py",
    "domain/run_events.py",
    "domain/releases.py",
    "domain/request_figures.py",
    "domain/request_profile.py",
    "domain/requirements.py",
    "domain/proofreading/__init__.py",
    "domain/proofreading/carry.py",
    "domain/proofreading/compared_result.py",
    "domain/proofreading/edit_agreement.py",
    "domain/proofreading/edits.py",
    "domain/proofreading/markdown_shield.py",
    "domain/proofreading/marks.py",
    "domain/proofreading/model_comparison.py",
    "domain/proofreading/option_marks.py",
    "domain/proofreading/paragraph_gaps.py",
    "domain/proofreading/quotes.py",
    "domain/proofreading/result.py",
    "domain/proofreading/review.py",
    "domain/proofreading/sentences.py",
    "domain/proofreading/text_edits.py",
    "domain/proofreading/text_loss.py",
    "domain/proofreading/word_diff.py",
    "domain/providers.py",
    "domain/run_summary.py",
    "domain/setting_values.py",
    "domain/settings_notice.py",
    "domain/speed_records.py",
    "domain/speed_test_texts.py",
    "domain/stages.py",
    "domain/storage.py",
    "domain/system_facts.py",
    "domain/task_text.py",
    "domain/teacher_work.py",
    "domain/text.py",
    "domain/text_chunks.py",
    "domain/text_memos.py",
]

# The settings (config.py): depend on domain/ only.
_CORE_SRCS = [
    "atomic_file.py",
    "cache_keys.py",
    "config.py",
    "run_rules.py",
    "settings_schema.py",
]

# texts/: the sentences a teacher reads; depend on domain/ only.
_TEXTS_SRCS = [
    "texts/__init__.py",
    "texts/_types.py",
    "texts/addons.py",
    "texts/app.py",
    "texts/check.py",
    "texts/cli.py",
    "texts/compare.py",
    "texts/credentials.py",
    "texts/dialogs.py",
    "texts/fixes.py",
    "texts/issues.py",
    "texts/main_window.py",
    "texts/menus.py",
    "texts/messages.py",
    "texts/models.py",
    "texts/privacy.py",
    "texts/prompts.py",
    "texts/report.py",
    "texts/review.py",
    "texts/run.py",
    "texts/servers.py",
    "texts/settings.py",
    "texts/setup.py",
    "texts/speed.py",
    "texts/warnings.py",
]

# infrastructure/: concrete implementations; imports domain/ and the core modules.
_INFRASTRUCTURE_SRCS = [
    "infrastructure/__init__.py",
    "infrastructure/addon_folder.py",
    "infrastructure/addon_imports.py",
    "infrastructure/addon_licenses.py",
    "infrastructure/addon_list.py",
    "infrastructure/addon_pip.py",
    "infrastructure/addon_staging.py",
    "infrastructure/diagnostics.py",
    "infrastructure/anonymizer.py",
    "infrastructure/compare_store.py",
    "infrastructure/credential_store.py",
    "infrastructure/document_store.py",
    "infrastructure/document_writer.py",
    "infrastructure/docx_builder.py",
    "infrastructure/docx_comments.py",
    "infrastructure/file_discovery.py",
    "infrastructure/gpu_detector.py",
    "infrastructure/image_io.py",
    "infrastructure/input_files.py",
    "infrastructure/input_provider_factory.py",
    "infrastructure/key_facts.py",
    "infrastructure/input_providers.py",
    "infrastructure/json_record_file.py",
    "infrastructure/llm_factory.py",
    "infrastructure/logging_setup.py",
    "infrastructure/model_connections.py",
    "infrastructure/model_files.py",
    "infrastructure/ocr_formats/__init__.py",
    "infrastructure/ocr_formats/chandra_html.py",
    "infrastructure/ocr_formats/filters.py",
    "infrastructure/ocr_formats/markdown.py",
    "infrastructure/ocr_formats/plain.py",
    "infrastructure/ocr_processor.py",
    "infrastructure/ollama_client.py",
    "infrastructure/ollama_discovery.py",
    "infrastructure/ollama_host.py",
    "infrastructure/ollama_install.py",
    "infrastructure/ollama_request.py",
    "infrastructure/ollama_server_client.py",
    "infrastructure/ollama_stream.py",
    "infrastructure/onnx/__init__.py",
    "infrastructure/onnx/runner.py",
    "infrastructure/option_mark_store.py",
    "infrastructure/pip_addons.py",
    "infrastructure/power.py",
    "infrastructure/qt_log.py",
    "infrastructure/ppocr/__init__.py",
    "infrastructure/ppocr/detect.py",
    "infrastructure/ppocr/engine.py",
    "infrastructure/ppocr/reading_order.py",
    "infrastructure/ppocr/recognise.py",
    "infrastructure/preprocessing/__init__.py",
    "infrastructure/preprocessing/auto.py",
    "infrastructure/preprocessing/identity.py",
    "infrastructure/preprocessing/page_models.py",
    "infrastructure/preprocessing/recipes.py",
    "infrastructure/preprocessing/steps.py",
    "infrastructure/preview_image_store.py",
    "infrastructure/release_feed.py",
    "infrastructure/result_cache.py",
    "infrastructure/proofreading/__init__.py",
    "infrastructure/proofreading/langchain_port.py",
    "infrastructure/proofreading/ollama_port.py",
    "infrastructure/sending_answers_file.py",
    "infrastructure/settings_store.py",
    "infrastructure/spacy_models.py",
    "infrastructure/speed_store.py",
    "infrastructure/state_repository.py",
    "infrastructure/stored_files.py",
    "infrastructure/storage_root.py",
    "infrastructure/subprocess_utils.py",
    "infrastructure/system_locale.py",
    "infrastructure/teacher_work_store.py",
    "infrastructure/test_page.py",
    "infrastructure/wsl.py",
] + glob(["infrastructure/providers/*.py"])

# application/ports.py: the protocols an adapter satisfies and a service asks; a library of its own,
# below the infrastructure that names them.
_PORTS_SRCS = [
    "application/ports.py",
]

# application/engines/: the text engines.  Above the ports.
_ENGINES_SRCS = [
    "application/engines/__init__.py",
    "application/engines/_additions.py",
    "application/engines/_app_exchanges.py",
    "application/engines/_chunking.py",
    "application/engines/_content_review.py",
    "application/engines/_corrector.py",
    "application/engines/_engines.py",
    "application/engines/_exchanges.py",
    "application/engines/_page_preview.py",
    "application/engines/_page_reading.py",
    "application/engines/_proofread_text.py",
    "application/engines/_runner.py",
    "application/engines/_scan_places.py",
    "application/engines/_schemas.py",
    "application/engines/_specs.py",
    "application/engines/_text_first.py",
]

# application/ai_resources/: the AI resources, one component with one API (its ``__init__``).
# Above application/: it takes Privacy and the correction options through its constructor.
_AI_RESOURCES_SRCS = [
    "application/ai_resources/__init__.py",
    "application/ai_resources/_advice.py",
    "application/ai_resources/_downloads.py",
    "application/ai_resources/_models.py",
    "application/ai_resources/_offers.py",
    "application/ai_resources/_providers.py",
    "application/ai_resources/_servers.py",
    "application/ai_resources/_setup.py",
    "application/ai_resources/_speed.py",
    "application/ai_resources/_speed_test.py",
]

# application/: the service the adapters call; imports infrastructure/, domain/, core.
_APPLICATION_SRCS = [
    "application/__init__.py",
    "application/anonymization.py",
    "application/api_keys.py",
    "application/compare_candidates.py",
    "application/correction_options.py",
    "application/data_flow.py",
    "application/model_comparison.py",
    "application/releases.py",
    "application/sending_answers.py",
    "application/settings.py",
    "application/stored_results.py",
]

# application/documents/: the documents, one component with one API (its ``__init__``).  Above
# application/: it takes Privacy and the correction options through its constructor.
_DOCUMENTS_SRCS = [
    "application/documents/__init__.py",
    "application/documents/_check.py",
    "application/documents/_check_items.py",
    "application/documents/_commands.py",
    "application/documents/_export.py",
    "application/documents/_merged.py",
    "application/documents/_queries.py",
    "application/documents/_queue.py",
    "application/documents/_sent.py",
]

# application/run/: the run.  One component with one API (its ``__init__``) and private modules
# under it; it names no infrastructure module and asks the root for what it needs.
_RUN_SRCS = [
    "application/run/__init__.py",
    "application/run/_file.py",
    "application/run/_files.py",
    "application/run/_freshness.py",
    "application/run/_jobs.py",
    "application/run/_names.py",
    "application/run/_output.py",
    "application/run/_parts.py",
    "application/run/_preflight.py",
    "application/run/_preprocess.py",
    "application/run/_preview.py",
    "application/run/_proofreading.py",
    "application/run/_reading.py",
    "application/run/_results.py",
    "application/run/_review.py",
    "application/run/_samples.py",
    "application/run/_service.py",
    "application/run/_session.py",
    "application/run/_settings.py",
    "application/run/_shared.py",
    "application/run/_stages.py",
    "application/run/_task_text.py",
    "application/run/_task_text_pass.py",
    "application/run/_timing.py",
]

# The composition root: builds every adapter once and hands the services down.  Outside the
# layers, so it may name all of them.
_COMPOSITION_SRCS = [
    "composition.py",
    # The composition roots of the evaluation tools: a tool asks a model and handles a file the
    # way the app does, so it builds the app's own adapters.
    "tool_composition.py",
    "tool_files.py",
]

# The command-line adapter and the module entry point.
_CLI_SRCS = [
    "__main__.py",
    "cli.py",
    "cli_composition.py",
]

# Every non-GUI source, for the lint-only *_typed mirrors below.
_OCR_SRCS = (
    _PKG_SRCS +
    _DOMAIN_SRCS +
    _CORE_SRCS +
    _PORTS_SRCS +
    _TEXTS_SRCS +
    _ENGINES_SRCS +
    _INFRASTRUCTURE_SRCS +
    _AI_RESOURCES_SRCS +
    _APPLICATION_SRCS +
    _DOCUMENTS_SRCS +
    _RUN_SRCS +
    _COMPOSITION_SRCS +
    _CLI_SRCS
)

_GUI_SRCS = [
    "gui/__init__.py",
    "gui/__main__.py",
    "gui/_addon_installer_dialog.py",
    "gui/_ai_services.py",
    "gui/_anonymizer_config_widget.py",
    "gui/_anonymizer_settings.py",
    "gui/_app_bootstrap.py",
    "gui/_background.py",
    "gui/_busy.py",
    "gui/_chart_widget.py",
    "gui/_check_controller.py",
    "gui/_check_edits.py",
    "gui/_compare_launcher.py",
    "gui/_privacy_view_controller.py",
    "gui/_collapsible_section.py",
    "gui/_config_panel.py",
    "gui/_constants.py",
    "gui/_data_flow_summary.py",
    "gui/_diff_widget.py",
    "gui/_dependency_guard_dialog.py",
    "gui/_dialogs.py",
    "gui/_download_jobs.py",
    "gui/_error_text.py",
    "gui/_errors.py",
    "gui/_export_controller.py",
    "gui/_export_menu.py",
    "gui/_fix_targets.py",
    "gui/_flow_confirm.py",
    "gui/_formatted_text.py",
    "gui/_help_dialog.py",
    "gui/_handles.py",
    "gui/_html.py",
    "gui/_hardware_probe.py",
    "gui/_hardware_profile_selector.py",
    "gui/_image_utils.py",
    "gui/_image_view.py",
    "gui/_input_selection.py",
    "gui/_install_round.py",
    "gui/_long_job.py",
    "gui/_main_window.py",
    "gui/_menu_bar.py",
    "gui/_model_fetch.py",
    "gui/_model_guidance.py",
    "gui/_model_item_delegate.py",
    "gui/_ocr_config_selector.py",
    "gui/_ollama_status_line.py",
    "gui/_package_hint.py",
    "gui/_panel_values.py",
    "gui/_server_card.py",
    "gui/_settings_file.py",
    "gui/_settings_launcher.py",
    "gui/_setup_launcher.py",
    "gui/_stage_guard.py",
    "gui/_step_section.py",
    "gui/_update_banner.py",
    "gui/_window_services.py",
    "gui/_path_row.py",
    "gui/_preprocess_preview.py",
    "gui/_privacy_settings.py",
    "gui/_prompt_editor.py",
    "gui/_pull_manager.py",
    "gui/_qsettings.py",
    "gui/_qt.py",
    "gui/_queue_model.py",
    "gui/_readiness_controller.py",
    "gui/_readiness_line.py",
    "gui/_results_step.py",
    "gui/_results_table.py",
    "gui/_run_controller.py",
    "gui/_run_log.py",
    "gui/_run_session.py",
    "gui/_run_start.py",
    "gui/_run_status.py",
    "gui/_stats_widget.py",
    "gui/_system_monitor.py",
    "gui/_theme.py",
    "gui/_timers.py",
    "gui/_types.py",
    "gui/_update_check.py",
    "gui/_view_settings.py",
    "gui/_what_is_sent_dialog.py",
    "gui/_window_geometry.py",
    "gui/_worker.py",
    "gui/check/__init__.py",
    "gui/check/_page.py",
    "gui/check/_flow.py",
    "gui/check/_masking.py",
    "gui/check/_plain_map.py",
    "gui/check/_run_strip.py",
    "gui/check/_scan_link.py",
    "gui/check/_scan_view.py",
    "gui/check/_side_panel.py",
    "gui/check/_style.py",
    "gui/check/_text_views.py",
    "gui/compare/__init__.py",
    "gui/compare/_changes.py",
    "gui/compare/_job.py",
    "gui/compare/_models.py",
    "gui/compare/_overview.py",
    "gui/compare/_rows.py",
    "gui/compare/_side_by_side.py",
    "gui/compare/_window.py",
    "gui/composition.py",
    "gui/settings/__init__.py",
    "gui/settings/_addons_page.py",
    "gui/settings/_ai_models_page.py",
    "gui/settings/_ai_service_section.py",
    "gui/settings/_ai_setup_page.py",
    "gui/settings/_computer_box.py",
    "gui/settings/_credentials.py",
    "gui/settings/_general_page.py",
    "gui/settings/_online_services_page.py",
    "gui/settings/_page.py",
    "gui/settings/_privacy_page.py",
    "gui/settings/_scan_quality_page.py",
    "gui/settings/_server_search_dialog.py",
    "gui/settings/_speed_panel.py",
    "gui/settings/_stored_results_box.py",
    "gui/settings/_window.py",
    "gui/settings/addons/__init__.py",
    "gui/settings/addons/_common.py",
    "gui/settings/addons/_detection.py",
    "gui/settings/addons/_install_status.py",
    "gui/settings/addons/_name_detection_tab.py",
    "gui/settings/addons/_ollama_models_tab.py",
    "gui/settings/addons/_providers_tab.py",
    "gui/settings/addons/_update_banner.py",
    "gui/setup/__init__.py",
    "gui/setup/_assistant.py",
    "gui/setup/_context.py",
    "gui/setup/_flow.py",
    "gui/setup/_pages.py",
    "gui/setup/_summary.py",
    # Import GUI modules (the smoke test) and are only run by the installed app.
    "frozen_entry.py",
    "frozen_modes.py",
]

# Third-party deps used ONLY to give the ty lint aspect real type
# resolution (PySide6, numpy, spaCy, …). They must NOT be added to ocr_lib/
# gui_lib: those feed py_package/py_wheel, which would then bundle the packages
# into the wheel. The *_typed targets below exist purely for the lint targets.
_TYPED_DEPS_OCR = [
    "@ocr_test_dependencies//httpx:pkg",
    # keyring and PySide6: the credential store (infrastructure) reads the keychain and QSettings.
    "@ocr_test_dependencies//keyring:pkg",
    # LangChain and one package per online service: every install carries them.
    "@ocr_test_dependencies//langchain_anthropic:pkg",
    "@ocr_test_dependencies//langchain_cohere:pkg",
    "@ocr_test_dependencies//langchain_core:pkg",
    "@ocr_test_dependencies//langchain_google_genai:pkg",
    "@ocr_test_dependencies//langchain_mistralai:pkg",
    "@ocr_test_dependencies//langchain_openai:pkg",
    "@ocr_test_dependencies//lxml:pkg",
    "@ocr_test_dependencies//markdown_it_py:pkg",
    "@ocr_test_dependencies//numpy:pkg",
    "@ocr_test_dependencies//ollama:pkg",
    "@ocr_test_dependencies//opencv_python_headless:pkg",
    "@ocr_test_dependencies//pillow:pkg",
    "@ocr_test_dependencies//platformdirs:pkg",
    "@ocr_test_dependencies//psutil:pkg",
    "@ocr_test_dependencies//pydantic:pkg",
    "@ocr_test_dependencies//pypdfium2:pkg",
    "@ocr_test_dependencies//pyside6_essentials:pkg",
    "@ocr_test_dependencies//python_docx:pkg",
    "@ocr_test_dependencies//pyyaml:pkg",
    # rapidfuzz: the character alignment of a page's lines against the text read from it.
    "@ocr_test_dependencies//rapidfuzz:pkg",
    "@ocr_test_dependencies//requests:pkg",
    "@ocr_test_dependencies//shiboken6:pkg",
    "@ocr_test_dependencies//spacy:pkg",
]

_TYPED_DEPS_GUI = [
    "@ocr_test_dependencies//psutil:pkg",
    "@ocr_test_dependencies//qdarkstyle:pkg",
]

# One library per layer, with the real import direction as `deps`, so a test lists the layer it
# needs and Bazel reruns it only when that layer (or one below it) changes -- not on every edit
# anywhere in the package.  The layers form a DAG (domain imports nothing above it, application
# never imports gui, ...): a new import that points upwards is an ImportError in the tests of the
# lower layer, which only depend on what is listed here.
py_library(
    name = "pkg_lib",
    srcs = _PKG_SRCS,
    visibility = ["//visibility:public"],
)

py_library(
    name = "domain_lib",
    srcs = _DOMAIN_SRCS,
    visibility = ["//visibility:public"],
    deps = [":pkg_lib"],
)

py_library(
    name = "core_lib",
    srcs = _CORE_SRCS,
    visibility = ["//visibility:public"],
    deps = [
        ":domain_lib",
        ":pkg_lib",
    ],
)

py_library(
    name = "ports_lib",
    srcs = _PORTS_SRCS,
    visibility = ["//visibility:public"],
    deps = [
        ":core_lib",
        ":domain_lib",
        ":pkg_lib",
    ],
)

py_library(
    name = "texts_lib",
    srcs = _TEXTS_SRCS,
    visibility = ["//visibility:public"],
    deps = [
        ":domain_lib",
        ":pkg_lib",
    ],
)

py_library(
    name = "engines_lib",
    srcs = _ENGINES_SRCS,
    visibility = ["//visibility:public"],
    deps = [
        ":core_lib",
        ":domain_lib",
        ":pkg_lib",
        ":ports_lib",
        # rapidfuzz: the character alignment that places a scan's lines in its text.
        "@ocr_test_dependencies//rapidfuzz:pkg",
    ],
)

py_library(
    name = "infrastructure_lib",
    srcs = _INFRASTRUCTURE_SRCS,
    visibility = ["//visibility:public"],
    deps = [
        ":core_lib",
        ":domain_lib",
        ":pkg_lib",
        ":ports_lib",
    ],
)

py_library(
    name = "application_lib",
    srcs = _APPLICATION_SRCS,
    visibility = ["//visibility:public"],
    deps = [
        ":core_lib",
        ":domain_lib",
        ":engines_lib",
        ":pkg_lib",
        ":ports_lib",
    ],
)

py_library(
    name = "ai_resources_lib",
    srcs = _AI_RESOURCES_SRCS,
    visibility = ["//visibility:public"],
    deps = [
        ":application_lib",
        ":core_lib",
        ":domain_lib",
        ":engines_lib",
        ":pkg_lib",
        ":ports_lib",
    ],
)

py_library(
    name = "documents_lib",
    srcs = _DOCUMENTS_SRCS,
    visibility = ["//visibility:public"],
    deps = [
        ":application_lib",
        ":core_lib",
        ":domain_lib",
        ":pkg_lib",
        ":ports_lib",
    ],
)

py_library(
    name = "run_lib",
    srcs = _RUN_SRCS,
    visibility = ["//visibility:public"],
    deps = [
        ":ai_resources_lib",
        ":application_lib",
        ":core_lib",
        ":documents_lib",
        ":domain_lib",
        ":engines_lib",
        ":pkg_lib",
        ":ports_lib",
    ],
)

py_library(
    name = "composition_lib",
    srcs = _COMPOSITION_SRCS,
    visibility = ["//visibility:public"],
    deps = [
        ":ai_resources_lib",
        ":application_lib",
        ":core_lib",
        ":documents_lib",
        ":domain_lib",
        ":engines_lib",
        ":infrastructure_lib",
        ":pkg_lib",
        ":ports_lib",
        ":run_lib",
        ":texts_lib",
    ],
)

py_library(
    name = "cli_lib",
    srcs = _CLI_SRCS,
    visibility = ["//visibility:public"],
    deps = [
        ":ai_resources_lib",
        ":application_lib",
        ":composition_lib",
        ":core_lib",
        ":documents_lib",
        ":domain_lib",
        ":engines_lib",
        ":infrastructure_lib",
        ":pkg_lib",
        ":ports_lib",
        ":run_lib",
        ":texts_lib",
    ],
)

py_library(
    name = "gui_layer_lib",
    srcs = _GUI_SRCS,
    visibility = ["//visibility:public"],
    deps = [
        ":ai_resources_lib",
        ":application_lib",
        ":composition_lib",
        ":core_lib",
        ":documents_lib",
        ":domain_lib",
        ":engines_lib",
        ":infrastructure_lib",
        ":pkg_lib",
        ":ports_lib",
        ":run_lib",
        ":texts_lib",
    ],
)

# The whole non-GUI package and the whole package: what the wheel, the docs and the developer
# tools use.  A test should list the layer it needs instead (above), or it reruns on every edit.
py_library(
    name = "ocr_lib",
    visibility = ["//visibility:public"],
    deps = [
        ":ai_resources_lib",
        ":application_lib",
        ":cli_lib",
        ":composition_lib",
        ":core_lib",
        ":documents_lib",
        ":domain_lib",
        ":engines_lib",
        ":infrastructure_lib",
        ":pkg_lib",
        ":ports_lib",
        ":run_lib",
        ":texts_lib",
    ],
)

py_library(
    name = "gui_lib",
    visibility = ["//visibility:public"],
    deps = [
        ":gui_layer_lib",
        ":ocr_lib",
    ],
)

# Every Python file of the package, for the tests that scan the whole tree (the user-facing
# sentence ratchet, the layer imports). Never part of the wheel.
filegroup(
    name = "all_sources",
    srcs = glob(["**/*.py"]),
    visibility = ["//visibility:public"],
)

# The bundled assets: the icon, the user-facing license texts and the copy of the license
# inventory the Add-ons page reads.  The spec bundles the folder; the store test reads the copy.
filegroup(
    name = "assets",
    srcs = glob(["assets/**"]),
    visibility = ["//visibility:public"],
)

# Lint-only mirrors of ocr_lib/gui_lib that additionally depend on the runtime
# pip packages, so the rules_lint ty aspect resolves real types. Tagged
# "manual" and never referenced by the wheel — keep them out of //:ocr_pkg.
py_library(
    name = "ocr_lib_typed",
    srcs = _OCR_SRCS,
    tags = ["manual"],
    visibility = ["//visibility:public"],
    deps = _TYPED_DEPS_OCR,
)

py_library(
    name = "gui_lib_typed",
    srcs = _GUI_SRCS,
    tags = ["manual"],
    visibility = ["//visibility:public"],
    deps = [":ocr_lib_typed"] + _TYPED_DEPS_GUI,
)

# The help pages the Help window reads. The bundle and a source checkout have them in docs/; a
# wheel has no docs/ folder, so they are copied into the package (gui/_help_dialog.py looks in
# `<package>/_docs` after `docs/`).
genrule(
    name = "wheel_docs",
    srcs = [
        "//docs:advanced_user_guide.md",
        "//docs:index.md",
        "//docs:using_the_app.md",
    ],
    outs = [
        "_docs/advanced_user_guide.md",
        "_docs/index.md",
        "_docs/using_the_app.md",
    ],
    cmd = " && ".join([
        "cp $(location //docs:advanced_user_guide.md) $(location _docs/advanced_user_guide.md)",
        "cp $(location //docs:index.md) $(location _docs/index.md)",
        "cp $(location //docs:using_the_app.md) $(location _docs/using_the_app.md)",
    ]),
)

# The model files every install carries: the built-in reader's two sets and the page models'.
# Sizes and hashes live only in domain/local_models.py, which place_models checks each file
# against. The srcs name the downloads in that module's order, and the outs repeat the folder
# each model lands in, because a genrule declares its outputs.
genrule(
    name = "wheel_models",
    srcs = [
        "@ppocr_small_det_onnx//file",
        "@ppocr_small_det_yml//file",
        "@ppocr_small_rec_onnx//file",
        "@ppocr_small_rec_yml//file",
        "@doc_ori_onnx//file",
        "@doc_ori_yml//file",
        "@uvdoc_onnx//file",
        "@uvdoc_yml//file",
    ],
    outs = [
        "_models/PP-OCRv6_small_det_onnx/28fe5895c24fd108c19eb3e8479f4ab385fbfc62/inference.onnx",
        "_models/PP-OCRv6_small_det_onnx/28fe5895c24fd108c19eb3e8479f4ab385fbfc62/inference.yml",
        "_models/PP-OCRv6_small_det_onnx/28fe5895c24fd108c19eb3e8479f4ab385fbfc62/.verified",
        "_models/PP-OCRv6_small_rec_onnx/b8f84f0b80c529de40b4fbb3544b84fa7233a513/inference.onnx",
        "_models/PP-OCRv6_small_rec_onnx/b8f84f0b80c529de40b4fbb3544b84fa7233a513/inference.yml",
        "_models/PP-OCRv6_small_rec_onnx/b8f84f0b80c529de40b4fbb3544b84fa7233a513/.verified",
        "_models/PP-LCNet_x1_0_doc_ori_onnx/7330ab7039123e46af2dc03154b9969aa412c61d/inference.onnx",
        "_models/PP-LCNet_x1_0_doc_ori_onnx/7330ab7039123e46af2dc03154b9969aa412c61d/inference.yml",
        "_models/PP-LCNet_x1_0_doc_ori_onnx/7330ab7039123e46af2dc03154b9969aa412c61d/.verified",
        "_models/UVDoc_onnx/3bcf535371727d11e783101f79a504c68848aae3/inference.onnx",
        "_models/UVDoc_onnx/3bcf535371727d11e783101f79a504c68848aae3/inference.yml",
        "_models/UVDoc_onnx/3bcf535371727d11e783101f79a504c68848aae3/.verified",
    ],
    cmd = " ".join([
        "$(execpath //tools/build:place_models)",
        "$(RULEDIR)/_models",
        "$(location @ppocr_small_det_onnx//file)",
        "$(location @ppocr_small_det_yml//file)",
        "$(location @ppocr_small_rec_onnx//file)",
        "$(location @ppocr_small_rec_yml//file)",
        "$(location @doc_ori_onnx//file)",
        "$(location @doc_ori_yml//file)",
        "$(location @uvdoc_onnx//file)",
        "$(location @uvdoc_yml//file)",
    ]),
    tools = ["//tools/build:place_models"],
)

# What the wheel carries besides Python files: the assets the GUI loads and the help pages. An
# explicit list, not a glob: assets/ also gets the generated .ico/.icns on a build machine.
# (The license inventory copy and the licenses page are read by the Add-ons page and the About
# dialog.)
filegroup(
    name = "wheel_data",
    srcs = [
        "assets/LICENSE.txt",
        "assets/teachers_teammate.png",
        "assets/teachers_teammate_icon.png",
        "assets/third_party_inventory.csv",
        "assets/third_party_licenses.txt",
        ":wheel_docs",
        ":wheel_models",
    ],
)

# The whole package, GUI included: the wheel installs `teachers-teammate-gui` as well as the
# command line. tests/release/test_wheel.py holds it to pyproject.toml and to the sources.
py_package(
    name = "ocr_pkg",
    packages = ["teachers_teammate"],
    deps = [
        ":gui_lib",
        ":wheel_data",
    ],
)

# The wheel's Requires-Dist is generated from pyproject.toml's [project.dependencies], so there is
# a single source of truth for pip deps. `test` and `dev` are tooling and stay out.
genrule(
    name = "wheel_requires",
    srcs = ["//:pyproject.toml"],
    outs = ["wheel_requires.txt"],
    cmd = " ".join([
        "$(execpath //tools/release:extract_wheel_requires)",
        "$(execpath //:pyproject.toml)",
        "$(execpath wheel_requires.txt)",
    ]),
    tools = ["//tools/release:extract_wheel_requires"],
)

# The version in ``teachers_teammate/__init__.py``: an unstamped build is installable, and
# ``tests/release/test_wheel.py`` compares the two.
app_wheel(
    name = "teachers_teammate_wheel",
    version = "0.0.0.dev0",
)

# A release build stamps the version: `--stamp --embed_label=<version>`. The file name is fixed
# before the substitution, so build `:teachers_teammate_release_wheel.dist` and publish the wheel
# in its folder.
app_wheel(
    name = "teachers_teammate_release_wheel",
    tags = ["manual"],
    version = "{BUILD_EMBED_LABEL}",
)

# Every module of the app, for the ratchet tests that keep teacher-facing text in
# ``teachers_teammate/texts`` and the look in ``gui/_theme.py``
# (tests/architecture/test_user_text_centralised.py, tests/architecture/test_styles_centralised.py).  A test
# parses the sources with ``ast``, so it needs them as data rather than as imports.
filegroup(
    name = "app_sources",
    srcs = glob(["**/*.py"]),
    visibility = ["//visibility:public"],
)
