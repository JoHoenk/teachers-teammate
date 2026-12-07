"""Guard tests for the one settings schema.

``teachers_teammate/settings_schema.py`` is the only place a settings key is declared.  These
tests fail when a key is added to one of the places that read it and not to the others: the
``Config`` fields, the panel's dict, the settings file.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from teachers_teammate.application.run import RunPreflight
from teachers_teammate.cli import run_cli
from teachers_teammate.cli_composition import cli_services
from teachers_teammate.config import (
    AnonymizerSettings,
    Config,
    OcrConfig,
    OutputConfig,
    ProofreadingConfig,
    ReviewConfig,
)
from teachers_teammate.infrastructure.settings_store import TomlSettingsFile
from teachers_teammate.domain.data_location import DataFlow
from teachers_teammate.domain.run_summary import RunSummary
from teachers_teammate.domain.settings_notice import SettingNoticeKind
from teachers_teammate.gui._types import SettingsDict
from teachers_teammate.domain.ollama_discovery import DEFAULT_SERVER_URL
from teachers_teammate.domain.providers import PROVIDERS
from teachers_teammate.settings_schema import (
    DEFAULTS,
    SETTINGS,
    LoadedSettings,
    SettingScope,
    normalize_saved_ollama_url,
    normalize_settings,
)

from ..gui._service_stubs import make_config_panel, services_of

_SCHEMA_KEYS = frozenset(setting.key for setting in SETTINGS)
_FILE_KEYS = frozenset(setting.key for setting in SETTINGS if setting.scope is SettingScope.FILE)
_RUN_KEYS = frozenset(setting.key for setting in SETTINGS if setting.scope is SettingScope.RUN)
_APP_KEYS = frozenset(setting.key for setting in SETTINGS if setting.scope is SettingScope.APP)

#: The OCR slice names two of its fields after the engine, not after the settings key.
_OCR_KEY_OF_FIELD = {"engine": "ocr_engine", "model": "ocr_model"}

#: The slices a :class:`~teachers_teammate.config.Config` is built from.
_SLICES = (
    Config,
    OcrConfig,
    ProofreadingConfig,
    ReviewConfig,
    OutputConfig,
    AnonymizerSettings,
)

#: The fields that carry no settings key: the caller's folders and the slices themselves, and the
#: OCR temperature, which is fixed for the app.
_NOT_A_KEY = frozenset(
    {
        "input_dir",
        "output_dir",
        "recursive",
        "ocr",
        "proofreading",
        "review",
        "output",
        "anonymizer",
        "temperature",
    }
)


def _key_of(descriptor: dataclasses.Field, owner: type) -> str:
    """Return the settings key *owner* reads *descriptor* from."""
    key = descriptor.metadata.get("settings_key")
    if key is not None:
        return str(key)
    return (
        (_OCR_KEY_OF_FIELD.get(descriptor.name, descriptor.name))
        if owner is OcrConfig
        else descriptor.name
    )


#: A value every key accepts and that is not its default, so a round trip proves the key is read.
_SAMPLES: dict[str, object] = {
    "input": "/tmp/in",
    "output": "/tmp/out",
    "recursive": True,
    "ocr_engine": "ppocr",
    "ocr_model": "some-reader:1b",
    "language": "German",
    "preprocess_method": "none",
    "ollama_url": "http://box:11434",
    "ocr_timeout": 60,
    "recognition_enabled": False,
    "scan_marks": False,
    "keep_awake": False,
    "check_for_updates": False,
    "results_keep_days": 30,
    "log_detail": "detailed",
    "pdf_render_dpi": 150,
    "pdf_text_layer": "never",
    "debug": True,
    "correction_enabled": False,
    "anonymization_enabled": True,
    "correction_provider": "openai",
    "correction_model": "gpt-x",
    "correction_notes": "Ignore missing capital letters in headings.",
    "correction_level": "C1",
    "explanation_language": "German",
    "correction_output": "text",
    "skip_task_text": False,
    "evaluation_enabled": True,
    "evaluate_provider": "openai",
    "evaluate_model": "gpt-y",
    "evaluate_prompt": "Review the content only.",
    "docx_format": "comments",
    "docx_enabled": True,
    "text_enabled": True,
    "text_anonymized_enabled": True,
    "anonymizer_primary_model": "de_core_news_sm",
    "anonymizer_secondary_model": "en_core_web_sm",
    "anonymizer_patterns": [("EMAIL", r"\S+@\S+")],
    "anonymizer_hide": ["Anna"],
    "anonymizer_keep": ["Anna Müller"],
    "hardware_profile": "16gb",
    "proofreading_context": "16384",
}


class _RecordingService:
    """The application service as the command line uses it: nothing refuses, the run is recorded."""

    def __init__(self) -> None:
        self.configs: list[Config] = []

    def list_providers(self) -> list[str]:
        return ["ollama", "openai"]

    def resolve_config_path(self, explicit: str | None) -> Path | None:
        return Path(explicit) if explicit else None

    def load(self, path: Path) -> LoadedSettings:
        return TomlSettingsFile().load(path)

    def describe_data_flow(self, config: Config) -> DataFlow:
        return DataFlow(())

    def check_run_preflight(self, config: Config, **kwargs: object) -> RunPreflight:
        return RunPreflight()

    def collect_input_files(self, config: Config) -> list[Path]:
        return []

    def run_preview_only(self, config: Config, files, /) -> RunSummary:
        raise AssertionError("the preview must not run")

    def download_reader(self, on_progress=None, cancel=None) -> None:
        raise AssertionError("nothing may be downloaded")

    def download_page_models(self, on_progress=None, cancel=None) -> None:
        raise AssertionError("nothing may be downloaded")

    def run_selected(self, config: Config, files, /, **kwargs: object) -> RunSummary:
        self.configs.append(config)
        return RunSummary()


def test_the_schema_lists_every_default_and_every_folder_key() -> None:
    """
    Given  the settings schema
    When   its keys are compared with the defaults and the folder keys
    Then   they are the same set, and no key is declared twice
    """
    assert _SCHEMA_KEYS == frozenset(DEFAULTS) | _FILE_KEYS
    assert len(_SCHEMA_KEYS) == len(SETTINGS)


def test_the_run_keys_are_the_fields_of_a_config_slice() -> None:
    """
    Given  the settings schema and the slices a Config is built from
    When   the settings key of every field is compared with the schema's run keys
    Then   the run keys are exactly those fields, each taken once: a key added to the schema and
           to no slice fails here, and so does a slice that reads a key of its own
           (an app-scope key such as ``check_for_updates`` is read by the window from the
           settings store, never by a run)
    """
    taken = [_key_of(field, owner) for owner in _SLICES for field in dataclasses.fields(owner)]
    keys = [key for key in taken if key not in _NOT_A_KEY]

    assert len(keys) == len(set(keys)), "a settings key is taken by two fields"
    assert set(keys) == _RUN_KEYS
    assert _APP_KEYS & frozenset(taken) == frozenset()


def test_the_panel_dict_holds_only_schema_keys() -> None:
    """
    Given  the dict the panel hands to the settings file
    When   its keys are compared with the schema
    Then   every one of them is a settings key
    """
    assert frozenset(SettingsDict.__annotations__) <= _SCHEMA_KEYS


def test_every_key_round_trips_through_the_file(tmp_path: Path) -> None:
    """
    Given  a value for every key of the schema, none of them the default
    When   they are written to a settings file and read back
    Then   every value comes back unchanged and nothing is reported as ignored
    """
    assert frozenset(_SAMPLES) == _SCHEMA_KEYS, "a new key needs a sample value"
    path = tmp_path / "ocr.toml"
    path.write_text(TomlSettingsFile().dump(dict(_SAMPLES)), encoding="utf-8")

    loaded = TomlSettingsFile().load(path)

    assert loaded.notices == ()
    for key, value in _SAMPLES.items():
        assert loaded.values[key] == value, key


def test_every_default_is_taken_as_it_is() -> None:
    """
    Given  the defaults of the schema
    When   they are normalised, as "restore defaults" does
    Then   every key comes back unchanged (the review prompt as "", its built-in marker) and
           nothing is reported as ignored, so a reset really resets every key
    """
    loaded = normalize_settings(DEFAULTS)

    assert loaded.notices == ()
    assert frozenset(loaded.values) == frozenset(DEFAULTS)
    assert loaded.values["anonymizer_patterns"] is None
    assert {key: value for key, value in loaded.values.items() if value != DEFAULTS[key]} == {
        "evaluate_prompt": ""
    }


@pytest.mark.parametrize("key", ["anonymizer_hide", "anonymizer_keep"])
def test_a_blank_hidden_or_kept_text_is_dropped(key: str) -> None:
    """
    Given  a hide or keep list with an entry of nothing but spaces
    When   the settings are normalised
    Then   the list holds the texts only, and a list of nothing at all is no list
    """
    loaded = normalize_settings({key: ["Anna Müller", "   "]})

    assert loaded.values[key] == ["Anna Müller"]
    assert normalize_settings({key: [" "]}).values[key] is None


def test_a_saved_ollama_address_of_blanks_is_the_default_server() -> None:
    """
    Given  a saved Ollama address of nothing but spaces
    When   the settings are normalised
    Then   the address is the one the app looks at first, not an empty server address
    """
    loaded = normalize_settings({"ollama_url": "  "})

    assert loaded.values["ollama_url"] == DEFAULTS["ollama_url"]


def test_the_defaults_cannot_be_changed_by_a_caller() -> None:
    """
    Given  the defaults of the schema
    When   a caller writes a key into them
    Then   the write fails: every reader of a default sees the same value all run long
    """
    with pytest.raises(TypeError):
        DEFAULTS["ocr_timeout"] = 5  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("debug", "false"),
        ("keep_awake", 0),
        ("ocr_timeout", "soon"),
        # A timeout of no seconds and a page rendered at 0 dpi are numbers, but no run can
        # work with them.
        ("ocr_timeout", 0),
        ("ocr_timeout", -5),
        ("pdf_render_dpi", 3.5),
        ("pdf_render_dpi", 71),
        ("pdf_render_dpi", 3000),
        ("correction_provider", None),
        ("docx_format", "pdf"),
        ("proofreading_context", "4096"),
        ("hardware_profile", "gpu"),
        ("pdf_text_layer", "sometimes"),
        ("anonymizer_patterns", ["EMAIL"]),
        # A pattern that does not compile, a tag used twice and a tag that is no tag: the
        # anonymizer would skip each of them and send what it was meant to hide.
        ("anonymizer_patterns", [["EMAIL", "("]]),
        ("anonymizer_patterns", [["EMAIL", "a@b"], ["EMAIL", "c@d"]]),
        ("anonymizer_patterns", [["1X", "a@b"]]),
        ("anonymizer_patterns", [["SCHÜLER_ID", "a@b"]]),
        ("anonymizer_patterns", [["PLZ-ORT", "a@b"]]),
        # A text where a list belongs: the anonymizer would keep nothing it was meant to keep.
        ("anonymizer_hide", "Anna"),
        ("anonymizer_hide", [1]),
        ("anonymizer_keep", "Anna Müller"),
        ("anonymizer_keep", [1]),
    ],
)
def test_a_value_a_key_does_not_accept_is_left_out_and_reported_as_written(
    key: str, value: object
) -> None:
    """
    Given  a value that merely looks like what the key takes (a text for a switch, no value)
    When   the settings are normalised
    Then   the key is left out, so its default applies, and the notice carries the value as it
           was written, for ``texts/`` to turn into a sentence
    """
    loaded = normalize_settings({key: value})

    assert key not in loaded.values
    (notice,) = loaded.notices
    assert (notice.kind, notice.key, notice.detail) == (
        SettingNoticeKind.VALUE_IGNORED,
        key,
        str(value),
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("ocr_timeout", 1),
        ("ocr_timeout", 7200),
        ("ocr_timeout", 86400),
        ("pdf_render_dpi", 72),
        ("pdf_render_dpi", 600),
    ],
)
def test_the_ends_of_a_range_are_still_a_value_the_key_takes(key: str, value: int) -> None:
    """
    Given  the lowest or the highest number a bounded key accepts
    When   the settings are normalised
    Then   it is taken as it is, with no notice
    """
    loaded = normalize_settings({key: value})

    assert loaded.values == {key: value}
    assert loaded.notices == ()


def test_a_missing_folder_is_no_folder() -> None:
    """
    Given  the command line's namespace, where an unset -i and -o are None
    When   the settings are normalised
    Then   they are empty folders and nothing is reported
    """
    loaded = normalize_settings({"input": None, "output": None})

    assert loaded.values == {"input": "", "output": ""}
    assert loaded.notices == ()


def test_the_window_and_the_command_line_read_one_file_the_same(
    qtbot, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Given  one settings file with a value for every key
    When   the command line (through run_cli) and the window each build their Config from it
    Then   the two are equal field by field, so a run does not depend on who started it
    """
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    output_dir.mkdir()
    path = tmp_path / "ocr.toml"
    path.write_text(
        TomlSettingsFile().dump(
            {
                **_SAMPLES,
                "input": str(input_dir),
                "output": str(output_dir),
                # The panel drops a review without proofreading, so both are on here.
                "correction_enabled": True,
                "evaluation_enabled": True,
            }
        ),
        encoding="utf-8",
    )
    values = TomlSettingsFile().load(path).values

    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.load_from_dict(values)

    service = _RecordingService()
    exit_code = run_cli(argv=["--config", str(path)], services=cli_services(services_of(service)))

    assert exit_code == 0, capsys.readouterr().err
    assert len(service.configs) == 1
    assert panel.values.to_config() == service.configs[0]


@pytest.mark.gui
def test_the_panel_writes_no_key_outside_the_schema(qtbot) -> None:
    """
    Given  a fresh panel
    When   it hands its settings to the file
    Then   every key it writes is a settings key
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)

    assert frozenset(panel.values.to_dict()) <= _SCHEMA_KEYS


@pytest.mark.gui
def test_restoring_the_defaults_resets_the_anonymizer_patterns(qtbot) -> None:
    """
    Given  a panel with a pattern list of its own (here: none at all)
    When   the defaults are restored
    Then   the list is the anonymizer's own again, not the teacher's earlier choice
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.load_from_dict({"anonymizer_patterns": []})
    assert panel.values.to_dict().get("anonymizer_patterns") == []

    panel.restore_defaults()

    assert panel.values["anonymizer_patterns"] is None


@pytest.mark.gui
def test_a_loaded_recursive_is_not_kept_by_the_panel(qtbot) -> None:
    """
    Given  a settings file that holds ``recursive`` (the command line reads it)
    When   the panel loads it and hands its settings back
    Then   it writes no ``recursive``: the window always searches subfolders and has no toggle
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)

    panel.load_from_dict({"recursive": True, "debug": True})

    assert "recursive" not in panel.values.to_dict()
    assert panel.values.to_dict()["debug"] is True


@pytest.mark.gui
def test_a_language_typed_by_hand_survives_a_reload(qtbot) -> None:
    """
    Given  a settings file naming a language that is not in the panel's list
    When   the panel loads it
    Then   the language box shows it and the Config carries it
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)

    panel.load_from_dict({"language": "Swahili"})

    assert panel.values.lookup_language() == "Swahili"
    assert panel.values.lookup_config().language == "Swahili"


@pytest.mark.parametrize("saved", [None, "", "   "])
def test_a_blank_saved_ollama_address_is_the_default_server(saved: object) -> None:
    """
    Given  a saved address that is missing (None), empty or blank
    When   normalize_saved_ollama_url() reads it
    Then   it is the default server, never the host called "None"
    """
    assert normalize_saved_ollama_url(saved) == DEFAULT_SERVER_URL


@pytest.mark.parametrize("key", ["correction_provider", "evaluate_provider"])
def test_a_saved_provider_the_app_does_not_know_is_ignored_with_a_notice(key: str) -> None:
    """
    Given  a settings file that names a provider the app has no default model for
    When   the settings are normalised
    Then   the value is left out, so the default applies, and a notice names the key
    """
    loaded = normalize_settings({key: "groq", "correction_level": "B1"})

    assert key not in loaded.values
    assert loaded.values["correction_level"] == "B1"
    assert [(n.kind, n.key, n.detail) for n in loaded.notices] == [
        (SettingNoticeKind.VALUE_IGNORED, key, "groq")
    ]


def test_a_known_provider_is_taken_as_saved() -> None:
    """
    Given  a settings file that names providers with a default model
    When   the settings are normalised
    Then   both are kept and nothing is reported
    """
    loaded = normalize_settings({"correction_provider": "openai", "evaluate_provider": "ollama"})

    assert loaded.values == {"correction_provider": "openai", "evaluate_provider": "ollama"}
    assert loaded.notices == ()


@pytest.mark.parametrize("provider", sorted(PROVIDERS))
def test_the_normaliser_accepts_exactly_the_providers_the_table_declares(provider: str) -> None:
    """
    Given  a provider id the domain's table declares, and one it does not
    When   both are normalised as the saved proofreading provider
    Then   the declared one is kept and the other is refused, so the settings and the
           declarations cannot drift apart
    """
    assert normalize_settings({"correction_provider": provider}).values == {
        "correction_provider": provider
    }
    unknown = normalize_settings({"correction_provider": f"{provider}-not-a-provider"})
    assert "correction_provider" not in unknown.values
