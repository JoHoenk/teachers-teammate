"""The panel's settings as one value: what the steps hold, and the run they would make.

Every step of the panel writes its answer here and reads it back from here.  What follows from
those keys alone — a ``Config``, the folders' problem, the anonymizer's config — is answered here,
so the answers can be had without a widget: the panel shows them, the window and the run ask for
them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, MutableMapping
import dataclasses
from pathlib import Path
from typing import Any

from ..config import Config, OutputConfig
from ..domain.anonymization import SECONDARY_MODEL_NONE, AnonymizerConfig
from ..domain.language import Language
from ..domain.output_files import FolderProblem, folder_problem
from ..settings_schema import DEFAULTS, normalize_notes
from ..texts import dialogs as dlg
from . import _anonymizer_settings
from ._types import SettingsDict


def _initial_settings() -> SettingsDict:
    """Return the settings a fresh panel holds: the defaults, and the empty paths."""
    settings: SettingsDict = {
        "ocr_engine": DEFAULTS["ocr_engine"],
        "ocr_model": DEFAULTS["ocr_model"],
        "ollama_url": DEFAULTS["ollama_url"],
        "hardware_profile": DEFAULTS["hardware_profile"],
        "ocr_timeout": DEFAULTS["ocr_timeout"],
        "recognition_enabled": DEFAULTS["recognition_enabled"],
        "preprocess_method": DEFAULTS["preprocess_method"],
        "pdf_render_dpi": DEFAULTS["pdf_render_dpi"],
        "pdf_text_layer": DEFAULTS["pdf_text_layer"],
        "language": DEFAULTS["language"],
        "correction_provider": DEFAULTS["correction_provider"],
        "correction_model": DEFAULTS["correction_model"],
        "correction_level": DEFAULTS["correction_level"],
        "correction_notes": DEFAULTS["correction_notes"],
        "explanation_language": DEFAULTS["explanation_language"],
        "correction_output": DEFAULTS["correction_output"],
        "evaluate_provider": DEFAULTS["evaluate_provider"],
        "evaluate_model": DEFAULTS["evaluate_model"],
        # "" = the built-in instructions, never copied, so a code change still applies.
        "evaluate_prompt": "",
        "output": "",
        "docx_format": DEFAULTS["docx_format"],
        "docx_enabled": DEFAULTS["docx_enabled"],
        "text_enabled": DEFAULTS["text_enabled"],
        "text_anonymized_enabled": DEFAULTS["text_anonymized_enabled"],
        "evaluation_enabled": DEFAULTS["evaluation_enabled"],
        "anonymization_enabled": DEFAULTS["anonymization_enabled"],
        "debug": DEFAULTS["debug"],
        "keep_awake": DEFAULTS["keep_awake"],
        "check_for_updates": DEFAULTS["check_for_updates"],
        "results_keep_days": DEFAULTS["results_keep_days"],
        "log_detail": DEFAULTS["log_detail"],
    }
    settings["anonymizer_primary_model"] = None
    # SECONDARY_MODEL_AUTO by default; SECONDARY_MODEL_NONE = the user chose "(none)".
    settings["anonymizer_secondary_model"] = DEFAULTS["anonymizer_secondary_model"]
    settings["anonymizer_patterns"] = None
    settings["anonymizer_hide"] = None
    settings["anonymizer_keep"] = None
    return settings


class PanelValues(MutableMapping[str, Any]):
    """The settings of one batch, as the steps of the panel leave them.

    A mapping, because that is what the settings are: a step writes ``values["language"]`` and
    reads it back, and the file holds the same keys.  *input_dir* answers where the Documents step
    points, which its own row owns: the folder a run reads is not a setting of the panel but what
    the teacher picked.
    """

    def __init__(self, settings: SettingsDict, input_dir: Callable[[], str]) -> None:
        # Untyped keys: steps and the settings file name them in variables, which a TypedDict refuses.
        self._settings: MutableMapping[str, Any] = dict(settings)
        self._input_dir = input_dir

    @classmethod
    def defaults(cls, input_dir: Callable[[], str]) -> PanelValues:
        """Return the values a fresh panel starts with: the defaults, and no documents."""
        return cls(_initial_settings(), input_dir)

    def __getitem__(self, key: str) -> Any:
        return self._settings[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._settings[key] = value

    def __delitem__(self, key: str) -> None:
        del self._settings[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._settings)

    def __len__(self) -> int:
        return len(self._settings)

    # ── The settings, as the file and other windows read them ─────────────────

    def to_dict(self) -> dict:
        """Return the values as a TOML-compatible settings dict.

        The settings dict plus the input folder: every widget writes its key there, so this is
        the whole state of the panel.  Note: the GUI is intentionally always-recursive (see
        :meth:`to_config`), so ``recursive`` is deliberately not persisted — writing it would
        imply a toggle the GUI does not expose.
        """
        values = dict(self._settings)
        values["input"] = self._input_dir()
        if values.get("anonymizer_secondary_model") is None:
            # None is skipped when writing the file, so an explicit "(none)" would be lost.
            values["anonymizer_secondary_model"] = SECONDARY_MODEL_NONE
        return values

    # ── The answers a run and a requirement lookup are built from ─────────────

    def to_config(self) -> Config:
        """Build and return a Config from these values."""
        return self._build(strict=True)

    def lookup_config(self) -> Config:
        """Return a Config of these values for requirement lookups.

        Unlike :meth:`to_config` it needs no valid input/output folder, so it also works at
        start-up and before a folder was chosen.  Every other field is the same, so a lookup
        and a run never disagree about the state folder or about a stage's settings.
        """
        return self._build(strict=False)

    def config_or_lookup(self, *, when_complete: Callable[[Config], None] | None = None) -> Config:
        """Return :meth:`to_config`, or the lookup config while a run could not start.

        A setting that is not valid yet (no output folder) must not hide stored results: reading
        the store needs no more than the lookup config does.  *when_complete* is called with a
        config a run could start with, and not with the lookup one.
        """
        try:
            config = self.to_config()
        except ValueError:
            return self.lookup_config()
        if when_complete is not None:
            when_complete(config)
        return config

    def folders_problem(self) -> FolderProblem | None:
        """Return why a run cannot start with the folders as shown, or ``None``."""
        values = self.to_dict()
        input_text = str(values.get("input", ""))
        return folder_problem(
            input_text,
            str(values.get("output", "")),
            input_exists=(Path(input_text) if input_text else Path(".")).is_dir(),
            writes_output_files=OutputConfig.from_settings(values).writes_output_files,
        )

    def _build(self, *, strict: bool) -> Config:
        """Build the Config of these values; *strict* validates the folders."""
        values = self.to_dict()
        input_text = str(values.get("input", ""))
        output_text = str(values.get("output", ""))
        input_dir = Path(input_text) if input_text else Path(".")
        if strict:
            problem = self.folders_problem()
            if problem is not None:
                raise ValueError(dlg.folder_problem_text(problem, input_text=input_text))
        config = Config.from_settings(
            values,
            input_dir=input_dir,
            output_dir=Path(output_text) if output_text else input_dir,
            # The GUI is intentionally always-recursive; no toggle is exposed.
            recursive=True,
        )
        if config.review.enabled and not config.review_runs:
            # The tick stays in the settings; the config is what runs, so a run does not report
            # a review the panel already shows as off.
            config = dataclasses.replace(
                config, review=dataclasses.replace(config.review, enabled=False)
            )
        return config

    # ── The few values that are not a plain key ───────────────────────────────

    def get_output_dir(self) -> str:
        """Return the configured output directory (set in the Results step)."""
        return str(self._settings.get("output", "")).strip()

    def lookup_language(self) -> Language:
        """Return the document language these values hold."""
        return Language(str(self._settings.get("language", DEFAULTS["language"])))

    def get_correction_notes(self) -> str:
        """Return the notes the teacher added for the AI."""
        return str(self._settings.get("correction_notes", ""))

    def set_correction_notes(self, text: str) -> None:
        """Update the notes for the AI (as the options dialog does on OK)."""
        self._settings["correction_notes"] = normalize_notes(text)

    def get_evaluation_prompt(self) -> str:
        """Return the current evaluation system prompt text."""
        return str(self._settings.get("evaluate_prompt", ""))

    def set_evaluation_prompt(self, text: str) -> None:
        """Update the evaluation system prompt (as the instructions dialog does on OK)."""
        self._settings["evaluate_prompt"] = text

    def build_anonymizer_config(self) -> AnonymizerConfig | None:
        """Build an :class:`AnonymizerConfig` from the current settings.

        Centralised here so callers (the panel and the main window's privacy preview) do not
        each rebuild the config from raw settings keys.
        """
        return _anonymizer_settings.build(self._settings)

    def update_anonymizer_config(self, config: AnonymizerConfig) -> None:
        """Write an updated AnonymizerConfig back into the settings."""
        _anonymizer_settings.store(self._settings, config)
