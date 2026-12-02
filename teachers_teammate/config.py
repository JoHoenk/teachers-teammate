"""Pipeline configuration: the :class:`Config` dataclass and the values of the settings.

This module is the single place a :class:`Config` is assembled.  Both the CLI (argument
parsing → :meth:`Config.from_settings`) and the GUI
(:class:`~teachers_teammate.gui._config_panel.ConfigPanel` → :meth:`Config.from_settings`)
build one and hand it to :class:`~teachers_teammate.infrastructure.pipeline.OCRPipeline`.
Which keys exist, what they default to and what they accept is
:mod:`teachers_teammate.settings_schema`; reading and writing the settings file is
:class:`~teachers_teammate.infrastructure.settings_store.TomlSettingsFile`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .domain.anonymization import (
    SECONDARY_MODEL_AUTO,
    AnonymizerConfig,
    resolve_patterns,
)
from .domain.correction_policy import CorrectionOutput
from .domain.engine_specs import steps_of
from .domain.hardware_profile import HardwareProfileSetting
from .domain.model_catalog import request_profile
from .domain.output_files import DocxFormat
from .domain.page_preparation import PreparationRecipe
from .domain.pdf_text_layer import PdfTextLayerMode, normalize_pdf_text_layer
from .domain.proofreading.result import StepName
from .domain.providers import default_model
from .domain.request_profile import OCR_TEMPERATURE, RequestProfile, review_temperature
from .domain.setting_values import ContextSetting, PreprocessMethod
from .settings_schema import (
    DEFAULTS,
    LogDetail,
    normalize_ocr_engine,
    normalize_ocr_model,
    normalize_preprocess_method,
    normalize_settings,
)


@dataclass(frozen=True)
class OcrConfig:
    """The OCR slice of the runtime configuration.

    Holds only the fields that vary per OCR run (engine/model/
    preprocessing/temperature).  Shared fields the OCR stage *reads* but that are
    also consumed by correction/evaluation — ``language``, ``ollama_url``,
    ``ocr_timeout`` — stay on :class:`Config`.  The pipeline builds it once per run.
    """

    engine: str = DEFAULTS["ocr_engine"]
    """An :class:`~teachers_teammate.domain.ocr_engines.OcrEngine` for a run."""
    model: str = DEFAULTS["ocr_model"]
    preprocess_method: PreprocessMethod = DEFAULTS["preprocess_method"]
    temperature: float = OCR_TEMPERATURE
    """Fixed for the app."""
    pdf_render_dpi: int = DEFAULTS["pdf_render_dpi"]
    pdf_text_layer: PdfTextLayerMode = DEFAULTS["pdf_text_layer"]
    """Whether a PDF's embedded text may replace OCR (``auto``/``always``/``never``)."""

    def __post_init__(self) -> None:
        # Programmatic callers and GUI settings bypass argparse ``choices``; fold
        # case/whitespace and fall back to "auto" for anything that is not a mode.
        object.__setattr__(
            self, "preprocess_method", normalize_preprocess_method(self.preprocess_method)
        )
        object.__setattr__(self, "pdf_render_dpi", int(self.pdf_render_dpi))
        object.__setattr__(self, "pdf_text_layer", normalize_pdf_text_layer(self.pdf_text_layer))

    @property
    def recipe(self) -> PreparationRecipe:
        """Return the preparation these settings ask for: the method, and the engine it serves."""
        return PreparationRecipe(method=self.preprocess_method, engine=self.engine)

    @classmethod
    def from_settings(cls, values: Mapping[str, object]) -> OcrConfig:
        """Build an :class:`OcrConfig` from a flat settings dict (``ocr.toml`` key names).

        Keys that are missing fall back to :data:`DEFAULTS`.  This is the single place the
        GUI's flat settings (``ocr_engine``, ``preprocess_method``, …) map onto the fields.

        The engine and its model are normalised here and not in :meth:`__post_init__`, so a
        field a caller sets is taken as given.
        """

        def get(key: str) -> Any:
            return values.get(key, DEFAULTS[key])

        engine = get("ocr_engine")
        return cls(
            engine=normalize_ocr_engine(engine),
            model=normalize_ocr_model(engine, get("ocr_model")),
            preprocess_method=get("preprocess_method"),
            pdf_render_dpi=get("pdf_render_dpi"),
            pdf_text_layer=get("pdf_text_layer"),
        )


@dataclass(frozen=True)
class Config:
    """All runtime configuration, derived from CLI arguments or the GUI."""

    # ── Input ────────────────────────────────────────────────────────────────
    input_dir: Path
    output_dir: Path
    recursive: bool
    debug: bool

    # ── OCR Parameters ────────────────────────────────────────────────────────
    ocr: OcrConfig
    language: str
    ollama_url: str

    # ── Correction ────────────────────────────────────────────────────────────
    correction_enabled: bool
    correction_provider: str
    correction_model: str
    correction_notes: str = DEFAULTS["correction_notes"]
    correction_level: str = DEFAULTS["correction_level"]
    explanation_language: str = DEFAULTS["explanation_language"]
    correction_output: CorrectionOutput = DEFAULTS["correction_output"]
    anonymization_enabled: bool = DEFAULTS["anonymization_enabled"]

    # Whether a run leaves the printed text out of the proofreading (see settings_schema).  It
    # decides what is marked before the proofreading, not how the proofreading works.
    skip_task_text: bool = DEFAULTS["skip_task_text"]

    # ── Evaluation ────────────────────────────────────────────────────────────
    evaluation_enabled: bool = DEFAULTS["evaluation_enabled"]
    evaluate_provider: str = DEFAULTS["evaluate_provider"]
    evaluate_model: str = DEFAULTS["evaluate_model"]
    evaluate_prompt: str = DEFAULTS["evaluate_prompt"]

    # ── Output ───────────────────────────────────────────────────────────────
    docx_format: DocxFormat = DEFAULTS["docx_format"]
    docx_enabled: bool = DEFAULTS["docx_enabled"]
    text_enabled: bool = DEFAULTS["text_enabled"]
    text_anonymized_enabled: bool = DEFAULTS["text_anonymized_enabled"]

    # ── Hardware ─────────────────────────────────────────────────────────────
    # Detect this computer, or a profile chosen by hand.  Only the recommendations and the
    # run-start memory warning read it.
    hardware_profile: HardwareProfileSetting = DEFAULTS["hardware_profile"]

    # ── Context window ───────────────────────────────────────────────────────
    # "auto" (as large as the graphics card holds at full speed) or a fixed window in tokens.
    # An unknown value falls back to "auto" with a warning, as hardware_profile does.
    proofreading_context: ContextSetting = DEFAULTS["proofreading_context"]

    # ── Text recognition ─────────────────────────────────────────────────────
    # Deliberately not part of OcrConfig: that slice says *how* pages are read (and
    # fingerprints the cached text); this says *whether* scans are read at all.  Off, a scan
    # is skipped; text files and PDFs with a text layer are used as they are.
    recognition_enabled: bool = DEFAULTS["recognition_enabled"]
    # Whether a run keeps where the lines of a scan sit, and the Check tab marks the sentence under
    # the cursor on the page.  Not in any fingerprint: the text read is the same either way.
    scan_marks: bool = DEFAULTS["scan_marks"]

    # ── Run ──────────────────────────────────────────────────────────────────
    # Keep the computer awake while a run is going.  Not in any fingerprint: it changes how the
    # run is carried out, not what it produces.
    keep_awake: bool = DEFAULTS["keep_awake"]

    # ── Start ────────────────────────────────────────────────────────────────
    # Whether the app asks GitHub for a newer version when it starts.  The GUI reads it; no
    # pipeline step does, and it is in no fingerprint.
    check_for_updates: bool = DEFAULTS["check_for_updates"]
    # How many days the results of earlier runs are kept; 0 = no expiry.  The window applies it
    # once at start and no run reads it.
    results_keep_days: int = DEFAULTS["results_keep_days"]
    # How much of what the app knows goes into its log file.  The log applies it; no pipeline
    # step reads it, and it is in no fingerprint.
    log_detail: LogDetail = DEFAULTS["log_detail"]

    # ── Anonymizer ───────────────────────────────────────────────────────────
    # None = derive the spaCy model from the document language ("Auto")
    anonymizer_primary_model: str | None = None
    # SECONDARY_MODEL_AUTO (the default), SECONDARY_MODEL_NONE / None, or a model name
    anonymizer_secondary_model: str | None = SECONDARY_MODEL_AUTO
    # None (or the earlier built-in list) = current DEFAULT_PATTERNS from the anonymizer module;
    # [] = no regex patterns
    anonymizer_patterns: list[tuple[str, str]] | None = None
    # Texts the anonymizer hides wherever they stand, and texts it leaves as they are, whatever
    # the models and patterns find.
    anonymizer_hide: list[str] | None = None
    anonymizer_keep: list[str] | None = None

    # ── Internal ─────────────────────────────────────────────────────────────
    ocr_timeout: int = DEFAULTS["ocr_timeout"]

    def __post_init__(self) -> None:
        # A run writes one text file: with both keys on, the anonymized one.
        if self.text_anonymized_enabled:
            object.__setattr__(self, "text_enabled", False)

    @classmethod
    def from_settings(
        cls,
        values: Mapping[str, object],
        *,
        input_dir: Path,
        output_dir: Path,
        recursive: bool,
        ocr: OcrConfig | None = None,
    ) -> Config:
        """Build a :class:`Config` from a flat settings dict (``ocr.toml`` key names).

        The one place a :class:`Config` is assembled: the GUI and the CLI both come through
        here, so a key means the same in both.  Keys *values* does not hold
        fall back to :data:`DEFAULTS`; the folders and ``recursive`` are the caller's, because
        they are what a batch is about rather than a setting of the app.
        """
        settings = normalize_settings(values).values

        def get(key: str) -> Any:
            return settings.get(key, DEFAULTS[key])

        return cls(
            input_dir=input_dir,
            output_dir=output_dir,
            recursive=recursive,
            ocr=ocr if ocr is not None else OcrConfig.from_settings(settings),
            debug=get("debug"),
            language=get("language"),
            ollama_url=get("ollama_url"),
            ocr_timeout=get("ocr_timeout"),
            recognition_enabled=get("recognition_enabled"),
            scan_marks=get("scan_marks"),
            keep_awake=get("keep_awake"),
            check_for_updates=get("check_for_updates"),
            results_keep_days=get("results_keep_days"),
            log_detail=get("log_detail"),
            correction_enabled=get("correction_enabled"),
            anonymization_enabled=get("anonymization_enabled"),
            correction_provider=get("correction_provider"),
            correction_model=get("correction_model"),
            correction_notes=get("correction_notes"),
            correction_level=get("correction_level"),
            explanation_language=get("explanation_language"),
            correction_output=get("correction_output"),
            skip_task_text=get("skip_task_text"),
            evaluation_enabled=get("evaluation_enabled"),
            evaluate_provider=get("evaluate_provider"),
            evaluate_model=get("evaluate_model"),
            evaluate_prompt=get("evaluate_prompt"),
            docx_format=get("docx_format"),
            docx_enabled=get("docx_enabled"),
            text_enabled=get("text_enabled"),
            text_anonymized_enabled=get("text_anonymized_enabled"),
            anonymizer_primary_model=get("anonymizer_primary_model"),
            anonymizer_secondary_model=get("anonymizer_secondary_model"),
            anonymizer_patterns=get("anonymizer_patterns"),
            anonymizer_hide=get("anonymizer_hide"),
            anonymizer_keep=get("anonymizer_keep"),
            hardware_profile=get("hardware_profile"),
            proofreading_context=get("proofreading_context"),
        )

    @property
    def writes_text_files(self) -> bool:
        """Whether a run saves text files (which the next run must not read as inputs)."""
        return self.text_enabled or self.text_anonymized_enabled

    @property
    def writes_output_files(self) -> bool:
        """Whether a run saves any file into ``output_dir`` (not just the cache)."""
        return self.docx_enabled or self.writes_text_files

    @property
    def effective_correction_model(self) -> str:
        """The model proofreading runs: the one named, else its provider's default."""
        return self.correction_model or default_model(self.correction_provider)

    @property
    def effective_evaluate_model(self) -> str:
        """The model the content review runs: the one named, else its provider's default."""
        return self.evaluate_model or default_model(self.evaluate_provider)

    @property
    def correction_profile(self) -> RequestProfile:
        """Return how the proofreading requests are built: the compact rule and the temperatures.

        The model's own profile, resolved for the provider.  Teachers set no temperature; step ①
        runs at the value measured for it and steps ② and ③ at the one the model's maker
        recommends (see :data:`~.domain.request_profile.STEP_ONE_TEMPERATURES` and
        :data:`~.domain.request_profile.MAKER_TEMPERATURES`).
        """
        return request_profile(self.effective_correction_model, self.correction_provider)

    @property
    def correction_steps(self) -> tuple[StepName, ...]:
        """Return the steps a proofreading with these settings sends, in step order.

        *Corrections only* leaves step ① alone; a model whose profile has no unclear check leaves
        step ③ out.  The one place both choices meet, so the requests, the prompts shown and the
        cache key agree.
        """
        return steps_of(
            review=self.correction_output != CorrectionOutput.TEXT,
            unclear=self.correction_profile.unclear_check,
        )

    @property
    def correction_temperature(self) -> float:
        """Return the temperature the online model itself is built with.

        Every step of an online profile is sent at this value
        (:data:`~.domain.request_profile.DEFAULT_CORRECTION_TEMPERATURE`), so it is the model's own
        temperature and not a request's.  A local model is asked per step instead
        (``correction_profile``), because Ollama takes the temperature with each request.
        """
        return self.correction_profile.review_temperature

    @property
    def evaluate_think(self) -> bool | str:
        """Return how the content review asks a reasoning model to think (see ``RequestProfile``)."""
        return request_profile(self.effective_evaluate_model, self.evaluate_provider).think

    @property
    def evaluate_temperature(self) -> float:
        """Return the temperature the content review is sent at."""
        return review_temperature(self.effective_evaluate_model, self.evaluate_provider)

    @property
    def anonymizer_config(self) -> AnonymizerConfig:
        """Return the anonymizer settings this config asks for, models unresolved.

        The one place the stored settings become an :class:`AnonymizerConfig`, so a run, a
        preview and the status box all start from the same settings.
        """
        return AnonymizerConfig(
            primary_model=self.anonymizer_primary_model,
            secondary_model=self.anonymizer_secondary_model,
            patterns=resolve_patterns(self.anonymizer_patterns),
            hide=tuple(self.anonymizer_hide or ()),
            keep=tuple(self.anonymizer_keep or ()),
        )


#: The settings the installer may write before the app has ever started.  A settings file that
#: holds nothing else is not a teacher's saved setup: the first start (the Setup Assistant) still
#: runs, and carries these values over.
INSTALLER_SETTING_KEYS: frozenset[str] = frozenset({"check_for_updates"})

#: The environment variable that names one folder for everything the app writes.
OVERRIDE_ROOT_VARIABLE = "TEACHERS_TEAMMATE_TMPDIR"


def override_folder(environment: Mapping[str, str]) -> Path | None:
    """Return the folder ``OVERRIDE_ROOT_VARIABLE`` names in *environment*, or ``None``."""
    override = environment.get(OVERRIDE_ROOT_VARIABLE, "").strip()
    return Path(override) if override else None


#: The organisation and application the GUI's settings are filed under in the native store.
GUI_STORE_ORGANIZATION = "TeachersTeammate"
GUI_STORE_APPLICATION = "TeachersTeammate"

#: The file name the GUI's settings take under the override folder.
GUI_STORE_FILE_NAME = "gui-settings.ini"


@dataclass(frozen=True)
class StoreLocation:
    """Where the GUI's settings store lives: the native store, or an INI file.

    The location as data, so the windows and the credential store (which keeps its plain-text
    fallback there) cannot drift apart.
    """

    organization: str
    application: str
    ini_file: Path | None = None
    """The INI file to use instead of the native store; ``None`` names the native store."""

    @classmethod
    def at(cls, override: Path | None) -> StoreLocation:
        """Return where the GUI keeps its settings: an INI file in *override*, else native.

        An INI file there, because the native store writes where the platform says (the registry
        on Windows), which no folder of a walkthrough could hold.
        """
        return cls(
            organization=GUI_STORE_ORGANIZATION,
            application=GUI_STORE_APPLICATION,
            ini_file=None if override is None else override / GUI_STORE_FILE_NAME,
        )
