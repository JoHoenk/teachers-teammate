"""Pipeline configuration: the :class:`Config` dataclass and the values of the settings.

This module is the single place a :class:`Config` is assembled.  Both the CLI (argument
parsing → :meth:`Config.from_settings`) and the GUI
(:class:`~teachers_teammate.gui._config_panel.ConfigPanel` → :meth:`Config.from_settings`)
build one and hand it to the composition root, which hands it to
:class:`~teachers_teammate.application.run.RunService`.  Which keys exist, what they default to and what they accept is
:mod:`teachers_teammate.settings_schema`; reading and writing the settings file is
:class:`~teachers_teammate.infrastructure.settings_store.TomlSettingsFile`.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from dataclasses import dataclass, field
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
from .domain.output_files import DocxFormat
from .domain.page_preparation import PreparationRecipe
from .domain.pdf_text_layer import PdfTextLayerMode, normalize_pdf_text_layer
from .domain.proofreading.result import StepName
from .domain.providers import default_model
from .domain.request_profile import (
    OCR_TEMPERATURE,
    RequestProfile,
    request_profile,
    review_temperature,
)
from .domain.setting_values import ContextSetting, PreprocessMethod
from .settings_schema import (
    DEFAULTS,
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


#: The settings key a field is read from, when the field is not named after its key.
_SETTINGS_KEY = "settings_key"


def settings_keys[T](cls: type[T]) -> dict[str, str]:
    """Return the fields of the slice *cls* that are settings, as ``{settings key: field name}``.

    A field names its key in its metadata when the two differ; a field whose key is no setting of
    the schema (the folders, ``recursive``, the slices themselves) is left to the caller.  The
    schema is therefore the list of what a slice holds: a key added to it and to no slice is
    caught by ``tests/architecture/test_settings_schema.py``.
    """
    keys: dict[str, str] = {}
    for descriptor in dataclasses.fields(cls):  # ty: ignore[invalid-argument-type]
        key = str(descriptor.metadata.get(_SETTINGS_KEY, descriptor.name))
        if key in DEFAULTS:
            keys[key] = descriptor.name
    return keys


def _values_of[T](cls: type[T], settings: Mapping[str, object]) -> dict[str, Any]:
    """Return the constructor arguments *cls* takes from a flat settings dict."""
    return {name: settings.get(key, DEFAULTS[key]) for key, name in settings_keys(cls).items()}


@dataclass(frozen=True)
class ProofreadingConfig:
    """The proofreading stage: the model, what it is asked for, and the window it runs in."""

    enabled: bool = field(
        default=DEFAULTS["correction_enabled"], metadata={_SETTINGS_KEY: "correction_enabled"}
    )
    provider: str = field(
        default=DEFAULTS["correction_provider"], metadata={_SETTINGS_KEY: "correction_provider"}
    )
    model: str = field(
        default=DEFAULTS["correction_model"], metadata={_SETTINGS_KEY: "correction_model"}
    )
    """The model named, or ``""`` for the provider's default (``effective_model``)."""
    notes: str = field(
        default=DEFAULTS["correction_notes"], metadata={_SETTINGS_KEY: "correction_notes"}
    )
    """What the teacher wants the model to know about this class or this text."""
    level: str = field(
        default=DEFAULTS["correction_level"], metadata={_SETTINGS_KEY: "correction_level"}
    )
    """The CEFR level of the proofreading."""
    explanation_language: str = DEFAULTS["explanation_language"]
    """``""`` for the document's own language."""
    output_mode: CorrectionOutput = field(
        default=DEFAULTS["correction_output"], metadata={_SETTINGS_KEY: "correction_output"}
    )
    skip_task_text: bool = DEFAULTS["skip_task_text"]
    """Whether the printed text of a worksheet stays out of the proofreading."""
    context: ContextSetting = field(
        default=DEFAULTS["proofreading_context"],
        metadata={_SETTINGS_KEY: "proofreading_context"},
    )
    """The context window the model is given: ``"auto"``, or a pinned size in tokens."""

    @classmethod
    def from_settings(cls, values: Mapping[str, object]) -> ProofreadingConfig:
        """Build the slice from a flat settings dict, missing keys falling back to the defaults."""
        return cls(**_values_of(cls, values))

    @property
    def effective_model(self) -> str:
        """The model proofreading runs: the one named, else its provider's default."""
        return self.model or default_model(self.provider)

    @property
    def profile(self) -> RequestProfile:
        """Return how the proofreading requests are built: the compact rule and the temperatures.

        The model's own profile, resolved for the provider.  Teachers set no temperature; step ①
        runs at the value measured for the model and steps ② and ③ at the one its maker
        recommends (see :func:`~.domain.request_profile.request_profile`).
        """
        return request_profile(self.effective_model, self.provider)

    @property
    def steps(self) -> tuple[StepName, ...]:
        """Return the steps a proofreading with these settings sends, in step order.

        *Corrections only* leaves step ① alone; a model whose profile has no unclear check leaves
        step ③ out.  The one place both choices meet, so the requests, the prompts shown and the
        cache key agree.
        """
        return steps_of(
            review=self.output_mode != CorrectionOutput.TEXT,
            unclear=self.profile.unclear_check,
        )

    @property
    def temperature(self) -> float:
        """Return the temperature the online model itself is built with.

        Every step of an online profile is sent at this value
        (:data:`~.domain.request_profile.DEFAULT_CORRECTION_TEMPERATURE`), so it is the model's own
        temperature and not a request's.  A local model is asked per step instead (``profile``),
        because Ollama takes the temperature with each request.
        """
        return self.profile.review_temperature


@dataclass(frozen=True)
class ReviewConfig:
    """The content review: the model that reads the text for its content, and what it is asked."""

    enabled: bool = field(
        default=DEFAULTS["evaluation_enabled"], metadata={_SETTINGS_KEY: "evaluation_enabled"}
    )
    provider: str = field(
        default=DEFAULTS["evaluate_provider"], metadata={_SETTINGS_KEY: "evaluate_provider"}
    )
    model: str = field(
        default=DEFAULTS["evaluate_model"], metadata={_SETTINGS_KEY: "evaluate_model"}
    )
    prompt: str = field(
        default=DEFAULTS["evaluate_prompt"], metadata={_SETTINGS_KEY: "evaluate_prompt"}
    )
    """The instructions, or ``""`` for the built-in ones."""

    @classmethod
    def from_settings(cls, values: Mapping[str, object]) -> ReviewConfig:
        """Build the slice from a flat settings dict, missing keys falling back to the defaults."""
        return cls(**_values_of(cls, values))

    @property
    def effective_model(self) -> str:
        """The model the content review runs: the one named, else its provider's default."""
        return self.model or default_model(self.provider)

    @property
    def think(self) -> bool | str:
        """Return how the content review asks a reasoning model to think (see ``RequestProfile``)."""
        return request_profile(self.effective_model, self.provider).think

    @property
    def temperature(self) -> float:
        """Return the temperature the content review is sent at."""
        return review_temperature(self.effective_model, self.provider)


@dataclass(frozen=True)
class OutputConfig:
    """What a run writes beside the cache: Word files and text files."""

    docx_format: DocxFormat = DEFAULTS["docx_format"]
    docx_enabled: bool = DEFAULTS["docx_enabled"]
    text_enabled: bool = DEFAULTS["text_enabled"]
    text_anonymized_enabled: bool = DEFAULTS["text_anonymized_enabled"]

    def __post_init__(self) -> None:
        # A run writes one text file: with both keys on, the anonymized one.
        if self.text_anonymized_enabled:
            object.__setattr__(self, "text_enabled", False)

    @classmethod
    def from_settings(cls, values: Mapping[str, object]) -> OutputConfig:
        """Build the slice from a flat settings dict, missing keys falling back to the defaults."""
        return cls(**_values_of(cls, values))

    @property
    def writes_text_files(self) -> bool:
        """Whether a run saves text files (which the next run must not read as inputs)."""
        return self.text_enabled or self.text_anonymized_enabled

    @property
    def writes_output_files(self) -> bool:
        """Whether a run saves any file into ``output_dir`` (not just the cache)."""
        return self.docx_enabled or self.writes_text_files


@dataclass(frozen=True)
class AnonymizerSettings:
    """What the anonymizer hides, as the settings keep it: texts and patterns, nothing resolved.

    The settings keep ``None`` where nothing was chosen, so a later change to the anonymizer's own
    defaults reaches this teacher; ``resolved`` is the value the passes read.
    """

    enabled: bool = field(
        default=DEFAULTS["anonymization_enabled"], metadata={_SETTINGS_KEY: "anonymization_enabled"}
    )
    """Whether personal information is hidden before text leaves for a model."""
    primary_model: str | None = field(
        default=None, metadata={_SETTINGS_KEY: "anonymizer_primary_model"}
    )
    """``None`` derives the spaCy model from the document language."""
    secondary_model: str | None = field(
        default=SECONDARY_MODEL_AUTO, metadata={_SETTINGS_KEY: "anonymizer_secondary_model"}
    )
    """:data:`SECONDARY_MODEL_AUTO`, :data:`SECONDARY_MODEL_NONE`, or a model name."""
    patterns: tuple[tuple[str, str], ...] | None = field(
        default=None, metadata={_SETTINGS_KEY: "anonymizer_patterns"}
    )
    """``None`` for the anonymizer's own list, ``()`` for no regex anonymization."""
    hide: tuple[str, ...] | None = field(default=None, metadata={_SETTINGS_KEY: "anonymizer_hide"})
    """Texts hidden wherever they stand, whatever the models and patterns find."""
    keep: tuple[str, ...] | None = field(default=None, metadata={_SETTINGS_KEY: "anonymizer_keep"})
    """Texts left as they are, whatever the models and patterns find."""

    def __post_init__(self) -> None:
        # A setting arrives as a list; the value it stands for does not change afterwards.
        for name in ("hide", "keep"):
            texts = getattr(self, name)
            if texts is not None:
                object.__setattr__(self, name, tuple(texts))
        if self.patterns is not None:
            object.__setattr__(self, "patterns", tuple((tag, rule) for tag, rule in self.patterns))

    @classmethod
    def from_settings(cls, values: Mapping[str, object]) -> AnonymizerSettings:
        """Build the slice from a flat settings dict, missing keys falling back to the defaults."""
        return cls(**_values_of(cls, values))

    @property
    def resolved(self) -> AnonymizerConfig:
        """Return the settings as the anonymizer reads them, its patterns resolved.

        The one place the stored settings become an :class:`AnonymizerConfig`, so a run, a preview
        and the status box all start from the same settings.
        """
        return AnonymizerConfig(
            primary_model=self.primary_model,
            secondary_model=self.secondary_model,
            patterns=resolve_patterns(self.patterns),
            hide=self.hide or (),
            keep=self.keep or (),
        )


@dataclass(frozen=True)
class Config:
    """One run's configuration, derived from the command line or the GUI.

    The folders and what a batch is about are the caller's; the rest comes from the settings and
    is grouped by the stage that reads it, each group a slice of its own.
    """

    # ── The batch ────────────────────────────────────────────────────────────
    input_dir: Path
    output_dir: Path
    recursive: bool

    # ── Reading ──────────────────────────────────────────────────────────────
    ocr: OcrConfig
    """How pages are read and prepared."""
    language: str
    """The document language: what is read, proofread and hidden."""
    ollama_url: str
    ocr_timeout: int = DEFAULTS["ocr_timeout"]
    """How long one recognition request may wait."""
    recognition_enabled: bool = DEFAULTS["recognition_enabled"]
    """Whether scans are read at all; off, a scan is skipped, not failed."""
    scan_marks: bool = DEFAULTS["scan_marks"]
    """Whether a run keeps where the lines of a scan sit (the Check tab's marks)."""
    debug: bool = DEFAULTS["debug"]

    # ── This computer ────────────────────────────────────────────────────────
    hardware_profile: HardwareProfileSetting = DEFAULTS["hardware_profile"]
    """Detect this computer, or a profile chosen by hand (recommendations and the memory warning)."""
    keep_awake: bool = DEFAULTS["keep_awake"]
    """Keep the computer awake while a run is going."""

    # ── The stages ───────────────────────────────────────────────────────────
    proofreading: ProofreadingConfig = field(default_factory=ProofreadingConfig)
    review: ReviewConfig = field(default_factory=ReviewConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    anonymizer: AnonymizerSettings = field(default_factory=AnonymizerSettings)

    @property
    def review_runs(self) -> bool:
        """Whether the content review runs: it is ticked, and so is the proofreading it judges."""
        return self.review.enabled and self.proofreading.enabled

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
        here, so a key means the same in both.  Keys *values* does not hold fall back to
        :data:`DEFAULTS`; the folders and ``recursive`` are the caller's, because they are what a
        batch is about rather than a setting of the app.  Every other field is read from the
        schema (:func:`_values_of`), so no key is listed twice.
        """
        settings = normalize_settings(dict(values)).values
        return cls(
            **_values_of(cls, settings),
            input_dir=input_dir,
            output_dir=output_dir,
            recursive=recursive,
            ocr=ocr if ocr is not None else OcrConfig.from_settings(settings),
            proofreading=ProofreadingConfig.from_settings(settings),
            review=ReviewConfig.from_settings(settings),
            output=OutputConfig.from_settings(settings),
            anonymizer=AnonymizerSettings.from_settings(settings),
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
