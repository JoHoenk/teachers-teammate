"""The decisions one run makes: its windows, its reading, its anonymizer, its scan places.

A run is handed its adapters; what it *decides* with them is here, where this run's settings meet
this computer's facts.  The composition root builds the adapters and hands them in
(:class:`~teachers_teammate.application.run._parts.RunDependencies`), so a run names no
infrastructure module and each rule below is tested over fakes.
"""

from __future__ import annotations

import threading

from ...config import Config
from ...domain.context_budget import RunWindows
from ...domain.engine_specs import ReadSpec
from ...domain.hardware_profile import HardwareDetection
from ...domain.local_models import READER_MODELS
from ...domain.ocr_engines import engine_info
from ...exceptions import ProviderNotAvailableError
from ...run_rules import resolve_run_windows
from ...texts.addons import anonymizer_notice
from ...texts.dialogs import cli_warning
from ...texts.run import personal_info_not_removed
from ..engines import ScanPlaces, reading_refusal
from ..ports import NameHider, Reporter
from ._parts import RunDependencies


class RunStages:
    """The parts of one run it decides itself, over the adapters it is handed.

    One value per start: the config the teacher chose, this computer as the run met it, and the
    root's ports.  Nothing here builds an adapter — the engines, the preparation of a page, the
    built-in reader and the anonymizer are asked of the root, which builds each one once.
    """

    def __init__(
        self,
        config: Config,
        deps: RunDependencies,
        *,
        reporter: Reporter,
        hardware: HardwareDetection | None = None,
    ) -> None:
        """Hold one run's settings, its ports, and the computer it runs on.

        Args:
            config: This run's settings: the engine, the language, the windows, the debug folder.
            deps: What the root hands the run: its ports, its stores and its engines' builders.
            reporter: Where this run's warnings go; the run's own, as the rest of its lines.
            hardware: The graphics card that runs Ollama; ``None`` keeps the base window.
        """
        self._config = config
        self._deps = deps
        self._reporter = reporter
        self._hardware = hardware

    # ── what the run asks ─────────────────────────────────────────────────

    def resolved_windows(self) -> RunWindows:
        """Return the context windows this run's requests ask for and are checked against."""
        return resolve_run_windows(self._config, self._hardware)

    def reading_refusal(self, spec: ReadSpec) -> str:
        """Return why reading pages with *spec* is refused, ``""`` when allowed or not reading."""
        return reading_refusal(
            spec.engine,
            spec.model,
            locate=self._deps.locate,
            ollama_url=self._config.ollama_url,
            recognition=self._config.recognition_enabled,
        )

    def build_scan_places(self, stop_event: threading.Event | None = None) -> ScanPlaces | None:
        """Return what keeps the places of a scan's lines, or ``None`` when the run keeps none.

        Off with the setting, or when no page is read.  With the built-in reader its own lines
        are used; another reader is joined by the built-in one, which reads each page alongside —
        and when its models are not there nothing is read: no mark, no message, no download.
        """
        cfg = self._config
        if not (cfg.scan_marks and cfg.recognition_enabled):
            return None
        info = engine_info(cfg.ocr.engine)
        if info is not None and info.line_places:
            return ScanPlaces(None, stop_event)
        if self._deps.model_files.missing(READER_MODELS):
            return None
        return ScanPlaces(self._deps.places_reader(stop_event), stop_event)

    def build_anonymizer_for_run(self) -> NameHider | None:
        """Return the anonymizer of this run, or ``None`` when nothing is removed.

        Anonymization does not depend on proofreading: with "Remove personal info" ticked the
        anonymizer is built even when nothing is sent anywhere, so the run can fill the session
        cache and the anonymized text file has something to write.  A missing add-on ends a run
        that sends text, and only costs the preview cache of one that sends none.
        """
        cfg = self._config
        if not cfg.anonymization_enabled:
            return None
        try:
            return self.build_anonymizer()
        except ProviderNotAvailableError as exc:
            if cfg.correction_enabled:
                raise  # text would be sent unprotected: the run must not start
            # Nothing is sent anywhere, so the missing add-on only costs the preview cache.
            self._reporter.warn(cli_warning(personal_info_not_removed(exc)))
            return None

    def build_text_anonymizer(self, shared: NameHider | None = None) -> NameHider | None:
        """Return the anonymizer for anonymized text files, or ``None`` when they are off.

        Reuses *shared* (the anonymizer that protects the LLM stages) when there is one.
        """
        if not self._config.text_anonymized_enabled:
            return None
        return shared or self.build_anonymizer()

    def build_anonymizer(self) -> NameHider:
        """Return the anonymizer of this config's language and settings.

        Privacy resolves the settings into the models and patterns an anonymizer loads, so a run,
        a comparison and a text export all hide the same names; its notice reaches the teacher
        here, where a reporter is at hand.
        """
        anonymizer, notice = self._deps.names_for(self._config)
        if notice is not None:
            self._reporter.warn(anonymizer_notice(notice))
        return anonymizer
