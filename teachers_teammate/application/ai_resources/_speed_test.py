"""The speed test: how fast this computer runs the models chosen on the AI models page.

The test measures the **machine**, not the answer length: how many errors a class makes is not
something a test can know, so the answer length comes from the catalog and from real runs.  Three
steps, each sent the way a run sends it: the drawn page through the reading engine, one paragraph
through step ① of the proofreading, and the corrected paragraph through the content review.  The
rates come off what the server reported of those requests
(:class:`~teachers_teammate.domain.request_figures.RequestFigures`), so the test counts nothing
itself and the answer caps a run does not send are not sent here either.

What is not the engine's is the server's, and is asked through ``OllamaServerService``: whether it
can be reached at all, which models it holds in memory, the load time a warm-up request pays, and
the share of each model that sits on the graphics card.

It runs **only when the teacher clicks "Test speed"**: it occupies the graphics card, possibly on
a server other people use.  A stop between two steps ends the test
(:exc:`~teachers_teammate.exceptions.RunStoppedError`), and nothing measured so far is kept.

The test's inputs are made up, so no corpus text and no licence question is involved: a full A4
page of printed text for the reading model, and one paragraph per language
(:mod:`~teachers_teammate.domain.speed_test_texts`) for the writing ones.  The page is drawn by an
adapter the caller hands over, and the folder it is drawn into comes from the caller too, so this
layer imports neither an image library nor a temporary directory.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
import logging
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Protocol

from ...domain.context_budget import BASE_NUM_CTX, RunWindows
from ...domain.correction_policy import DEFAULT_LEVEL
from ...domain.engine_specs import CORRECTIONS_ONLY, ProofreadSpec, ReadSpec, ReviewSpec
from ...domain.formatted_text import PLAIN
from ...domain.hardware_profile import HardwareDetection
from ...domain.model_tags import normalize_tag
from ...domain.ollama_address import normalize_ollama_url
from ...domain.performance_estimate import (
    ModelSpeed,
    ProbeResult,
    ProgressFn,
    SpeedStep,
    StepOutcome,
    StepResult,
)
from ...domain.providers import OLLAMA_PROVIDER
from ...domain.request_figures import RequestFault, RequestFigures, fault_of
from ...domain.request_profile import request_profile, review_temperature
from ...domain.speed_test_texts import sample_paragraph
from ...domain.stages import Stage
from ...domain.system_facts import ServerFacts
from ...exceptions import (
    OCRError,
    OllamaUnreachableError,
    OnlineOcrNotAllowedError,
    RunStoppedError,
    StageError,
    StageErrorKind,
    stop_requested,
)
from ...messages import (
    Message,
    MessageKey,
    message_of,
    speed_no_token_counts_page,
    speed_no_token_counts_paragraph,
)
from ...settings_schema import DEFAULTS
from ..engines import TextEngines
from ._servers import OllamaServerService

if TYPE_CHECKING:
    from ._speed import SpeedChoices

_logger = logging.getLogger(__name__)


class EnginesFor(Protocol):
    """Builds the text engines of one test: a run's engines, made without a run's settings."""

    def __call__(
        self,
        choices: SpeedChoices,
        *,
        stop_event: threading.Event | None,
        figures: Callable[[RequestFigures], None],
        tmp_dir: Path,
    ) -> TextEngines:
        """Return engines for *choices*, every request's figures to *figures*.

        *tmp_dir* is where the drawn page is prepared, *stop_event* the teacher's *stop now*,
        which abandons the request being made.
        """
        ...


class DrawPage(Protocol):
    """Draws the test page at a resolution and returns where it wrote it."""

    def __call__(self, path: Path, *, dpi: int) -> Path: ...


class Scratch(Protocol):
    """Keeps a folder for the length of the test, and makes nothing of it afterwards."""

    def __call__(self) -> AbstractContextManager[str]: ...


@dataclass(frozen=True)
class SpeedTestParts:
    """What the speed test is built from: the server's facts, and three things it cannot do."""

    ollama: OllamaServerService
    """The server's business: is it there, what is loaded, what a warm-up costs."""
    engines_for: EnginesFor
    """Builds the engines: the composition's, on the run's own factory."""
    draw_page: DrawPage
    """Draws the test page: an adapter, because drawing an image is not this layer's."""
    scratch: Scratch
    """Makes the folder the page is drawn in: the composition's temporary directory."""


@dataclass(frozen=True)
class _StepRun:
    """What measuring one step of the test needs: the engines of the whole test, and where it runs.

    The three steps share it, so a step is handed one value instead of the several it would
    otherwise repeat, and the engines are built once for all of them.
    """

    engines: TextEngines
    choices: SpeedChoices
    measured: _Measured
    url: str
    installed: list[str]
    tmp_dir: Path
    stop: threading.Event | None


@dataclass
class _Measured:
    """What the requests of one step reported, in the order they answered."""

    figures: list[RequestFigures] = field(default_factory=list)

    def record(self, figures: RequestFigures) -> None:
        """Keep what one request of the step cost."""
        self.figures.append(figures)

    @property
    def last(self) -> RequestFigures:
        """Return what the last request of the step cost, or nothing when it reported none."""
        return self.figures[-1] if self.figures else RequestFigures()


class SpeedTest:
    """Measures how fast the server runs the chosen models; see the module docstring."""

    def __init__(self, parts: SpeedTestParts) -> None:
        """Create the test over the server, the engines and the page drawing it is handed."""
        self._parts = parts

    def run(
        self,
        choices: SpeedChoices,
        *,
        hardware: HardwareDetection | None = None,
        on_battery: bool | None = None,
        cancel_event: threading.Event | None = None,
        on_progress: ProgressFn | None = None,
    ) -> ProbeResult:
        """Measure every step of *choices* and return what was found.

        *hardware* and *on_battery* are recorded with the result: a share of 0 on a computer with
        a graphics card means Ollama did not use it, and a measurement on a battery is not one to
        compare with a plugged-in run.

        Raises:
            :exc:`~teachers_teammate.exceptions.RunStoppedError`: the teacher stopped the test.
        """
        if stop_requested(cancel_event):
            raise RunStoppedError
        url = normalize_ollama_url(choices.ollama_url)
        gpu_found = hardware is not None and hardware.gpu_name is not None
        # One answer tells "unreachable" from "no model installed": a server that cannot be
        # reached must not look like a test that found every model missing.
        snapshot = self._parts.ollama.snapshot(url)
        if snapshot.unreachable is not None:
            _logger.info("speed test: server unreachable: %s", snapshot.unreachable)
            return ProbeResult(
                on_battery=on_battery, gpu_found=gpu_found, error=snapshot.unreachable
            )
        installed = snapshot.tags
        before = snapshot.facts(loaded=self._parts.ollama.activity(url).loaded)
        tested = {normalize_tag(tag) for tag in choices.models()}
        shared = any(normalize_tag(name) not in tested for name in before.loaded_names())
        try:
            steps, swaps = self._measure(
                choices,
                url=url,
                installed=installed,
                cancel_event=cancel_event,
                on_progress=on_progress,
            )
        except OllamaUnreachableError as exc:
            _logger.info("speed test: server unreachable: %s", type(exc).__name__)
            return ProbeResult(
                facts=before,
                on_battery=on_battery,
                gpu_found=gpu_found,
                error=message_of(exc),
            )
        after_snapshot = self._parts.ollama.snapshot(url)
        after = after_snapshot.facts(loaded=self._parts.ollama.activity(url).loaded)
        return ProbeResult(
            steps=_decorate(steps, after=after),
            facts=after,
            snapshot=after_snapshot,
            on_battery=on_battery,
            shared=shared,
            swaps=swaps,
            gpu_found=gpu_found,
        )

    # ── the steps ────────────────────────────────────────────────────────────

    def _measure(
        self,
        choices: SpeedChoices,
        *,
        url: str,
        installed: list[str],
        cancel_event: threading.Event | None,
        on_progress: ProgressFn | None,
    ) -> tuple[list[StepResult], bool]:
        """Measure the reading, proofreading and review steps in that order.

        Returns the results and whether the models swap: the proofreading model was loaded by
        its own step and gone once the review model was loaded, so every file pays both loads.
        The reading model is left out: it is always another model than the writing ones.
        """
        results: list[StepResult] = []
        swaps = False
        has_review = bool(choices.review_model and choices.review_model != choices.writing_model)
        total = sum(map(bool, (choices.reading_model, choices.writing_model, has_review)))
        with self._parts.scratch() as tmp:
            run = self._step_run(
                choices,
                tmp_dir=Path(tmp),
                url=url,
                installed=installed,
                cancel_event=cancel_event,
            )
            if run.choices.reading_model:
                results.append(
                    self._reading(
                        run, number=len(results) + 1, total=total, on_progress=on_progress
                    )
                )
            writing_loaded = False
            if run.choices.writing_model:
                results.append(
                    self._proofreading(
                        run, number=len(results) + 1, total=total, on_progress=on_progress
                    )
                )
                writing_loaded = self._is_loaded(url, run.choices.writing_model)
            if has_review:
                results.append(
                    self._review(run, number=len(results) + 1, total=total, on_progress=on_progress)
                )
                swaps = writing_loaded and not self._is_loaded(url, run.choices.writing_model)
        return results, swaps

    def _step_run(
        self,
        choices: SpeedChoices,
        *,
        tmp_dir: Path,
        url: str,
        installed: list[str],
        cancel_event: threading.Event | None,
    ) -> _StepRun:
        """Return what measuring one step of *choices* needs: the engines, and where they write.

        The engines are built once for the whole test, so every step of it goes out the way a
        run's request goes out, and the stop ends whichever step is running.
        """
        measured = _Measured()
        return _StepRun(
            engines=self._parts.engines_for(
                choices,
                stop_event=cancel_event,
                figures=measured.record,
                tmp_dir=tmp_dir,
            ),
            choices=choices,
            measured=measured,
            url=url,
            installed=installed,
            tmp_dir=tmp_dir,
            stop=cancel_event,
        )

    def _reading(
        self,
        run: _StepRun,
        *,
        number: int,
        total: int,
        on_progress: ProgressFn | None,
    ) -> StepResult:
        """Draw the test page and read it with the reading model, as a run reads a scan."""
        _announce(on_progress, SpeedStep.READING, run.choices.reading_model, number, total)
        try:
            reader = run.engines.reader(reading_spec(run.choices))
        except OnlineOcrNotAllowedError as exc:
            # The privacy rule refuses reading alone: the writing steps are measured all the same.
            _logger.info("speed test: reading is refused by the privacy rule")
            return StepResult(
                SpeedStep.READING,
                run.choices.reading_model,
                StepOutcome.SKIPPED,
                message=message_of(exc),
            )
        # The page is drawn here, so a step that is skipped costs no image.
        page = self._parts.draw_page(
            run.tmp_dir / "speed-test-page.png", dpi=run.choices.ocr.pdf_render_dpi
        )
        return self._step(
            run,
            SpeedStep.READING,
            run.choices.reading_model,
            window=BASE_NUM_CTX,
            send=lambda: reader.read_pages((reader.prepare(page).path,)),
        )

    def _proofreading(
        self,
        run: _StepRun,
        *,
        number: int,
        total: int,
        on_progress: ProgressFn | None,
    ) -> StepResult:
        """Proofread the test paragraph with step ① alone, as *Corrections only* does."""
        _announce(on_progress, SpeedStep.PROOFREADING, run.choices.writing_model, number, total)
        unit = run.engines.proofreader(proofreading_spec(run.choices))
        paragraph = sample_paragraph(run.choices.language)
        return self._step(
            run,
            SpeedStep.PROOFREADING,
            run.choices.writing_model,
            window=run.choices.num_ctx,
            send=lambda: unit(paragraph, PLAIN),
        )

    def _review(
        self,
        run: _StepRun,
        *,
        number: int,
        total: int,
        on_progress: ProgressFn | None,
    ) -> StepResult:
        """Review the test paragraph with the content review's own model and prompt."""
        _announce(on_progress, SpeedStep.REVIEW, run.choices.review_model, number, total)
        review = run.engines.reviewer(review_spec(run.choices))
        corrected = sample_paragraph(run.choices.language)

        def send() -> None:
            outcome = review.evaluate(corrected, run.choices.language, text_format=PLAIN)
            # A review that could not be asked for is a warning, not an error: raise it, so
            # every step's failure is read the same way.
            if run.measured.last.fault:
                raise StageError(
                    outcome.warning or Message(MessageKey.UNEXPECTED_ERROR),
                    kind=StageErrorKind.PROVIDER,
                    stage=Stage.EVALUATION,
                )

        return self._step(
            run,
            SpeedStep.REVIEW,
            run.choices.review_model,
            window=run.choices.num_ctx,
            send=send,
        )

    def _step(
        self,
        run: _StepRun,
        step: SpeedStep,
        model: str,
        *,
        window: int,
        send: Callable[[], object],
    ) -> StepResult:
        """Warm *model* up, send the step's requests and turn what they cost into a speed.

        *window* is the context window of the step's requests.  *send* asks the engine; what it
        hands back is the engine's business (a read document, a proofread text, a review), and
        only the requests' figures are read here.

        Raises:
            OllamaUnreachableError: the server cannot be used, which ends the whole test.
            RunStoppedError: the teacher stopped the test.
        """
        if not _is_installed(model, run.installed):
            return StepResult(step, model, StepOutcome.SKIPPED)
        if stop_requested(run.stop):
            raise RunStoppedError
        run.measured.figures.clear()
        try:
            # The server loads a model inside its first request; counting that load as reading
            # or writing would report a speed no file of a run reaches.
            load_s = self._parts.ollama.warm_up(run.url, model, num_ctx=window, stop=run.stop)
            send()
        except StageError as exc:
            # The warm-up raises the request's own error, a reading carries it as its cause, a
            # model's step reports it with the request's figures.
            raised = exc if isinstance(exc, OCRError) else exc.__cause__
            fault = run.measured.last.fault or fault_of(raised) or "error"
            return _unanswered(step, model, fault, exc)
        figures = run.measured.last
        speed = _speed_of(figures, load_s=load_s, reading=step is SpeedStep.READING)
        if speed is not None:
            return StepResult(step, model, StepOutcome.MEASURED, speed=speed)
        if figures.answer_tokens is None:
            # No answer came back at all: the request was cut off by its window or by its time,
            # and only the seconds it waited are this request's own, so there is nothing to
            # divide.  The machine, not the model, is what the teacher has to hear about.
            return StepResult(step, model, StepOutcome.TOO_SLOW)
        message = (
            speed_no_token_counts_page()
            if step is SpeedStep.READING
            else speed_no_token_counts_paragraph()
        )
        return StepResult(step, model, StepOutcome.FAILED, message=message)

    def _is_loaded(self, url: str, model: str) -> bool:
        """Return whether the server holds *model* in memory right now."""
        return self._parts.ollama.activity(url, model).has(model)


# ── the specs of the test ────────────────────────────────────────────────────


def reading_spec(choices: SpeedChoices) -> ReadSpec:
    """Return the spec that reads the test page: the one a run with *choices* would read with."""
    return ReadSpec(
        engine=choices.ocr.engine,
        model=choices.reading_model,
        recipe=choices.ocr.recipe,
        language=choices.language,
        timeout=int(DEFAULTS["ocr_timeout"]),
        temperature=choices.ocr.temperature,
    )


def proofreading_spec(choices: SpeedChoices) -> ProofreadSpec:
    """Return the spec that proofreads the test paragraph: step ① alone, as a run sends it.

    The profile is the catalog's, resolved for Ollama, so the request is the one a run with these
    settings sends: the same system prompt, the same temperature and the same sampling values.
    """
    return ProofreadSpec(
        provider=OLLAMA_PROVIDER,
        model=choices.writing_model,
        profile=request_profile(choices.writing_model, OLLAMA_PROVIDER),
        steps=CORRECTIONS_ONLY,
        level=DEFAULT_LEVEL,
        language=choices.language,
        window=choices.num_ctx,
    )


def review_spec(choices: SpeedChoices) -> ReviewSpec:
    """Return the spec that reviews the test paragraph: the app's own prompt and temperature."""
    return ReviewSpec(
        provider=OLLAMA_PROVIDER,
        model=choices.review_model,
        prompt=DEFAULTS["evaluate_prompt"],
        temperature=review_temperature(choices.review_model, OLLAMA_PROVIDER),
        think=request_profile(choices.review_model, OLLAMA_PROVIDER).think,
        window=choices.num_ctx,
    )


def windows_of(choices: SpeedChoices) -> RunWindows:
    """Return the context windows the test's requests are sent at: the run's base window."""
    return RunWindows(proofreading=choices.num_ctx, evaluation=choices.num_ctx)


# ── what one request cost, as a speed ────────────────────────────────────────


def _rate(tokens: int | None, seconds: float) -> float:
    """Return *tokens* per second (0 when the server reported neither tokens nor seconds)."""
    return tokens / seconds if tokens and seconds > 0 else 0.0


def _speed_of(figures: RequestFigures, *, load_s: float | None, reading: bool) -> ModelSpeed | None:
    """Return the speed one request measured, or ``None`` when the server counted too little."""
    read_tps = _rate(figures.prompt_tokens, figures.prompt_seconds)
    write_tps = _rate(figures.answer_tokens, figures.answer_seconds)
    if read_tps <= 0 or write_tps <= 0:
        return None
    chars_per_token = (
        figures.prompt_chars / figures.prompt_tokens
        if not reading and figures.prompt_chars and figures.prompt_tokens
        else None
    )
    return ModelSpeed(
        read_tps=read_tps,
        write_tps=write_tps,
        load_s=load_s,
        image_tokens=figures.prompt_tokens if reading else None,
        chars_per_token=chars_per_token,
    )


def _decorate(steps: list[StepResult], *, after: ServerFacts) -> tuple[StepResult, ...]:
    """Fill in each measured step's share on the graphics card from ``/api/ps``."""
    decorated: list[StepResult] = []
    for item in steps:
        loaded = after.loaded_model(item.model) if item.speed is not None else None
        if item.speed is None or loaded is None:
            decorated.append(item)
            continue
        decorated.append(
            StepResult(
                item.step,
                item.model,
                item.outcome,
                speed=ModelSpeed(
                    read_tps=item.speed.read_tps,
                    write_tps=item.speed.write_tps,
                    load_s=item.speed.load_s,
                    on_card=loaded.on_card_share,
                    image_tokens=item.speed.image_tokens,
                    chars_per_token=item.speed.chars_per_token,
                ),
                message=item.message,
            )
        )
    return tuple(decorated)


def _announce(
    on_progress: ProgressFn | None, step: SpeedStep, model: str, number: int, total: int
) -> None:
    """Tell the caller which step starts now (it has no other sign of life for a minute)."""
    if on_progress is not None:
        on_progress(step, model, number, total)


def _unanswered(step: SpeedStep, model: str, fault: RequestFault, error: StageError) -> StepResult:
    """Return the result of a step whose request got no answer, for the reason *fault*.

    Raises:
        OllamaUnreachableError: the server cannot be used.
    """
    message = message_of(error)
    if fault == "unreachable":
        raise OllamaUnreachableError(message) from error
    _logger.info("speed test: %s got no answer: %s", model, fault)
    # Not in time: the machine is too slow, which is what the teacher has to know.
    outcome = StepOutcome.TOO_SLOW if fault == "timeout" else StepOutcome.FAILED
    return StepResult(step, model, outcome, message=message)


def _is_installed(model: str, installed: list[str]) -> bool:
    """Return whether *model* is installed (a bare name means ``:latest``)."""
    wanted = normalize_tag(model)
    return any(normalize_tag(name) == wanted for name in installed)
