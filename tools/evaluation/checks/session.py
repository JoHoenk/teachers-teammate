"""One invocation of the check: the models it walks, what stops a setup, and the lines it shows.

``tools/verify_model_catalog.py`` parses arguments and prints; what ``structured-output``,
``smoke`` and ``--continue`` do with a model lives here, so it can be driven without the command
line:

* :class:`Session` — the setups a check walks: every model at its own temperature, screened by the
  size gate and the smoke check, its runs judged by gate 1's rule;
* :class:`Checked` — what checking one model produced: its runs, or the screen that kept them back;
* :func:`model_lines` and :func:`window_note` — what the record says about a model before it is
  asked;
* :func:`run_report`, :func:`smoke_run_report`, :func:`retry_report` and :func:`request_report` —
  the callbacks that say one run and one request as they happen.

The lines are this layer's — :func:`~.structured_check.report_lines` words a run,
:func:`~.smoke.smoke_label` names a setup — and where they go is the command line's
:data:`~.say.Say`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from teachers_teammate.domain.context_budget import PROOFREADING_NUM_CTX_CAP, automatic_num_ctx
from teachers_teammate.domain.hardware_profile import FULL_SPEED_SHARE, NOMINAL_CARD_GB
from teachers_teammate.domain.model_catalog import OLLAMA_CATALOG

from ..run import defaults
from .check_rule import CheckRun
from .gate_one import answer_saver, model_info
from .say import Say
from .smoke import SMOKE_FIXTURES, Smoke, SmokeCheck, smoke_label
from .structured_check import (
    FIXTURES,
    RUNS_AT_TEMPERATURE,
    margin_lines,
    report_lines,
    seed_settings,
)

if TYPE_CHECKING:
    from teachers_teammate.domain.request_profile import RequestProfile

    from ..run.measure import ServerProbe
    from ..run.progress import Progress
    from .check_rule import CheckRule
    from .fit_gate import FitGate
    from .structured_check import StructuredOutputCheck


@dataclass
class Checked:
    """What checking one model produced: its runs, or the failed smoke check that kept them back."""

    runs: list[CheckRun]
    skipped: Smoke | None = None
    """The failed smoke check, when the eighteen runs were not sent."""


@dataclass
class Session:
    """What one invocation of the check needs: the server, the rule, the saved answers, the words.

    A session walks the models the command line named.  Each is asked at its own temperature and
    its own profile, screened before its first request — by the size limit and by the smoke check —
    and then run through gate 1's eighteen requests.
    """

    url: str
    probe: ServerProbe
    check: StructuredOutputCheck
    temperature: float | None
    """The temperature every model is checked at, or ``None`` for each model's profile value."""
    answers_file: Path | None
    progress: Progress
    say: Say
    """Where the record's lines go: the command line's ``print``."""
    smoke: bool = True
    """Whether the smoke check screens each setup before the eighteen runs."""
    fit: FitGate | None = None
    """The size limit every setup is screened against, or ``None`` when the check is off."""

    def temperature_of(self, tag: str) -> float:
        """Return the temperature *tag* is checked at."""
        return defaults.temperature_for(tag, self.temperature)

    def _smoke_check(self, tag: str, profile: RequestProfile) -> SmokeCheck:
        """Return the smoke check of *tag*: gate 1's requests, its rule and its answers file."""
        return SmokeCheck(
            self.check,
            probe=self.probe,
            on_run=smoke_run_report(self.check.rule, self.say, self.progress),
            on_sent=answer_saver(tag, self.probe, self.answers_file, profile),
            on_request=request_report(self.progress),
        )

    def verdict(self, checked: Checked) -> bool | None:
        """Return whether *checked* passes, or ``None`` when the smoke check made no verdict.

        A hard smoke failure is a gate-1 FAIL as it stands, because gate 1 fails on any hard
        failure.  A soft one is not a verdict: gate 1 allows soft failures, so the setup is
        neither passed nor failed until ``--continue --force`` finishes it.
        """
        if checked.skipped is None:
            return self.check.passes(checked.runs)
        return False if checked.skipped.hard else None

    def check_model(self, tag: str) -> Checked:
        """Check *tag*, say what the record holds about it and return its runs.

        The smoke check runs first, and its requests are gate 1's: a setup that passes it is
        continued from its own answers, so nothing is asked twice.  A setup that fails it is not
        sent the eighteen runs — the smoke check is the first stage, not a verdict.
        """
        temperature = self.temperature_of(tag)
        profile = self.check.profile_of(tag, temperature)
        self._say_model(tag, profile)
        label = smoke_label(tag, profile, self.check.window)
        if (failure := self._stopped_by_fit(tag, label)) is not None:
            self.progress.skip(self._expected(tag))
            self.say("  → skipped: the model does not fit the limit, so no request is sent")
            return Checked([], failure)
        previous: list[CheckRun] = []
        done: set[tuple[str, int, int]] = set()
        if self.smoke:
            smoke = self._run_smoke(tag, temperature, profile, label)
            if not smoke.passed:
                self.progress.skip(self._expected(tag) - smoke.requests)
                self.say("  → skipped: the smoke check failed, so the eighteen runs are not sent")
                if not smoke.hard:
                    self.say(
                        "  → no verdict: a soft failure; `--continue FILE --force` finishes it"
                    )
                return Checked([], smoke)
            previous, done = list(smoke.runs), set(smoke.done)
        runs = self.run_gate(tag, temperature, profile, previous=previous, done=done)
        self._say_lines(margin_lines(runs))
        return Checked(runs)

    def screen(self, tag: str) -> tuple[str, Smoke]:
        """Screen *tag* without the eighteen runs and return the setup's name and its result.

        The size limit comes first, then the smoke check.
        """
        temperature = self.temperature_of(tag)
        profile = self.check.profile_of(tag, temperature)
        self._say_lines(model_lines(self.url, self.probe, tag, profile))
        label = smoke_label(tag, profile, self.check.window)
        if (failure := self._stopped_by_fit(tag, label)) is not None:
            self.progress.skip(len(SMOKE_FIXTURES))
            return label, failure
        smoke = self._run_smoke(tag, temperature, profile, label)
        if smoke.requests < len(SMOKE_FIXTURES):
            self.progress.skip(len(SMOKE_FIXTURES) - smoke.requests)
        else:
            self.progress.grow(smoke.requests - len(SMOKE_FIXTURES))
        return label, smoke

    def run_gate(
        self,
        tag: str,
        temperature: float,
        profile: RequestProfile,
        *,
        previous: list[CheckRun],
        done: set[tuple[str, int, int]],
    ) -> list[CheckRun]:
        """Send the runs of gate 1 that are not *done* and return *previous* followed by them."""
        runs = self.check.run(
            tag,
            temperature,
            on_run=run_report(self.check.rule, self.say, self.progress),
            on_retry=retry_report(self.say, self.progress, temperature),
            on_sent=answer_saver(tag, self.probe, self.answers_file, profile),
            on_request=request_report(self.progress),
            previous=previous,
            done=done,
        )
        return previous + runs

    def _stopped_by_fit(self, tag: str, label: str) -> Smoke | None:
        """Return the size limit's failure of *tag*, said, or ``None`` when it may be asked."""
        if self.fit is None:
            return None
        failure = self.fit.check(tag, self.check.window)
        if failure is not None:
            self.say(f"  {failure.line(label)}")
        return failure

    def _run_smoke(
        self, tag: str, temperature: float, profile: RequestProfile, label: str
    ) -> Smoke:
        """Run the smoke check of *tag* and say its result and its warnings."""
        smoke = self._smoke_check(tag, profile).run(tag, temperature)
        self.say(f"  {smoke.line(label)}")
        self._say_lines(f"  WARNING: {warning}" for warning in smoke.warnings)
        return smoke

    def _say_model(self, tag: str, profile: RequestProfile) -> None:
        """Say what the record holds about *tag*, and where the app asks it at another window."""
        self._say_lines(model_lines(self.url, self.probe, tag, profile))
        note = window_note(tag, self.check.window)
        if note:
            self.say(note)

    def _say_lines(self, lines: Iterable[str]) -> None:
        """Say *lines*, and nothing at all when there are none."""
        for line in lines:
            self.say(line)

    def _expected(self, tag: str) -> int:
        """Return how many requests the first round of *tag* is expected to make."""
        return len(FIXTURES) * (RUNS_AT_TEMPERATURE if self.temperature_of(tag) > 0 else 1)


def model_lines(url: str, probe: ServerProbe, tag: str, profile: RequestProfile) -> list[str]:
    """Return what the record says about a model before its requests: settings, weights, profile."""
    return [
        f"{tag}:",
        f"  {seed_settings(url, tag)}",
        f"  {model_line(probe, tag)}",
        f"  {profile_line(profile)}",
    ]


def model_line(probe: ServerProbe, tag: str) -> str:
    """Return the model's digest and parameter size as one line.

    The tag is a name that can be re-pointed; the digest pins the weights a verdict was made on.
    The quantisation is on the settings line above, which reads it from the same server.
    """
    info = model_info(probe, tag)
    digest = str(info.get("digest", ""))[:12] or "?"
    return f"digest {digest}; parameters {info.get('parameter_size') or '?'}"


def profile_line(profile: RequestProfile) -> str:
    """Return the request profile as one line, so the record says what was asked."""
    rule = "compact JSON" if profile.compact_json else "the plain answer"
    return f"request profile: {rule}, temperature {profile.temperature:g}"


def window_note(tag: str, window: int) -> str | None:
    """Return the note that the app runs *tag* at a larger window, or ``None``.

    The check runs at one window; the app picks one per tier.  When the automatic rule gives a
    model more than the checked window on a nominal card, a verdict made here does not cover
    what a teacher on that tier gets.
    """
    spec = next((candidate for candidate in OLLAMA_CATALOG if candidate.tag == tag), None)
    if spec is None:
        return None
    for profile, card_gb in NOMINAL_CARD_GB.items():
        if card_gb <= 0:
            continue
        automatic = automatic_num_ctx(
            spec,
            card_gb,
            cap=PROOFREADING_NUM_CTX_CAP,
            full_speed_share=FULL_SPEED_SHARE,
        )
        if automatic > window:
            return (
                f"  NOTE: the app runs this model at {automatic} on the {profile} tier; "
                "check it there too"
            )
    return None


def run_report(
    rule: CheckRule, say: Say, progress: Progress
) -> Callable[[CheckRun, int, int], None]:
    """Return the per-run callback of the eighteen: the line of each run as it is judged."""

    def report(run: CheckRun, number: int, runs: int) -> None:
        suite = f" (run {number}/{runs})" if runs > 1 else ""
        say(f"{report_lines([run], rule)[0]}{suite}")
        progress.finish()

    return report


def smoke_run_report(rule: CheckRule, say: Say, progress: Progress) -> Callable[[CheckRun], None]:
    """Return the smoke check's per-run callback: gate 1's line, without a run number."""

    def report(run: CheckRun) -> None:
        say(report_lines([run], rule)[0])
        progress.finish()

    return report


def retry_report(say: Say, progress: Progress, temperature: float) -> Callable[[int], None]:
    """Return the callback that says the second round starts, and grows the progress total."""

    def report(failures: int) -> None:
        progress.grow(len(FIXTURES) * (RUNS_AT_TEMPERATURE if temperature > 0 else 1))
        say(f"  → second round ({failures} soft failures in {len(FIXTURES) * RUNS_AT_TEMPERATURE})")

    return report


def request_report(progress: Progress) -> Callable[[str, str, int, int], None]:
    """Return the per-request callback: name the request that starts, for the progress display."""

    def report(tag: str, fixture: str, run_number: int, attempt: int) -> None:
        label = f"{tag} · {fixture} · run {run_number}"
        if attempt > 1:
            label += f", try {attempt}"
        progress.start(label)

    return report


__all__ = [
    "Checked",
    "Session",
    "model_line",
    "model_lines",
    "profile_line",
    "request_report",
    "retry_report",
    "run_report",
    "smoke_run_report",
    "window_note",
]
