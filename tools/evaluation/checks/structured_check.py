"""Gate 1: does a model answer the app's text-first exchange reliably?

This is what decides ``OllamaModelSpec.structured_output`` in the catalog.  It asks the model the
app's own questions: the run is :class:`~teachers_teammate.infrastructure.proofreading.exchanges.
text_first.TextFirstExchange` — ① the corrected text, ② the explanation of every change, ③ the
unclear wording — on the app's ``OllamaPort`` with every request recorded
(``run/app_corrector.ExchangePort``).  No request is rebuilt here, so the check cannot drift from
the app: the prompt, the answers' shapes, the window check, the timeouts, the cut-off retry, the
text budget and what a failed step means are the app's.

Six fixtures cover what the exchange has to handle: plain English, plain German, plain French,
Markdown with formatting marks, one full page of dense German prose, and one invented German page
that is sent as the longest prefix of whole sentences the exchange's own budget allows.  The two
long ones are the ones that show a context window that is too small: German tokenises longest of
the three languages, so it is the worst case for the size the app sends.

A fixture is built from sentences, so the coverage verdict needs no hand-counted token positions:
:func:`text_of` joins them and records where each one lies.

One run is :func:`sent_for` (the text cut to the exchange's budget) and :func:`judge` (what the
exchange made of it).  ``judge`` is a pure function of the recorded requests, so an answer saved by
``--answers`` is judged by the same code as a live one: it replays them through the exchange.
The order is the documented one: too long, request failed, cut off, unusable, unchanged, an invalid
later step, then the rule's thresholds — including the coverage of a long fixture, which is what
:class:`~.check_rule.Verdict.PARTIAL` is for.  :class:`~.check_rule.CheckRule` turns the runs into a
decision, with a second round for a model that fails exactly two of its first eighteen runs.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence, Set
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from teachers_teammate.domain.context_budget import ContextBudget
from teachers_teammate.domain.correction_policy import cut_off_tries
from teachers_teammate.domain.formatted_text import TextFormat
from teachers_teammate.domain.proofreading.edit_agreement import count_explained
from teachers_teammate.domain.proofreading.sentences import Span
from teachers_teammate.domain.request_profile import RequestProfile
from teachers_teammate.domain.text import Text

from ..core.modes import Step
from ..metrics.offsets import char_spans_to_tokens
from ..metrics.quality import untouched_spans
from ..run.app_corrector import (
    ExchangePort,
    ScriptedPort,
    StepSent,
    exchange_budget,
    exchange_systems,
    run_exchange,
)
from .check_rule import CheckRule, CheckRun, Decision, FirstTry, Verdict
from .gate1_fixtures import FIXTURES, Fixture

if TYPE_CHECKING:
    from ..run.ports import ChatPort

RUNS_AT_TEMPERATURE = 3
"""How often each fixture runs at a temperature above 0: a check that passes once says little."""

LONG_DEADLINE_FACTOR = 2.5
"""How many times the short fixtures' deadline the two long ones get."""

BUDGET_FIXTURE = "page DE at budget"
"""The fixture whose margin says how close a model comes to the window."""

MARGIN_WARNING_SHARE = 0.10
"""Share of the window below which the margin report warns: the answer nearly did not fit."""


@dataclass(frozen=True)
class SentText:
    """The text of a fixture as it is sent, with the positions of its sentences."""

    text: str
    char_spans: tuple[Span, ...]
    """``[start, end)`` character offsets of every sentence, in text order."""
    errors: tuple[int, ...]
    """Indices of the sentences a proofreader must change."""
    late_errors: tuple[int, ...]
    """Indices of the error sentences that start in the last third of the text."""

    def token_spans(self) -> tuple[Span, ...]:
        """Return the token span of every sentence, the positions ``untouched_spans`` reads."""
        return char_spans_to_tokens(self.text, self.char_spans)


@dataclass(frozen=True)
class Sent:
    """One run of the check: the text that was sent and every request the exchange made."""

    fixture: str
    temperature: float
    sent_text: SentText
    language: str = ""
    """The language *name*, as the exchange is asked for it."""
    text_format: TextFormat = "plain"
    num_ctx: int = 0
    round: int = 1
    profile: RequestProfile = field(default_factory=RequestProfile)
    """How the model is asked: the exchange's steps and their settings."""
    steps: tuple[StepSent, ...] = ()
    """Every request of the run, in the order the exchange made it, with its answer."""
    too_long: bool = False

    @property
    def system(self) -> str:
        """Return the system text of step ①, so a check can see the prompt that went out."""
        return exchange_systems(self.profile)[0]

    @property
    def timed_out(self) -> bool:
        """Whether a request failed because no first token arrived in time."""
        return any(step.timed_out for step in self.steps)

    @property
    def seconds(self) -> float:
        """Return the wall-clock time of every request of the run."""
        return sum(step.seconds for step in self.steps)


def text_of(fixture: Fixture, max_chars: int | None = None) -> SentText:
    """Return the text of *fixture*, cut to the longest prefix of whole sentences that fits.

    Sentences are joined with one space and paragraphs with a blank line, so the text of a
    fixture is exactly what its sentences say.  With *max_chars* the text stops before the first
    sentence that would cross it: a prefix of whole sentences, with the paragraph breaks where
    they fall, because a sentence cut in the middle is not a text a teacher would send.

    Args:
        fixture: The fixture to build the text of.
        max_chars: The budget to fill, or ``None`` for the whole text.

    Returns:
        The text, the character span of every sentence in it, and the indices of the error
        sentences and of those that start in the last third of the text.
    """
    pieces: list[str] = []
    spans: list[Span] = []
    errors: list[int] = []
    length = 0
    for paragraph in fixture.paragraphs:
        for position, sentence in enumerate(paragraph):
            separator = "" if not pieces else ("\n\n" if position == 0 else " ")
            start = length + len(separator)
            end = start + len(sentence.text)
            if max_chars is not None and end > max_chars:
                return _sent_text("".join(pieces), spans, errors)
            pieces.append(separator + sentence.text)
            spans.append((start, end))
            if sentence.error:
                errors.append(len(spans) - 1)
            length = end
    return _sent_text("".join(pieces), spans, errors)


def _sent_text(text: str, spans: list[Span], errors: list[int]) -> SentText:
    """Return the built text with its spans and the error sentences of its last third."""
    late = tuple(index for index in errors if spans[index][0] >= len(text) * 2 / 3)
    return SentText(text=text, char_spans=tuple(spans), errors=tuple(errors), late_errors=late)


def step_one_request(
    language: str, text_format: TextFormat, text: str, variant: str = ""
) -> tuple[str, str]:
    """Return ``(system, user)`` of step ① of the proofreading exchange for *text*.

    The exchange asks for the corrected text with its own fixed system prompt, so a run of
    ``exchange`` or ``correct-only`` is screened with that request and not with text mode's.  The
    comparison sends plain text, so *text_format* is only there to match a text answer's
    request.

    Args:
        language: The language *name*, as the exchange is asked for it.
        text_format: The notation of the text (the exchange's step ① takes it as it comes).
        text: The text the message carries.
        variant: The step-① prompt variant a run asks with; empty: the standard prompt.
    """
    from teachers_teammate.domain.correction_policy import DEFAULT_LEVEL  # noqa: PLC0415
    from teachers_teammate.domain.correction_prompts import (  # noqa: PLC0415
        correct_system,
        correct_user,
    )

    del text_format
    return correct_system(variant), correct_user(text, language=language, level=DEFAULT_LEVEL)


def fixture_named(name: str) -> Fixture:
    """Return the fixture called *name*.

    Raises:
        KeyError: if the check has no fixture of that name, naming the ones it has.
    """
    for fixture in FIXTURES:
        if fixture.name == name:
            return fixture
    known = ", ".join(fixture.name for fixture in FIXTURES)
    raise KeyError(f"no fixture called {name!r}; the check has {known}")


def judge(sent: Sent) -> CheckRun:
    """Return the run *sent* produced, judged from the exchange's own answer.

    A pure function of the recorded requests: they are replayed through the exchange, so a saved
    answer is judged by the same code as a live one (``verify_model_catalog recheck``).  The order
    is the documented one: too long, request failed, cut off, unusable, unchanged, an invalid later
    step, then the rule's thresholds.  A first answer that was cut off and a second one that
    answered is :attr:`Verdict.CUT_OFF_ONCE` when the run is otherwise usable.

    Args:
        sent: The text that was sent and the requests the exchange made, with their answers.
    """
    corrections = [step for step in sent.steps if step.step == Step.CORRECT]
    widest = max(sent.steps, key=_prompt_tokens, default=None)
    run = CheckRun(
        fixture=sent.fixture,
        temperature=sent.temperature,
        verdict=Verdict.OK,
        done_reason=corrections[-1].done_reason if corrections else "",
        prompt_eval_count=widest.prompt_tokens or 0 if widest is not None else 0,
        eval_count=widest.answer_tokens or 0 if widest is not None else 0,
        seconds=sent.seconds,
        num_ctx=sent.num_ctx,
        round=sent.round,
        first_try=_first_try(corrections),
        timed_out=sent.timed_out,
        deadline_hit=any(step.deadline_hit for step in sent.steps),
    )
    if sent.too_long:
        return replace(run, verdict=Verdict.REQUEST_TOO_LONG)
    if not corrections or corrections[-1].failure == "transport":
        return replace(run, verdict=Verdict.REQUEST_FAILED)
    if corrections[-1].failure == "truncated":
        return replace(run, verdict=Verdict.TRUNCATED)
    outcome = _replay(sent)
    if outcome.failed:
        # Step ① answered twice with something that is not the text: a remark around it, or much
        # more of it.  The app stores nothing for such a file, and the model wrote no review.
        return replace(run, verdict=Verdict.INVALID)
    source_plain = Text.parse(sent.sent_text.text, sent.text_format).plain
    corrected_plain = Text.parse(outcome.text, sent.text_format).plain
    if corrected_plain == source_plain:
        return replace(run, verdict=Verdict.UNCHANGED)
    if _invalid_later_step(sent.steps):
        return replace(run, verdict=Verdict.INVALID)
    explained = count_explained(source_plain, corrected_plain, outcome.review)
    covered, late_covered = _coverage(sent.sent_text, source_plain, corrected_plain)
    return replace(
        run,
        # The exchange asks ① again after a cut-off answer, and after a framing problem too: only
        # the cut-off is the soft "it answered on the second try" the rule knows.
        verdict=(
            Verdict.CUT_OFF_ONCE
            if len(corrections) > 1 and corrections[0].failure == "truncated"
            else Verdict.OK
        ),
        explained=explained.explained,
        needed=explained.needed,
        orphans=explained.orphans,
        covered=covered,
        cover_of=len(sent.sent_text.errors),
        late_covered=late_covered,
        late_of=len(sent.sent_text.late_errors),
    )


def _replay(sent: Sent):
    """Return what the exchange made of *sent*, from the answers it recorded, sending nothing."""
    port = ScriptedPort(sent.steps, window=ContextBudget(sent.num_ctx))
    return run_exchange(
        sent.sent_text.text,
        language=sent.language,
        text_format=sent.text_format,
        profile=sent.profile,
        port=port,
        cut_off_tries=cut_off_tries(online=False, temperature=sent.temperature),
    )


def _prompt_tokens(step: StepSent) -> int:
    """Return the tokens of a request, so the widest one can be found."""
    return step.prompt_tokens or 0


def _first_try(corrections: Sequence[StepSent]) -> FirstTry | None:
    """Return what the first answer of step ① cost, when a second one had to answer after it."""
    if len(corrections) < 2 or corrections[0].failure != "truncated":
        return None
    first = corrections[0]
    return FirstTry(
        prompt_eval_count=first.prompt_tokens or 0,
        eval_count=first.answer_tokens or 0,
        seconds=first.seconds,
    )


def _invalid_later_step(steps: Sequence[StepSent]) -> bool:
    """Whether a step after ① answered nothing usable: an invalid answer, or no answer at all."""
    later = [step for step in steps if step.step != Step.CORRECT]
    return any(step.valid is False or step.failure == "transport" for step in later)


def _coverage(sent_text: SentText, source_plain: str, corrected_plain: str) -> tuple[int, int]:
    """Return how many error sentences, and how many of the late ones, the answer touched.

    An error sentence counts as covered when the word diff to the corrected text does not leave
    it alone.  A short fixture has no error flags, so both figures are 0 and the rule has no
    coverage verdict for it.
    """
    if not sent_text.errors:
        return 0, 0
    untouched = untouched_spans(source_plain, corrected_plain, sent_text.token_spans())
    covered = sum(1 for index in sent_text.errors if not untouched[index])
    late = sum(1 for index in sent_text.late_errors if not untouched[index])
    return covered, late


def seed_settings(port: ChatPort, tag: str) -> str:
    """Return the sampling settings *tag* ships with, as one line for the report.

    ``temperature`` and ``num_ctx`` are left out: the app overrides both on every request.
    """
    import json  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    client = getattr(port, "client", None)
    url = getattr(client, "base_url", None) or "http://127.0.0.1:11434"
    request = urllib.request.Request(
        f"{str(url).rstrip('/')}/api/show",
        data=json.dumps({"model": tag}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            info = json.load(response)
    except Exception as exc:  # noqa: BLE001  # the line is advisory; the check reports the rest
        return f"settings unknown ({exc})"
    shipped = [
        " ".join(line.split())
        for line in (info.get("parameters") or "").splitlines()
        if line.split()[:1] not in (["temperature"], ["num_ctx"], ["stop"])
    ]
    quant = (info.get("details") or {}).get("quantization_level", "?")
    return f"quantisation {quant}; own settings: {'; '.join(shipped) or 'none'}"


def sent_for(
    fixture: Fixture,
    *,
    num_ctx: int,
    temperature: float,
    round_number: int = 1,
    budget: int | None = None,
    profile: RequestProfile | None = None,
) -> Sent:
    """Return the text the check sends for *fixture* at *num_ctx*, before sending it.

    The text is cut to the exchange's own budget, so the gate and the app cannot disagree about
    what one request carries.  A fixture that is not cut to the budget and is longer than it is
    marked too long instead of being sent: CI keeps the shipped fixtures within the budget, so this
    only happens when a prompt grew between CI and the run.

    Args:
        fixture: The fixture to send.
        num_ctx: The context window the exchange is asked at.
        temperature: The temperature the run is asked at.
        round_number: 1 for the first round, 2 for the second one.
        budget: The characters one request carries, when the caller already knows it.
        profile: How the model is asked; the default for a model the catalog does not know.
    """
    chosen = RequestProfile() if profile is None else profile
    if budget is None:
        budget = exchange_budget(fixture.language, fixture.text_format, chosen, num_ctx=num_ctx)
    sent_text = text_of(fixture, budget if fixture.fill_budget else None)
    return Sent(
        fixture=fixture.name,
        temperature=temperature,
        sent_text=sent_text,
        language=fixture.language,
        text_format=fixture.text_format,
        num_ctx=num_ctx,
        round=round_number,
        profile=chosen,
        too_long=len(sent_text.text) > budget,
    )


class StructuredOutputCheck:
    """Run the app's text-first exchange against every fixture and decide the catalog verdict."""

    def __init__(
        self,
        chat: ChatPort,
        rule: CheckRule | None = None,
        timeout: float = 300.0,
        compact_json: str = "catalog",
        deadline: float | None = None,
    ):
        self._chat = chat
        self._rule = rule or CheckRule()
        self._timeout = timeout
        self._compact_json = compact_json
        self._deadline = deadline
        self._budgets: dict[tuple[str, TextFormat, int], int] = {}

    def profile_of(self, tag: str, temperature: float) -> RequestProfile:
        """Return the request profile *tag* is checked with, as the app would ask it."""
        from ..run import defaults  # noqa: PLC0415

        return defaults.request_profile_for(
            tag, compact_json=self._compact_json, temperature=temperature
        )

    @property
    def rule(self) -> CheckRule:
        """Return the rule a model has to pass."""
        return self._rule

    @property
    def window(self) -> int:
        """Return the context window the check sends at."""
        return window_of(self._chat)

    @property
    def compact_json(self) -> str:
        """Return the ``--compact-json`` choice the check asks with."""
        return self._compact_json

    def deadline_of(self, fixture: Fixture) -> float | None:
        """Return the seconds a whole answer to *fixture* may take, or ``None`` for no limit.

        The long fixtures get :data:`LONG_DEADLINE_FACTOR` times the short ones': the slowest
        valid full page recorded took 372 s (EuroLLM 9B), the slowest short one 62 s.
        """
        if self._deadline is None:
            return None
        return self._deadline * (LONG_DEADLINE_FACTOR if fixture.long else 1.0)

    @property
    def timeout(self) -> float:
        """Return the seconds a request may wait for its first token."""
        return self._timeout

    def run(
        self,
        tag: str,
        temperature: float,
        on_run=None,
        on_retry=None,
        on_sent=None,
        on_request=None,
        previous: Sequence[CheckRun] = (),
        done: Set[tuple[str, int, int]] = frozenset(),
    ) -> list[CheckRun]:
        """Send every fixture to *tag* and return what each request produced.

        A model with exactly two soft failures in the first round is run a second time, at a
        temperature above 0 only: at temperature 0 a repeat would be the same answer again.
        *on_retry* is told how many soft failures asked for it, so the command line can say so,
        *on_sent* receives every request with its run, so the answers can be saved, and
        *on_request* is told ``(tag, fixture, run_number, attempt)`` before each request is sent,
        so a progress display can name the one that is running.

        *previous* are the runs an earlier invocation already made — the smoke check's, or those
        of a run that was interrupted — judged by the same rule: they count towards the decision
        and are not sent again.  *done* names them as ``(fixture, round, run)``, which is what
        the answers file holds, so a continued run sends only what is missing.

        Args:
            tag: The model to ask.
            temperature: The temperature to ask it at.
            on_run: Called with every new run, its number and how many runs the fixture has.
            on_retry: Called with the number of soft failures that asked for a second round.
            on_sent: Called with every request, its judged run and its run number.
            on_request: Called before each request with ``(tag, fixture, run, attempt)``.
            previous: The runs an earlier invocation made, already judged.
            done: The ``(fixture, round, run)`` keys of *previous*, which are not sent again.
        """
        per_fixture = RUNS_AT_TEMPERATURE if temperature > 0 else 1
        results = self._round(tag, temperature, per_fixture, 1, on_run, on_sent, on_request, done)
        known = list(previous) + results
        if self._rule.decision(known, rounds=1, can_retry=temperature > 0) is Decision.MORE_RUNS:
            if on_retry is not None:
                on_retry(sum(1 for run in known if self._rule.verdict(run) is not Verdict.OK))
            results += self._round(
                tag, temperature, per_fixture, 2, on_run, on_sent, on_request, done
            )
        return results

    def _round(
        self,
        tag: str,
        temperature: float,
        per_fixture: int,
        number: int,
        on_run,
        on_sent=None,
        on_request=None,
        done: Set[tuple[str, int, int]] = frozenset(),
    ) -> list[CheckRun]:
        """Send every fixture *per_fixture* times and return the runs of round *number*.

        A run named by *done* was made by an earlier invocation and is skipped.
        """
        results: list[CheckRun] = []
        for fixture in FIXTURES:
            for run_number in range(1, per_fixture + 1):
                if (fixture.name, number, run_number) in done:
                    continue
                attempts = self.send(
                    tag,
                    fixture,
                    temperature,
                    round_number=number,
                    run_number=run_number,
                    on_request=on_request,
                )
                run = judge(attempts[-1])
                results.append(run)
                if on_sent is not None:
                    for attempt in attempts:
                        on_sent(attempt, judge(attempt), run_number)
                if on_run is not None:
                    on_run(run, run_number, per_fixture)
        return results

    def _budget(self, fixture: Fixture, profile: RequestProfile) -> int:
        """Return the characters one request of the exchange carries for *fixture*, once."""
        key = (fixture.language, fixture.text_format, self.window)
        if key not in self._budgets:
            self._budgets[key] = exchange_budget(
                fixture.language, fixture.text_format, profile, num_ctx=self.window
            )
        return self._budgets[key]

    def decision(self, runs: list[CheckRun]) -> Decision:
        """Return the decision for *runs*, which carry the round they belong to.

        A second round is never asked for here: :meth:`run` has already run it when it was
        possible, so a set of runs that would ask for one is a fail.
        """
        rounds = max((run.round for run in runs), default=1)
        return self._rule.decision(runs, rounds=rounds, can_retry=False)

    def passes(self, runs: list[CheckRun]) -> bool:
        """Return whether *runs* pass the rule."""
        return self.decision(runs) is Decision.PASS

    def send(
        self,
        tag: str,
        fixture: Fixture,
        temperature: float,
        *,
        round_number: int = 1,
        run_number: int = 1,
        on_request=None,
        timeout: float | None = None,
    ) -> list[Sent]:
        """Run the exchange over *fixture* and return the one run it made, unjudged.

        The list holds one run: what step ① of the exchange does with a cut-off answer — ask once
        more, at a temperature above 0 — is the exchange's own rule, so the check measures the
        request a teacher's run sends instead of a copy of it.  *on_request* is told before the run
        starts, so a progress display can name it.  *timeout* replaces the check's own wait for the
        first token, which the smoke check uses to give a cold model time to load.

        One run of the check, which is what the smoke check sends too: it asks the same fixture the
        same way, so its answers are gate 1's answers.
        """
        profile = self.profile_of(tag, temperature)
        sent = sent_for(
            fixture,
            num_ctx=self.window,
            temperature=temperature,
            round_number=round_number,
            budget=self._budget(fixture, profile),
            profile=profile,
        )
        if sent.too_long:
            # CI keeps the shipped fixtures within the budget; this stays for a prompt that grew
            # between CI and the run.
            return [sent]
        if on_request is not None:
            on_request(tag, fixture.name, run_number, 1)
        port = ExchangePort(
            self._chat,
            tag,
            num_ctx=self.window,
            timeout=self._timeout if timeout is None else timeout,
            deadline=self.deadline_of(fixture),
        )
        run_exchange(
            sent.sent_text.text,
            language=sent.language,
            text_format=sent.text_format,
            profile=profile,
            port=port,
            cut_off_tries=cut_off_tries(online=False, temperature=temperature),
        )
        return [replace(sent, steps=port.sent)]


def window_of(chat: ChatPort) -> int:
    """Return the context window *chat* sends at (the app's default when it does not say)."""
    from teachers_teammate.domain.context_budget import BASE_NUM_CTX  # noqa: PLC0415

    return int(getattr(chat, "num_ctx", BASE_NUM_CTX))


def report_lines(runs: Iterator[CheckRun] | list[CheckRun], rule: CheckRule) -> list[str]:
    """Return the per-run report lines of *runs*, judged by *rule*.

    A run whose first answer was cut off and whose second one answered shows the second try's
    numbers and, after the verdict, what the first try cost: the runaway is the reason the run
    took minutes, and it would otherwise not be in the record at all.
    """
    lines: list[str] = []
    for run in runs:
        verdict = rule.verdict(run)
        line = f"  {run.fixture:<18} {run.settings_line()}  [{verdict.value or 'OK'}]"
        if run.first_try is not None:
            line += f" ({run.first_try.line()})"
        lines.append(line)
    return lines


def margin_lines(runs: list[CheckRun]) -> list[str]:
    """Return the per-model margin lines: the smallest margin on the budget fixture.

    The margin is what the window had left after the request and the answer.  It is not a
    verdict: it says how close a model came to the limit, which is what a model that passes
    today may fail on tomorrow.  Below a tenth of the window the line warns.
    """
    margins = [
        run.margin
        for run in runs
        if run.fixture == BUDGET_FIXTURE and run.prompt_eval_count and run.eval_count
    ]
    if not margins:
        return []
    smallest = min(margins)
    window = max(run.num_ctx for run in runs)
    lines = [f"  smallest margin on {BUDGET_FIXTURE}: {smallest:,} tokens"]
    if smallest < window * MARGIN_WARNING_SHARE:
        lines.append(
            f"  WARNING: less than {MARGIN_WARNING_SHARE * 100:.0f} % of the window left"
            f" ({smallest:,} of {window:,})"
        )
    return lines
