"""Tests of gate 1: the fixtures, the size, the requests the exchange sends and the judging.

Everything here runs offline: the server is a scripted client behind the app's own connection, so
what is checked is the check's own logic and the app's own exchange, not a model.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import json
import re
from typing import cast

import pytest

from teachers_teammate.domain.formatted_text import TextFormat
from teachers_teammate.domain.proofreading.sentences import Span
from teachers_teammate.domain.proofreading.word_diff import tokenize
from teachers_teammate.domain.request_profile import RequestProfile
from teachers_teammate.exceptions import (
    OCRDeadlineError,
    OCRTimeoutError,
    OllamaUnreachableError,
)
from teachers_teammate.infrastructure.ollama_client import OllamaClient
from teachers_teammate.infrastructure.ollama_request import ChatStats
from teachers_teammate.messages import answer_abandoned, detail, no_first_token, unreachable

from tools.evaluation.checks.check_rule import CheckRun, Verdict
from tools.evaluation.checks.gate1_fixtures import FIXTURES, Fixture
from tools.evaluation.checks.structured_check import (
    BUDGET_FIXTURE,
    StructuredOutputCheck,
    fixture_named,
    judge,
    margin_lines,
    report_lines,
    text_of,
)
from tools.evaluation.core.modes import ALL_STEPS, Exchange
from teachers_teammate.tool_composition import tool_engines
from tools.evaluation.run.app_corrector import ENGINE_EXCHANGES
from tests.tools._scripted_ports import ports_over
from tools.evaluation.run.app_corrector import (
    exchange_budget,
    exchange_systems,
    proofreader_factory,
    run_exchange,
)
from tools.evaluation.run.ports import ServerUnavailableError
from tools.evaluation.run.recording import RecordedPort, Recorder

Answer = Callable[[str, dict | None], "str | tuple[str, ChatStats]"]
"""What a model answers: the user message of the request and the shape it asks for, if any.

A plain string is a complete answer; a tuple is the answer text together with the statistics the
server reported for it, which is how an answer the window cut off arrives (``done_reason`` of
``"length"``) without an exception.
"""


def _stats(done_reason: str = "stop") -> ChatStats:
    """Return what a server reports for a finished answer: 100 tokens in, 100 out."""
    return ChatStats(done_reason=done_reason, prompt_eval_count=100, eval_count=100)


def _cut_off(text: str) -> tuple[str, ChatStats]:
    """Return *text* as a server reports an answer the window cut off: ``done_reason="length"``."""
    return text, _stats("length")


def _answered(answer: str | tuple[str, ChatStats]) -> tuple[str, ChatStats]:
    """Return *answer* as the text of a request and the statistics that came with it."""
    return answer if isinstance(answer, tuple) else (answer, _stats())


def _text_of(prompt: str) -> str:
    """Return the text a step ① or ③ message carries, after the framing the exchange writes."""
    return prompt.split("Text:\n\n", 1)[1]


def _corrected(text: str) -> str:
    """Return *text* with every sentence's final stop turned into an exclamation mark.

    The exchange derives its edits from the difference between the text it sent and the text it
    read back, so this is one edit per sentence: enough for the steps after ① to be asked, and
    enough for every error sentence of a long fixture to count as covered.
    """
    return re.sub(r"[.!?](?=\s|$)", "!", text)


def _changed_at(text: str, spans: Sequence[Span], indices: set[int]) -> str:
    """Return *text* with the sentences at *indices* ended by an exclamation mark."""
    pieces: list[str] = []
    previous = 0
    for index, (start, end) in enumerate(spans):
        pieces.append(text[previous:start])
        pieces.append(text[start : end - 1] + "!" if index in indices else text[start:end])
        previous = end
    pieces.append(text[previous:])
    return "".join(pieces)


def _explained(schema: dict) -> str:
    """Return an explanation for every edit number the step-② request pinned.

    The ids are read off the schema the request carries, because step ② pins them: the answer
    cannot name an edit the batch did not ask about.  A note shape used twice is written as a
    reference into the schema's definitions, and a single id as ``const`` rather than ``enum``.
    """
    note = (schema.get("properties") or {}).get("edits", {}).get("items") or {}
    reference = str(note.get("$ref") or "")
    if reference:
        note = (schema.get("$defs") or {}).get(reference.rsplit("/", 1)[-1]) or {}
    pinned = (note.get("properties") or {}).get("id") or {}
    numbers = pinned.get("enum") or ([pinned["const"]] if "const" in pinned else [])
    return json.dumps(
        {
            "edits": [
                {"id": number, "category": "spelling", "explanation": "Ein Wort war falsch."}
                for number in numbers
            ]
        },
        ensure_ascii=False,
    )


class _ProofreadingAnswers:
    """A model that proofreads what it is sent, in the shapes the exchange asks for.

    Step ① answers the text with every sentence's stop changed, so the run has edits to explain;
    step ② explains every edit number the request pinned; step ③ finds nothing unclear.  It
    answers by the shape of the request, so the same model answers the gate's chat port and the
    app's client, which is what lets the two sides be compared on the same answers.
    """

    def __call__(self, prompt: str, schema: dict | None) -> str:
        """Answer one request of the exchange."""
        if schema is None:
            return _corrected(_text_of(prompt))
        if "edits" in (schema.get("properties") or {}):
            return _explained(schema)
        return json.dumps({"unclear": []})


def _runaway(_prompt: str, _schema: dict | None) -> str:
    """Fail a request as the check's deadline does for a model that will not stop writing."""
    raise OCRDeadlineError(answer_abandoned(240.0))


@dataclass(frozen=True)
class _Asked:
    """One request as the port or the client received it: what a run really puts on the wire."""

    model: str
    system: str
    prompt: str
    options: dict | None = None
    format: dict | None = None
    think: bool | str = False


def _asked(
    model: str,
    system: str,
    prompt: str,
    options: dict | None,
    format: dict | str | None,
    think: bool | str,
) -> _Asked:
    """Return the request as it went out; only a schema is a format this test compares."""
    return _Asked(model, system, prompt, options, cast("dict | None", format), think)


def _request_of(asked: _Asked) -> tuple[str, str, dict | None, dict | None, bool | str]:
    """Return the request side of *asked*, which must be equal wherever the run is measured."""
    return (asked.system, asked.prompt, asked.options, asked.format, asked.think)


class _ScriptedChat:
    """A chat port that answers from a function instead of a server and keeps every request."""

    def __init__(self, answer: Answer, *, num_ctx: int = 8192) -> None:
        self._answer = answer
        self.num_ctx = num_ctx
        self.asked: list[_Asked] = []
        self.timeouts: list[float] = []

    def chat_with_stats(
        self,
        model: str,
        prompt: str,
        *,
        system: str = "",
        options: dict | None = None,
        think: bool | str = False,
        timeout: float = 120.0,
        format: dict | str | None = None,
        total_timeout: float | None = None,
    ) -> tuple[str, ChatStats]:
        """Return the scripted answer of the request, recording what it asked."""
        del total_timeout  # the check's own deadline, which the app does not have
        self.timeouts.append(timeout)
        self.asked.append(_asked(model, system, prompt, options, format, think))
        return _answered(self._answer(prompt, cast("dict | None", format)))


def _check(chat: _ScriptedChat, **kwargs) -> StructuredOutputCheck:
    """Return gate 1's check over the scripted chat, as the command line builds it."""
    ports = ports_over(chat, window=chat.num_ctx, timeout=kwargs.get("timeout", 300.0))
    return StructuredOutputCheck(ports, window=chat.num_ctx, **kwargs)


def _as_client(stand_in: _RecordingClient) -> OllamaClient:
    """Return the stand-in as the client the engines are typed against: it only chats."""
    return cast(OllamaClient, stand_in)


def _corrector(
    client: OllamaClient,
    *,
    exchange: Exchange,
    steps: tuple,
    profile,
    num_ctx: int,
    timeout: float = 5.0,
    model: str = "m",
    temperature: float = 0.2,
):
    """Return the tools' corrector for one setup, sending through *client*."""
    return proofreader_factory(
        tool_engines(
            "http://capture.invalid",
            exchanges=ENGINE_EXCHANGES,
            client=client,
            timeout=timeout,
            window=num_ctx,
        ),
        exchange=exchange,
        steps=steps,
        profile=profile,
        num_ctx=num_ctx,
    )(model, temperature)


class _RecordingClient:
    """An Ollama client that answers the request and keeps what the app would have sent."""

    def __init__(self, answer: Answer) -> None:
        self._answer = answer
        self.asked: list[_Asked] = []
        self.timeouts: list[float] = []

    def chat_with_stats(  # noqa: PLR0913  # the client's own keyword shape
        self,
        model: str,
        prompt: str,
        *,
        images: list[str] | None = None,
        options: dict | None = None,
        think: bool | str | None = False,
        timeout: float = 120.0,
        format: dict | str | None = None,
        system: str = "",
        total_timeout: float | None = None,
    ) -> tuple[str, ChatStats]:
        """Record the request and return the scripted answer to it."""
        del images, total_timeout  # the app sends no images and sets no deadline here
        self.timeouts.append(timeout)
        asked_think = False if think is None else think
        self.asked.append(_asked(model, system, prompt, options, format, asked_think))
        return _answered(self._answer(prompt, cast("dict | None", format)))


def test_a_runaway_request_is_truncated_and_not_judged() -> None:
    """
    Given  a model whose answers are still being written when the deadline abandons the request
    When   the check judges the runs
    Then   the verdict is TRUNCATED — neither an unusable answer nor a failed server — with the
           counts left empty, because a cut-off answer is never replayed as a correction
    """
    runs = _check(_ScriptedChat(_runaway)).run("m", 0.0)

    assert {run.verdict for run in runs} == {Verdict.TRUNCATED}
    assert all((run.explained, run.needed) == (0, 0) for run in runs)
    assert all(run.deadline_hit and not run.timed_out for run in runs)


def test_a_server_reported_cut_off_is_truncated() -> None:
    """
    Given  a model whose step ① answer the window cut off, as a server reports it: the beginning
           of an answer and ``done_reason="length"``, with no exception and no deadline
    When   the check sends the fixture at temperature 0, where the exchange does not ask again,
           and the run is judged
    Then   the verdict is TRUNCATED, with the server's counts of the cut-off request in the record
           and no answer, which is what the app's own port makes of it
    """
    answers = _ProofreadingAnswers()
    chat = _ScriptedChat(lambda prompt, schema: _cut_off(answers(prompt, schema)))

    sent = _check(chat).send("m", fixture_named("plain DE"), 0.0)[0]

    run = judge(sent)

    assert run.verdict is Verdict.TRUNCATED
    assert run.done_reason == "length"
    assert not run.deadline_hit
    assert (run.prompt_eval_count, run.eval_count) == (100, 100)
    assert (run.explained, run.needed) == (0, 0)
    assert [step.failure for step in sent.steps] == ["truncated"]
    assert sent.steps[0].raw == ""


def test_a_server_reported_cut_off_that_a_second_try_answers_is_cut_off_once() -> None:
    """
    Given  a model whose first step ① answer the window cut off and whose second try answers
    When   the check runs above temperature 0, where the exchange asks once more
    Then   the run is CUT_OFF_ONCE, the soft failure the rule knows, with the first try's tokens
           in the record and the check passing on it
    """
    answers = _ProofreadingAnswers()
    asked = {"count": 0}

    def cut_off_once(prompt: str, schema: dict | None) -> str | tuple[str, ChatStats]:
        """Cut the first request of the run off at the window and answer every later one."""
        asked["count"] += 1
        answered = answers(prompt, schema)
        return _cut_off(answered) if asked["count"] == 1 else answered

    check = _check(_ScriptedChat(cut_off_once))

    runs = check.run("m", 0.2)

    soft = [run for run in runs if run.verdict is Verdict.CUT_OFF_ONCE]
    assert len(soft) == 1
    assert soft[0].first_try is not None
    assert (soft[0].first_try.prompt_eval_count, soft[0].first_try.eval_count) == (100, 100)
    assert soft[0].first_try.seconds > 0
    assert check.passes(runs)


def test_a_second_try_after_a_framing_problem_is_ok() -> None:
    """
    Given  a model that wraps its first step ① answer in a lead-in line and answers the text
           alone when it is asked again
    When   the check judges the run, at temperature 0 — the retry after a framing problem is not
           the cut-off retry the temperature bounds
    Then   the verdict is OK and no first try is recorded, because that second try is not a run
           the window caught
    """
    answers = _ProofreadingAnswers()
    asked = {"text": 0}

    def framed(prompt: str, schema: dict | None) -> str:
        """Write a lead-in before the text once, then answer the text alone."""
        answered = answers(prompt, schema)
        if schema is not None:
            return answered
        asked["text"] += 1
        return f"Here is the corrected text:\n\n{answered}" if asked["text"] % 2 else answered

    runs = _check(_ScriptedChat(framed)).run("m", 0.0)

    assert asked["text"] == 2 * len(FIXTURES)
    assert {run.verdict for run in runs} == {Verdict.OK}
    assert all(run.first_try is None for run in runs)


def test_a_request_without_a_first_token_is_a_failed_request() -> None:
    """
    Given  a model that never sends a first token
    When   the check judges the runs
    Then   the verdict is REQUEST_FAILED and the run is marked as timed out, which is what tells a
           model too large for the card from one that answered badly
    """

    def timed_out(_prompt: str, _schema: dict | None) -> str:
        """Fail a request as a model that is still loading does."""
        raise OCRTimeoutError(no_first_token(120.0))

    runs = _check(_ScriptedChat(timed_out)).run("m", 0.0)

    assert {run.verdict for run in runs} == {Verdict.REQUEST_FAILED}
    assert all(run.timed_out and not run.deadline_hit for run in runs)


def test_a_first_answer_cut_off_once_is_soft_and_always_cut_off_is_hard() -> None:
    """
    Given  a model whose first answer the deadline abandons once and whose second try answers,
           and a model that is abandoned every time
    When   the check runs above temperature 0, where the exchange asks once more
    Then   the first spends one soft failure on it and still passes the rule, and the second is
           TRUNCATED in every run, which fails hard
    """
    answers = _ProofreadingAnswers()
    calls = {"asked": 0}

    def once(prompt: str, schema: dict | None) -> str:
        """Be abandoned by the deadline on the first request of the run and answer after that."""
        calls["asked"] += 1
        return _runaway(prompt, schema) if calls["asked"] == 1 else answers(prompt, schema)

    retried = _check(_ScriptedChat(once))

    runs = retried.run("m", 0.2)

    assert [run.verdict for run in runs].count(Verdict.CUT_OFF_ONCE) == 1
    assert retried.passes(runs)

    always = _check(_ScriptedChat(_runaway))

    cut_off = always.run("m", 0.2)

    assert {run.verdict for run in cut_off} == {Verdict.TRUNCATED}
    assert not always.passes(cut_off)


@pytest.mark.parametrize("temperature", [0.0, 0.2])
def test_the_check_runs_every_fixture(temperature: float) -> None:
    """
    Given  a scripted model and a temperature
    When   the check runs
    Then   every fixture was sent, once at temperature 0 and three times above it, and every run
           went over the wire instead of through a request the check built itself
    """
    chat = _ScriptedChat(_ProofreadingAnswers())

    runs = _check(chat).run("m", temperature)

    assert len(runs) == len(FIXTURES) * (3 if temperature > 0 else 1)
    assert {run.fixture for run in runs} == {fixture.name for fixture in FIXTURES}
    assert chat.asked


def test_a_model_with_two_soft_failures_gets_a_second_round() -> None:
    """
    Given  a model that leaves the first two runs of one fixture unchanged and answers every
           other run validly
    When   the check runs at a temperature above 0
    Then   it runs a second round of every fixture and passes, with the runs of both rounds
           marked by their round number
    """
    answers = _ProofreadingAnswers()
    unchanged = _text_of_fixture("plain EN")
    asked = {"plain EN": 0}

    def answer(prompt: str, schema: dict | None) -> str:
        """Change nothing in the first two runs of one fixture; correct every other run."""
        if schema is None and _text_of(prompt) == unchanged:
            asked["plain EN"] += 1
            if asked["plain EN"] <= 2:
                return unchanged
        return answers(prompt, schema)

    chat = _ScriptedChat(answer)
    check = _check(chat)

    runs = check.run("m", 0.2)

    assert len(runs) == 2 * len(FIXTURES) * 3
    assert {run.round for run in runs} == {1, 2}
    assert sum(1 for run in runs if run.round == 1 and run.verdict is Verdict.UNCHANGED) == 2
    assert check.passes(runs)


OLD_FULL_PAGE_DE = """Am letzten Wochenende ich bin mit meine Klasse auf ein Ausflug in die Berge gefahren. Wir haben uns um sieben Uhr am Bahnhof getroffen und der Lehrer hat die Fahrkarten für alle gekauft. Weil wir haben lange warten müssen, war der Zug schon voll und wir mussten stehen. Nach zwei Stunden wir sind endlich angekommen und die Sonne hat geschienen, obwohl der Wetterbericht hatte Regen angesagt.

Zuerst sind wir ein steilen Weg hinauf gegangen, wo man aufpassen muss, weil die Steine locker liegen. Meine Freundin ist hingefallen und hat sich das Knie verletzt, aber sie hat gesagt, das tut nicht so weh. Auf dem Gipfel war es windig und wir haben unsere Jacken angezogen. Von oben wir konnten das ganze Tal sehen und die kleinen Häuser sahen wie Spielzeug aus. Ein Mitschüler hat ein Fernrohr mitgebracht und wir haben die Vögel beobachtet.

Zum Mittagessen wir hatten Brote und Äpfel dabei, aber die Butter war in der Sonne weich geworden. Danach haben wir ein Spiel gespielt, bei dem man sich die Namen merken muss. Es hat viel Spass gemacht und alle haben gelacht. Der Lehrer hat gesagt, dass wir leise sein sollen, damit die anderen Wanderer nicht gestört werden.

Auf dem Rückweg hat es angefangen zu regnen und wir sind schnell gelaufen. Weil der Weg nass war, ist eine Mädchen ausgerutscht, aber es ist nichts passiert. Im Zug haben wir müde aus dem Fenster geschaut und manche sind eingeschlafen. Als wir zu Hause angekommen sind, hat meine Mutter gefragt, wie es war, und ich habe gesagt, es war ein sehr schöner Tag. Am nächsten Tag ich hatte Muskelkater, aber das war es wert.

In der Schule haben wir danach über den Ausflug gesprochen und jeder hat einen kleinen Text darüber geschrieben. Mir hat am besten gefallen, wie wir zusammen den steilen Weg geschafft haben, weil keiner aufgegeben hat. Nächstes Jahr ich möchte wieder mitkommen, vielleicht sogar im Winter, wenn Schnee liegt. Der Lehrer hat gesagt, dass er uns dann früher Bescheid gibt, damit alle planen können.
"""

OLD_SHORT_TEXTS = {
    "plain EN": "Yesterday she have gone to the cinema with his friend. "
    "It was very nice because they was there for the first time.",
    "plain DE": "Gestern hat sie ins Kino gegangen mit sein Freundin. "
    "Es war sehr schön weil sie war dort zum ersten Mal.",
    "plain FR": "Hier elle a aller au cinéma avec son ami. "
    "C'était très bien parce que ils était là pour la première fois.",
    "Markdown": "Dear **diary**, my ~~backpack~~ passport and me went to school.\n\n"
    "- it was *very* nice\n- we have see a film",
}


def _text_of_fixture(name: str) -> str:
    """Return the text the check sends for the fixture called *name*, whole."""
    return text_of(fixture_named(name)).text


def _budget(fixture: Fixture, num_ctx: int) -> int:
    """Return the characters one request of the exchange carries for *fixture* at *num_ctx*."""
    return exchange_budget(fixture.language, fixture.text_format, RequestProfile(), num_ctx=num_ctx)


def test_the_full_page_text_is_unchanged() -> None:
    """
    Given  the full page as it was written before the fixtures became sentences
    When   the fixture's text is built
    Then   it is that text, byte for byte (the literal's closing newline is formatting, not
           text: a text does not end with a line break)
    """
    assert text_of(fixture_named("full page DE")).text == OLD_FULL_PAGE_DE.rstrip("\n")


def test_the_short_fixtures_are_unchanged() -> None:
    """
    Given  the four short fixtures as they were written before the change
    When   their texts are built
    Then   they are those texts, byte for byte
    """
    for name, text in OLD_SHORT_TEXTS.items():
        assert text_of(fixture_named(name)).text == text


@pytest.mark.parametrize("max_chars", [None, 8192, 16384])
def test_sentence_spans_tile_the_text(max_chars: int | None) -> None:
    """
    Given  every fixture, whole and cut to a budget
    When   its sentence spans are read
    Then   they are in order, do not overlap, and cover every non-whitespace token
    """
    for fixture in FIXTURES:
        sent = text_of(fixture, max_chars)
        spans = sent.token_spans()
        assert len(spans) == len(sent.char_spans)
        previous = 0
        for start, end in spans:
            assert start >= previous
            assert end >= start
            previous = end
        tokens = tokenize(sent.text)
        covered = [token for start, end in spans for token in tokens[start:end] if token.strip()]
        assert covered == [token for token in tokens if token.strip()]


@pytest.mark.parametrize("num_ctx", [None, 8192, 16384])
def test_every_long_text_ends_in_errors(num_ctx: int | None) -> None:
    """
    Given  the two long fixtures, whole and cut to the budget of a window
    When   their error sentences are read
    Then   at least two of them start in the last third of the text, so a model that stops
           early is found
    """
    for name in ("full page DE", "page DE at budget"):
        fixture = fixture_named(name)
        budget = None if num_ctx is None else _budget(fixture, num_ctx)
        assert len(text_of(fixture, budget).late_errors) >= 2


def test_the_budget_fixture_fills_the_budget_it_is_cut_to() -> None:
    """
    Given  the fixture that is sent as the longest prefix that fits
    When   it is cut to the budget of the window the gate sends at
    Then   the prefix is at least 90 % of the budget and the whole text is longer than it, so
           the cut really happens and the gate sends the size the app sends
    """
    fixture = fixture_named("page DE at budget")
    budget = _budget(fixture, 8192)

    assert len(text_of(fixture, budget).text) >= budget * 0.9
    assert len(text_of(fixture).text) > budget


def test_the_budget_fixture_is_within_its_limits() -> None:
    """
    Given  the invented page that fills the budget
    When   its paragraphs and sentences are measured
    Then   the text is 6,500 to 7,000 characters, every paragraph is 300 to 450 characters and
           carries an error, and no sentence is longer than 200 characters
    """
    fixture = fixture_named("page DE at budget")

    assert 6500 <= len(text_of(fixture).text) <= 7000
    for paragraph in fixture.paragraphs:
        assert 300 <= len(" ".join(sentence.text for sentence in paragraph)) <= 450
        assert any(sentence.error for sentence in paragraph)
    assert all(len(sentence.text) <= 200 for p in fixture.paragraphs for sentence in p)


@pytest.mark.parametrize("num_ctx", [8192, 16384])
def test_every_fixture_fits_the_exchange_budget(num_ctx: int) -> None:
    """
    Given  every fixture that is sent whole, at both windows the app can use
    When   its text is measured against the budget of the app's own exchange
    Then   it fits, so the gate never sends a text the app would split
    """
    for fixture in FIXTURES:
        if fixture.fill_budget:
            continue
        assert len(text_of(fixture).text) <= _budget(fixture, num_ctx)


def test_the_gate_sends_the_exchanges_requests() -> None:
    """
    Given  one fixture, and a model that answers every step of the exchange in the app's shapes
    When   the gate runs the fixture and the app's text-first corrector proofreads the same text
    Then   the two put the same requests on the wire — the same system prompt, the same user
           message, the same options, the same answer format and the same wait for the first
           token — so the gate measures what a teacher's run sends instead of a copy of it
    """
    fixture = fixture_named("plain DE")
    answers = _ProofreadingAnswers()
    chat = _ScriptedChat(answers)
    check = _check(chat, timeout=5.0)
    profile = check.profile_of("m", 0.2)

    sent = check.send("m", fixture, 0.2)[0]

    client = _RecordingClient(answers)
    corrector = _corrector(
        _as_client(client),
        exchange=Exchange.TEXT_FIRST,
        steps=ALL_STEPS,
        profile=profile,
        num_ctx=check.window,
    )
    corrector.correct(sent.sent_text.text, fixture.language, text_format=fixture.text_format)

    assert [step.step for step in sent.steps] == ["correct", "explain", "unclear"]
    assert len(client.asked) == len(chat.asked) == len(sent.steps)
    assert [_request_of(asked) for asked in client.asked] == [
        _request_of(asked) for asked in chat.asked
    ]
    assert client.timeouts == chat.timeouts


def _refusing_the_format(prompt: str, schema: dict | None) -> str:
    """Answer step ①, and refuse every structured request as a server that rejects ``format``."""
    if schema is not None:
        raise OllamaUnreachableError(detail("format is not supported"), status_code=400)
    return _ProofreadingAnswers()(prompt, schema)


def test_a_server_that_refuses_the_answer_format_fails_the_step_as_in_the_app() -> None:
    """
    Given  a server that answers step ① and refuses the answer format of steps ② and ③ with 400
    When   the gate sends one fixture
    Then   the run goes on, and steps ② and ③ are recorded as invalid answers, which is what the
           app's port makes of them, not as an outage or a failed transport
    """
    sent = _check(_ScriptedChat(_refusing_the_format)).send("m", fixture_named("plain DE"), 0.0)[0]

    assert [(step.step, step.failure) for step in sent.steps] == [
        ("correct", ""),
        ("explain", "invalid"),
        ("unclear", "invalid"),
    ]


def _unreachable(_prompt: str, _schema: dict | None) -> str:
    """Fail every request as a server that cannot be reached."""
    raise OllamaUnreachableError(unreachable("http://scripted.invalid", detail("down")))


def test_an_outage_stops_the_gate_instead_of_failing_the_model() -> None:
    """
    Given  a server that cannot be reached
    When   the gate sends one fixture
    Then   it stops with ServerUnavailableError, so no request is recorded as the model's failure
    """
    with pytest.raises(ServerUnavailableError):
        _check(_ScriptedChat(_unreachable)).send("m", fixture_named("plain DE"), 0.0)


def test_a_request_over_the_window_is_refused_before_it_is_sent() -> None:
    """
    Given  a window too small for the system prompt of step ①
    When   the exchange is asked through the gate's port
    Then   nothing reaches the server and step ① counts as cut off, as the app's port makes it
    """
    chat = _ScriptedChat(_ProofreadingAnswers(), num_ctx=256)
    recorder = Recorder()
    port = RecordedPort(
        ports_over(chat, window=256, timeout=5.0)("m"), recorder=recorder, model="m"
    )
    profile = _check(chat).profile_of("m", 0.0)
    fixture = fixture_named("plain DE")

    run = run_exchange(
        text_of(fixture).text,
        language=fixture.language,
        text_format=fixture.text_format,
        profile=profile,
        port=port,
    )

    assert chat.asked == []
    assert run.failed
    assert [(step.step, step.failure) for step in recorder.sent] == [("correct", "truncated")]


def test_the_gate_sends_the_exchanges_system_prompts() -> None:
    """
    Given  a model the catalog does not know, asked at temperature 0
    When   the gate sends one fixture
    Then   the system prompt of every request is the exchange's own, step ① first, and the run's
           step ① system text is that first prompt — nothing is rebuilt by the check
    """
    chat = _ScriptedChat(_ProofreadingAnswers())
    check = _check(chat)
    profile = check.profile_of("m", 0.0)

    sent = check.send("m", fixture_named("plain DE"), 0.0)[0]

    assert [asked.system for asked in chat.asked] == list(exchange_systems(profile))
    assert sent.system == exchange_systems(profile)[0]


def test_the_check_asks_with_the_compact_json_choice_it_was_given() -> None:
    """
    Given  a check asked for the compact-JSON rule and one asked for the plain answer
    When   the profile of a model is read
    Then   it carries that choice, so the saved answers' "request profile" line says what was
           asked of the model
    """
    chat = _ScriptedChat(_ProofreadingAnswers())

    asking = _check(chat, compact_json="on").profile_of("m", 0.2)
    plain = _check(chat, compact_json="off").profile_of("m", 0.2)

    assert asking.compact_json
    assert not plain.compact_json


def _corrector_budget(
    language: str, text_format: TextFormat, num_ctx: int, profile: RequestProfile
) -> int:
    """Return the budget the app's text-first corrector reports for *profile* at *num_ctx*."""
    corrector = _corrector(
        _as_client(_RecordingClient(_ProofreadingAnswers())),
        exchange=Exchange.TEXT_FIRST,
        steps=ALL_STEPS,
        profile=profile,
        num_ctx=num_ctx,
    )
    budget = corrector.max_text_chars(language, text_format=text_format)
    assert budget is not None
    return budget


def test_the_budget_is_the_one_the_apps_exchange_reports() -> None:
    """
    Given  a model's profile, at the two windows the app can use
    When   the gate measures how much text one request carries, and the app's exchange corrector
           is asked the same thing for the same profile
    Then   the figures are equal, and the smaller window carries less — so the gate never sends a
           text the app would split into pieces
    """
    fixture = fixture_named("plain DE")
    profile = RequestProfile()

    for num_ctx in (8192, 16384):
        assert exchange_budget(
            fixture.language, fixture.text_format, profile, num_ctx=num_ctx
        ) == _corrector_budget(fixture.language, fixture.text_format, num_ctx, profile)

    assert exchange_budget(
        fixture.language, fixture.text_format, profile, num_ctx=8192
    ) < exchange_budget(fixture.language, fixture.text_format, profile, num_ctx=16384)


def test_a_cut_off_once_line_shows_the_first_attempt() -> None:
    """
    Given  a run whose first answer the deadline abandoned — a server that reported 956 tokens
           of request and 6,258 of answer for it — and whose second try answered
    When   the run is judged and printed
    Then   the line of the CUT_OFF_ONCE run names the first try's tokens and seconds, so the cost
           of the runaway is in the record and not only the second try's
    """
    answers = _ProofreadingAnswers()
    calls = {"asked": 0}

    def once(prompt: str, schema: dict | None) -> str:
        """Be abandoned by the deadline on the first request of the run and answer after that."""
        calls["asked"] += 1
        return _runaway(prompt, schema) if calls["asked"] == 1 else answers(prompt, schema)

    check = _check(_ScriptedChat(once))

    sent = check.send("m", fixture_named("plain DE"), 0.2)[0]
    first = replace(sent.steps[0], prompt_tokens=956, answer_tokens=6258, seconds=61.5)

    run = judge(replace(sent, steps=(first, *sent.steps[1:])))

    assert run.verdict is Verdict.CUT_OFF_ONCE
    line = next(
        line for line in report_lines([run], check.rule) if Verdict.CUT_OFF_ONCE.value in line
    )
    assert "(first try: 7,214 tok, 61.5s)" in line


def test_an_answer_that_stops_halfway_is_partial() -> None:
    """
    Given  a model that corrects the error sentences of the first half of the full page and
           leaves the rest of the text alone
    When   the check judges the run
    Then   the verdict is PARTIAL, with five of the ten error sentences covered and none of the
           two in the last third
    """
    page = text_of(fixture_named("full page DE"))
    first_half = set(page.errors[:5])
    answers = _ProofreadingAnswers()

    def halfway(prompt: str, schema: dict | None) -> str:
        """Correct the first half of the full page and answer the later steps as usual."""
        if schema is not None:
            return answers(prompt, schema)
        text = _text_of(prompt)
        if text != page.text:
            return _corrected(text)
        return _changed_at(text, page.char_spans, first_half)

    chat = _ScriptedChat(halfway)

    runs = _check(chat).run("m", 0.0)

    run = next(run for run in runs if run.fixture == "full page DE")
    assert run.verdict is Verdict.OK
    assert (run.covered, run.cover_of) == (5, 10)
    assert (run.late_covered, run.late_of) == (0, 2)
    assert _check(chat).rule.verdict(run) is Verdict.PARTIAL


def test_the_margin_is_what_the_window_has_left() -> None:
    """
    Given  a run that used 100 tokens for the request and 100 for the answer at 8192
    When   its margin is read and the model's margins are summarised
    Then   the margin is 7,992 tokens, and the summary reports it without a warning
    """
    run = CheckRun(
        fixture=BUDGET_FIXTURE,
        temperature=0.2,
        verdict=Verdict.OK,
        prompt_eval_count=100,
        eval_count=100,
        num_ctx=8192,
    )

    assert run.margin == 7992
    assert margin_lines([run]) == [f"  smallest margin on {BUDGET_FIXTURE}: 7,992 tokens"]


def test_a_small_margin_is_warned_about() -> None:
    """
    Given  a run that left less than a tenth of the window free
    When   the model's margins are summarised
    Then   the summary warns, because the answer nearly did not fit
    """
    run = CheckRun(
        fixture=BUDGET_FIXTURE,
        temperature=0.2,
        verdict=Verdict.OK,
        prompt_eval_count=4000,
        eval_count=4000,
        num_ctx=8192,
    )

    lines = margin_lines([run])

    assert lines[0].endswith("192 tokens")
    assert lines[1].startswith("  WARNING: less than 10 % of the window left")


def test_a_cut_off_at_temperature_0_is_not_asked_again() -> None:
    """
    Given  a model whose first answer the deadline abandons, checked at temperature 0
    When   the check sends that fixture
    Then   the request is sent once and the run holds that one request, as the app sends it: a
           second try would be the same answer again
    """
    answers = _ProofreadingAnswers()
    calls = {"asked": 0}

    def once(prompt: str, schema: dict | None) -> str:
        """Be abandoned by the deadline on the first request of the run and answer after that."""
        calls["asked"] += 1
        return _runaway(prompt, schema) if calls["asked"] == 1 else answers(prompt, schema)

    check = _check(_ScriptedChat(once))

    sent = check.send("m", FIXTURES[0], 0.0)[0]

    assert calls["asked"] == 1
    assert [step.failure for step in sent.steps] == ["truncated"]


PINNED_FIXTURE_HASHES = {
    "plain EN": "0f3273653f0bc501a86cbed383847c75aceac2b9a3c8ada6afc5ae110aa38743",
    "plain DE": "a5a5ec5796bb59eeea9080c5afd260491d5f840a208a8b96f7bef49817968cef",
    "plain FR": "a9b2889e85163f6fba45851587167a5ceae313e05bb917f0b73c353f8fcf2376",
    "Markdown": "5169337c425948b9c429f4e79475e8f1875c08505ffe75487cec61fa6e4fa460",
    "full page DE": "7200b2192a880c2169e48022b9966f250082093437c28e0046e024e6430ccb48",
    "page DE at budget": "e7ef977d888e65d5ff35353680621f79ce2303b97e77139b5f22da0014990f3f",
}
"""The SHA-256 of every fixture's text (the budget fixture cut at 5,000 characters).

Saved answers carry the hash of the text they were made on and are refused when it differs, so a
fixture is only edited together with a new protocol version, never by accident.
"""


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda fixture: fixture.name)
def test_a_fixture_text_is_the_one_the_saved_answers_were_made_on(fixture) -> None:
    """
    Given  a fixture of gate 1
    When   its text is built (the budget fixture at 5,000 characters)
    Then   its hash is the pinned one, so saved answers still describe the text a model is sent
    """
    import hashlib  # noqa: PLC0415

    sent = text_of(fixture, 5000 if fixture.fill_budget else None)

    assert (
        hashlib.sha256(sent.text.encode("utf-8")).hexdigest() == PINNED_FIXTURE_HASHES[fixture.name]
    )
