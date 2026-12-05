"""Tests of the per-setup smoke check: the rule and the runner.

Everything here runs offline: the server is a scripted client, and the check sends through the
app's own connection to it, so what is checked is the rule and the wiring, not a model.  The
one test that reads real answers (``test_the_smoke_rule_on_saved_answers``) skips when the local
gate-1 answers are absent.  The last section drives the command line that uses the check
(``verify_model_catalog smoke``), so the wiring is tested and not only the rule.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re

import pytest

from teachers_teammate.domain.context_budget import BASE_NUM_CTX
from teachers_teammate.domain.correction_prompts import (
    CORRECT_SYSTEM,
    EXPLAIN_SYSTEM,
    UNCLEAR_SYSTEM,
)
from teachers_teammate.exceptions import (
    OCRDeadlineError,
    OCRError,
    OCRTimeoutError,
    OllamaUnreachableError,
)
from teachers_teammate.infrastructure.ollama_request import ChatStats
from teachers_teammate.messages import (
    answer_abandoned,
    cannot_connect,
    detail,
    no_first_token,
)

from tools import verify_model_catalog
from tools.evaluation.checks import gate1_answers, gate_one, structured_check
from tools.evaluation.checks.check_rule import CheckRule, CheckRun, Verdict
from tools.evaluation.checks.gate1_fixtures import FIXTURES
from tools.evaluation.checks.smoke import (
    LOAD_ALLOWANCE,
    SMOKE_DEADLINE,
    SMOKE_FIXTURES,
    STEP_ONE_SMOKE_FIXTURES,
    TEXT_SMOKE_FIXTURES,
    Smoke,
    SmokeCheck,
    TextAnswer,
    TextSmokeCheck,
    loaded_warnings,
    profile_problem,
    smoke_label,
    smoke_decision,
    text_smoke_decision,
)
from tools.evaluation.checks.structured_check import (
    StructuredOutputCheck,
    fixture_named,
    judge,
    sent_for,
    step_one_request,
    text_of,
)
from tools.evaluation.core.performance import LoadedModel
from tools.evaluation.run import defaults, protocol
from tools.evaluation.run.app_corrector import exchange_systems
from tests.tools._scripted_ports import ports_over
from tools.evaluation.run.ports import ServerUnavailableError

CANDIDATE = "invented:1b"
"""A tag the catalog does not know, so the command only prints a pass or fail for it."""

DIGEST = "sha256:0123456789abcdef0123456789abcdef"

Answer = Callable[[str], tuple[str, ChatStats]]
"""What one step ① request answers: the text it sent, corrected."""

NOTE = "Die Form ist hier nicht richtig."
"""What a step ② note says when a change is explained."""

NO_UNCLEAR = json.dumps({"unclear": []})
"""What step ③ answers when nothing in the text is unclear."""


def _stats(done_reason: str = "stop", prompt: int = 100, answer: int = 100) -> ChatStats:
    """Return the statistics of a finished answer."""
    return ChatStats(done_reason=done_reason, prompt_eval_count=prompt, eval_count=answer)


def _text_in(prompt: str) -> str:
    """Return the text a step ① or step ③ prompt carries."""
    return prompt.split("Text:\n\n", 1)[1]


def _sentences_of(prompt: str) -> list[str]:
    """Return the sentences of the text *prompt* carries, each an exact substring of it."""
    return [piece for piece in re.split(r"(?<=[.!?])\s+", _text_in(prompt)) if piece.strip()]


def _closed(sentence: str) -> str:
    """Return *sentence* with its closing stop replaced by an exclamation mark."""
    return sentence[:-1] + "!" if sentence.endswith(".") else sentence + "!"


def _answered(prompt: str) -> tuple[str, ChatStats]:
    """Return a good answer to step ①: every sentence of the text changed."""
    return " ".join(_closed(sentence) for sentence in _sentences_of(prompt)), _stats()


def _unchanged(prompt: str) -> tuple[str, ChatStats]:
    """Return the text exactly as it was sent: a valid answer that changed nothing."""
    return _text_in(prompt), _stats()


def _word_added(prompt: str) -> tuple[str, ChatStats]:
    """Return the text with a word inserted into every sentence: changes that need a note."""
    changed = (sentence.replace(" ", " sehr ", 1) for sentence in _sentences_of(prompt))
    return " ".join(changed), _stats()


def _collapsed(prompt: str) -> tuple[str, ChatStats]:
    """Return only the first two sentences of the text: the collapse signature."""
    return " ".join(_closed(sentence) for sentence in _sentences_of(prompt)[:2]), _stats(answer=310)


def _cut_off(_prompt: str) -> tuple[str, ChatStats]:
    """Return the beginning of an answer, as a model stopped at the window leaves it."""
    return "Gestern hat sie ins Kino gegangen mit", _stats("length", answer=8192)


def _text_ok(name: str) -> Answer:
    """Return an answer that is the text of the fixture *name*, with one word corrected."""
    source = text_of(fixture_named(name)).text

    def answer(_prompt: str) -> tuple[str, ChatStats]:
        """Return the corrected text, which is what text mode answers with."""
        return source.replace("sein Freundin", "seiner Freundin"), _stats()

    return answer


def _failing(_prompt: str) -> tuple[str, ChatStats]:
    """Fail the request, as a model that is not pulled or does not fit the card does."""
    raise OCRError(detail("the request did not come back"))


def _unreachable(_prompt: str) -> tuple[str, ChatStats]:
    """Fail the request as an Ollama server that is not running does."""
    raise OllamaUnreachableError(cannot_connect("http://127.0.0.1:11434"))


def _timed_out(_prompt: str) -> tuple[str, ChatStats]:
    """Fail the request as a model that never produced a first token does."""
    raise OCRTimeoutError(no_first_token(120.0))


def _runaway(_prompt: str) -> tuple[str, ChatStats]:
    """Fail the request as the deadline does for a model that is still writing."""
    raise OCRDeadlineError(answer_abandoned(240.0))


@dataclass(frozen=True)
class _Reply:
    """One scripted step ① answer, with what the notes of its changes say.

    The notes are part of the answer, because a fixture's second try may be explained while its
    first one was not: the smoke check reads each run's own notes.
    """

    answer: Answer = _answered
    notes: str = NOTE


def _reply_of(entry: Answer | _Reply) -> _Reply:
    """Return *entry* as a reply: a bare answer explains its changes with the usual note."""
    return entry if isinstance(entry, _Reply) else _Reply(entry)


def _edit_ids(schema: dict | str | None) -> list[int]:
    """Return the edit numbers a step ② schema pins: one note per id is what it accepts."""
    if not isinstance(schema, dict):
        return []
    item = schema["properties"]["edits"]["items"]
    fields = schema["$defs"][item["$ref"].rsplit("/", 1)[-1]]["properties"]["id"]
    if "enum" in fields:
        return [int(number) for number in fields["enum"]]
    return [int(fields["const"])] if "const" in fields else []


class _ScriptedChat:
    """A chat port that answers the exchange's three steps.

    Step ① answers from a queue of scripted replies per fixture, the last one reused, so a fixture
    that always answers the same way needs one entry; a bare answer is a reply whose changes the
    usual note explains.  Steps ② and ③ answer valid JSON: one note per edit the batch pinned,
    written as the notes of the reply that answered step ①, and no unclear expression.  The
    fixture of a step ① request is recognised by its words, because step ① is sent a Markdown
    text without its marks and so without its exact text.
    """

    def __init__(
        self,
        answers: dict[str, list[Answer | _Reply]] | None = None,
        *,
        num_ctx: int = BASE_NUM_CTX,
    ) -> None:
        self._answers = {
            name: [_reply_of(entry) for entry in queue] for name, queue in (answers or {}).items()
        }
        self._note = NOTE
        self.num_ctx = num_ctx
        self.requests: list[tuple[str, str, str]] = []
        self.timeouts: list[float] = []
        self.deadlines: list[float | None] = []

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
        """Answer one request of the exchange, the way its step is asked."""
        self.requests.append((model, system, prompt))
        self.timeouts.append(timeout)
        self.deadlines.append(total_timeout)
        if system == EXPLAIN_SYSTEM:
            return self._notes_answer(format)
        if system == UNCLEAR_SYSTEM:
            return NO_UNCLEAR, _stats()
        queue = self._answers.get(self._fixture_of(prompt), [_Reply()])
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        self._note = reply.notes
        return reply.answer(prompt)

    def _notes_answer(self, schema: dict | str | None) -> tuple[str, ChatStats]:
        """Return one note per edit the step ② schema pins."""
        notes = [
            {"id": number, "category": "grammar", "explanation": self._note}
            for number in _edit_ids(schema)
        ]
        return json.dumps({"edits": notes}), _stats()

    def _fixture_of(self, prompt: str) -> str:
        """Return the name of the fixture whose text the prompt carries, whole or by its words."""
        carried = _words(_text_in(prompt))
        for fixture in FIXTURES:
            text = text_of(fixture).text
            if text in prompt or carried <= _words(text):
                return fixture.name
        raise AssertionError("the prompt carries no fixture")

    @property
    def step_one_prompts(self) -> list[str]:
        """Return the prompts of every step ① request, in the order they were made."""
        return [prompt for _model, system, prompt in self.requests if system == CORRECT_SYSTEM]

    def step_one_of(self, fixture: str) -> list[str]:
        """Return the prompts of the step ① requests that carried *fixture*."""
        text = text_of(fixture_named(fixture)).text
        return [prompt for prompt in self.step_one_prompts if text in prompt]


def _words(text: str) -> set[str]:
    """Return the words of *text*: what is left of it when its marks are taken away."""
    return set(re.findall(r"\w+", text))


class _Probe:
    """A server that answers without a server."""

    def __init__(self, url: str = "", loaded: tuple[LoadedModel, ...] = ()) -> None:
        self.url = url
        self._loaded = loaded

    def version(self) -> str:
        """Return the version of the invented server."""
        return "0.40.13"

    def model_info(self, tag: str) -> dict:
        """Return the digest and details of the invented model."""
        return {"digest": DIGEST, "quantization": "Q4_K_M", "parameter_size": "1B", "family": "x"}

    def loaded(self) -> tuple[LoadedModel, ...]:
        """Return what the invented server holds in memory."""
        return self._loaded


def _check(chat: _ScriptedChat, **kwargs) -> StructuredOutputCheck:
    """Return gate 1's check over the scripted chat, as the command line builds it."""
    ports = ports_over(chat, window=chat.num_ctx, timeout=kwargs.get("timeout", 300.0))
    return StructuredOutputCheck(ports, window=chat.num_ctx, **kwargs)


def _smoke_of(chat: _ScriptedChat, *, compact_json: str = "off", probe=None) -> Smoke:
    """Run the smoke check of one setup against *chat* and return its result."""
    check = _check(chat, compact_json=compact_json)
    return SmokeCheck(check, probe=probe).run(CANDIDATE, 0.2)


def test_one_unlucky_run_does_not_fail_a_setup() -> None:
    """
    Given  a model that explains too few changes once and answers well on the second try
    When   the smoke check runs
    Then   the setup passes, with a warning that the fixture needed its retry
    """
    unexplained = _Reply(_word_added, notes="")
    chat = _ScriptedChat({"plain DE": [unexplained, _answered]})

    smoke = _smoke_of(chat)

    assert smoke.passed
    assert "plain DE: failed once, the second try answered" in smoke.warnings
    assert len(chat.step_one_of("plain DE")) == 2


def test_the_same_fixture_failing_twice_fails_the_setup() -> None:
    """
    Given  a model that explains none of the changes of the plain German fixture, twice in a row
    When   the smoke check runs
    Then   the setup fails with the numbers of its explanations, and the fixture was asked exactly
           twice
    """
    unexplained = _Reply(_word_added, notes="")
    chat = _ScriptedChat({"plain DE": [unexplained, unexplained]})

    smoke = _smoke_of(chat)

    assert not smoke.passed
    assert smoke.reason == "plain DE: explained 0 of 2 changes, twice"
    assert len(chat.step_one_of("plain DE")) == 2
    assert smoke.requests == 2


def test_a_full_page_collapse_fails_at_once() -> None:
    """
    Given  a model that answers one sentence of the full page, as qwen3.5:9b did with the rule
    When   the smoke check runs with the compact rule
    Then   the setup fails at once on that fixture, which gets no retry run, naming the collapse
           and the rule to try instead
    """
    chat = _ScriptedChat({"full page DE": [_collapsed]})

    smoke = _smoke_of(chat, compact_json="on")

    assert not smoke.passed
    assert smoke.hard
    assert "collapse" in smoke.reason
    assert "try --compact-json off" in smoke.reason
    assert smoke.requests == len(SMOKE_FIXTURES)
    assert ("full page DE", 1, 2) not in smoke.done


def test_an_answer_cut_off_at_the_window_on_every_try_fails_the_setup() -> None:
    """
    Given  a model whose step ① answer is cut off at the window on every try
    When   the smoke check runs
    Then   the setup fails as cut off, and the plain German fixture cost four requests: each of
           its two runs asks step ① once more, as the app does
    """
    chat = _ScriptedChat({"plain DE": [_cut_off]})

    smoke = _smoke_of(chat)

    assert not smoke.passed
    assert smoke.reason == "plain DE: cut off at the window, twice"
    assert len(chat.step_one_of("plain DE")) == 4


def test_a_runaway_fails_after_the_second_try() -> None:
    """
    Given  a model that is still writing when the deadline comes, on every try
    When   the smoke check runs with a deadline
    Then   the setup fails as a runaway at the deadline, and the plain German fixture cost four
           requests: each of its two runs asks step ① once more
    """
    chat = _ScriptedChat({"plain DE": [_runaway]})

    smoke = SmokeCheck(_check(chat, deadline=SMOKE_DEADLINE)).run(CANDIDATE, 0.2)

    assert not smoke.passed
    assert smoke.reason == "plain DE: still writing at the deadline, twice (a runaway)"
    assert len(chat.step_one_of("plain DE")) == 4


def test_a_refused_request_fails_at_once() -> None:
    """
    Given  a request the server refuses, as for a model that is not pulled
    When   the smoke check runs
    Then   the setup fails at once and hard, because a second try meets the same fault
    """
    chat = _ScriptedChat({"plain DE": [_failing]})

    smoke = _smoke_of(chat)

    assert not smoke.passed
    assert smoke.hard
    assert smoke.reason == "plain DE: the request failed"
    assert len(chat.step_one_of("plain DE")) == 1


def test_a_request_that_waited_in_vain_is_retried_and_left_out_of_the_runs() -> None:
    """
    Given  a first request that gets no first token in time and a second one that answers
    When   the smoke check runs
    Then   the setup passes with a warning, and the timed-out run is not handed to gate 1, which
           asks that run again under its own timeout
    """
    chat = _ScriptedChat({"plain DE": [_timed_out, _answered]})

    smoke = _smoke_of(chat)

    assert smoke.passed
    assert "plain DE: failed once, the second try answered" in smoke.warnings
    assert ("plain DE", 1, 1) not in smoke.done
    assert ("plain DE", 1, 2) in smoke.done
    assert all(not run.timed_out for run in smoke.runs)


def test_two_requests_that_waited_in_vain_are_a_soft_failure() -> None:
    """
    Given  a model that gives no first token twice in a row
    When   the smoke check runs
    Then   the setup fails, softly: gate 1 could still finish it under its longer timeout
    """
    chat = _ScriptedChat({"plain DE": [_timed_out, _timed_out]})

    smoke = _smoke_of(chat)

    assert not smoke.passed
    assert not smoke.hard
    assert smoke.reason == "plain DE: no first token within the timeout, twice"
    assert smoke.runs == ()


def test_the_first_request_may_wait_for_the_model_to_load() -> None:
    """
    Given  a smoke check of a model that is not in memory yet
    When   it sends its first run
    Then   every request of that run waits at least the load allowance longer for its first
           token, because the model is loaded by it, and step ① of the later runs waits the
           check's own timeout; a step with a long answer waits longer, as in the app
    """
    chat = _ScriptedChat()

    _smoke_of(chat)

    systems = [system for _model, system, _prompt in chat.requests]
    second_run = systems.index(CORRECT_SYSTEM, 1)
    assert chat.timeouts[0] == 300.0 + LOAD_ALLOWANCE
    assert min(chat.timeouts[:second_run]) == 300.0 + LOAD_ALLOWANCE
    later = list(zip(systems[second_run:], chat.timeouts[second_run:], strict=True))
    assert {timeout for system, timeout in later if system == CORRECT_SYSTEM} == {300.0}
    assert min(timeout for _system, timeout in later) == 300.0


def test_a_runaway_is_abandoned_at_the_deadline_and_fails_after_the_second_try() -> None:
    """
    Given  a model that is still writing when the deadline comes, on every try
    When   the smoke check runs with a deadline
    Then   each try is abandoned, asked once more like any cut-off answer, and the setup fails as
           a runaway, in four requests and not in an hour of waiting
    """
    chat = _ScriptedChat({"plain DE": [_runaway]})
    check = _check(chat, deadline=SMOKE_DEADLINE)

    smoke = SmokeCheck(check).run(CANDIDATE, 0.2)

    assert not smoke.passed
    assert smoke.hard
    assert smoke.reason == "plain DE: still writing at the deadline, twice (a runaway)"
    assert len(chat.step_one_of("plain DE")) == 4


def test_a_runaway_that_the_second_try_answers_passes_with_a_warning() -> None:
    """
    Given  a first try that runs away and a second one that answers, as the app asks again
    When   the smoke check runs
    Then   the setup passes with a warning, like any cut-off answer the second try cured
    """
    chat = _ScriptedChat({"plain DE": [_runaway, _answered]})

    smoke = SmokeCheck(_check(chat, deadline=SMOKE_DEADLINE)).run(CANDIDATE, 0.2)

    assert smoke.passed
    assert "plain DE: the first answer was cut off, the second one answered" in smoke.warnings


def test_the_long_fixtures_get_two_and_a_half_times_the_deadline() -> None:
    """
    Given  a smoke check with a deadline of 240 s
    When   it sends a short fixture and then the full page
    Then   every request of the short one carries 240 s and every request of the full page 600 s,
           and with no deadline none is sent as limited
    """
    chat = _ScriptedChat()
    check = _check(chat, deadline=SMOKE_DEADLINE)

    check.send(CANDIDATE, fixture_named("plain DE"), 0.2)
    assert set(chat.deadlines) == {SMOKE_DEADLINE}

    chat.deadlines.clear()
    check.send(CANDIDATE, fixture_named("full page DE"), 0.2)
    assert set(chat.deadlines) == {SMOKE_DEADLINE * 2.5}

    unlimited = _ScriptedChat()
    _check(unlimited).send(CANDIDATE, fixture_named("plain DE"), 0.2)
    assert set(unlimited.deadlines) == {None}


def test_a_cut_off_then_a_good_answer_passes_with_a_warning() -> None:
    """
    Given  a first answer the window cut off and a second one that answered, as the app asks
    When   the smoke check runs
    Then   the setup passes, with a warning that the first answer was cut off
    """
    chat = _ScriptedChat({"plain DE": [_cut_off, _answered]})

    smoke = _smoke_of(chat)

    assert smoke.passed
    assert "plain DE: the first answer was cut off, the second one answered" in smoke.warnings
    assert len(chat.step_one_of("plain DE")) == 2


def test_an_unexplained_markdown_answer_fails() -> None:
    """
    Given  a model that changes the Markdown text without explaining a single change, twice
    When   the smoke check runs
    Then   the setup fails on the Markdown fixture, whose text step ① is sent without its marks
    """
    chat = _ScriptedChat({"Markdown": [_Reply(_word_added, notes="")]})

    smoke = _smoke_of(chat)

    assert not smoke.passed
    assert smoke.reason.startswith("Markdown: explained 0 of")


def test_a_single_unchanged_answer_warns() -> None:
    """
    Given  one answer that returns the text untouched, then a good one
    When   the smoke check runs
    Then   the setup passes: one answer that changed nothing is a chance event, not a fault
    """
    chat = _ScriptedChat({"plain DE": [_unchanged, _answered]})

    smoke = _smoke_of(chat)

    assert smoke.passed
    assert "plain DE: failed once, the second try answered" in smoke.warnings


def test_the_cheap_fixtures_run_first_and_a_failure_stops_the_rest() -> None:
    """
    Given  a model that answers the cheapest fixture without changing it, twice
    When   the smoke check runs
    Then   the full page is never sent, so a broken setup costs two runs and not five
    """
    chat = _ScriptedChat({"plain DE": [_unchanged]})

    smoke = _smoke_of(chat)

    assert not smoke.passed
    assert smoke.requests == 2
    assert chat.step_one_of("full page DE") == []


def test_smoke_sends_gate_ones_request() -> None:
    """
    Given  a setup that passes
    When   the smoke check sends its first fixture
    Then   the system and user text are the ones the structured-output check sends: step ①'s own
    """
    chat = _ScriptedChat()

    _smoke_of(chat)

    fixture = fixture_named(SMOKE_FIXTURES[0])
    system, user = step_one_request(fixture.language, fixture.text_format, text_of(fixture).text)
    assert chat.requests[0][1:] == (system, user)


def test_one_run_is_one_sent_that_carries_the_exchanges_second_try() -> None:
    """
    Given  a model whose first step ① answer is cut off at the window and whose second one answers
    When   the check sends one run of a fixture
    Then   it returns one run, and its steps hold both step ① requests followed by steps ②
           and ③, so a run's retry is inside the run and not a run of its own
    """
    chat = _ScriptedChat({"plain DE": [_cut_off, _answered]})

    sent = _check(chat).send(CANDIDATE, fixture_named("plain DE"), 0.2)

    assert len(sent) == 1
    assert [step.step for step in sent[0].steps] == ["correct", "correct", "explain", "unclear"]
    assert judge(sent[0]).verdict is Verdict.CUT_OFF_ONCE


def test_the_profile_on_the_wire_is_checked() -> None:
    """
    Given  a run recorded under its own profile, and the same profile naming another step ① prompt
    When   the request on the wire is compared with the profile's
    Then   the run's own profile carries step ①'s system prompt, and the other one is a problem
    """
    fixture = fixture_named(SMOKE_FIXTURES[0])
    profile = defaults.request_profile_for(CANDIDATE, compact_json="on", temperature=0.2)
    sent = sent_for(fixture, num_ctx=BASE_NUM_CTX, temperature=0.2, profile=profile)
    other = replace(profile, correct=replace(profile.correct, prompt="keep"))

    assert profile_problem(sent, profile) is None
    assert "\u2460" in (profile_problem(sent, other) or "")


def test_a_run_that_names_another_system_prompt_fails_the_smoke(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Given  a check whose runs name another step ① system prompt than the setup's profile
    When   the smoke check runs
    Then   the setup fails at once and hard, after one run, naming the request that is not the
           profile's
    """
    monkeypatch.setattr(structured_check, "exchange_systems", lambda profile: ("another prompt",))
    chat = _ScriptedChat()

    smoke = _smoke_of(chat, compact_json="on")

    assert not smoke.passed
    assert smoke.hard
    assert "\u2460" in smoke.reason
    assert len(chat.step_one_prompts) == 1


def test_the_wire_carries_the_profiles_own_system_prompt() -> None:
    """
    Given  a setup that asks with the compact rule
    When   the smoke check sends its first request
    Then   that request carries the step ① system prompt of the setup's own profile, so what was
           sent is the profile's request and not a copy of it
    """
    chat = _ScriptedChat()
    check = _check(chat, compact_json="on")

    smoke = SmokeCheck(check).run(CANDIDATE, 0.2)

    assert smoke.passed
    profile = check.profile_of(CANDIDATE, 0.2)
    assert profile.compact_json
    assert chat.requests[0][1] == exchange_systems(profile)[0]


def test_a_setup_that_runs_partly_on_the_cpu_warns() -> None:
    """
    Given  a model the server holds partly in main memory and at another window
    When   the smoke check runs
    Then   the setup passes with both warnings, because neither is a fault of the answer
    """
    loaded = (
        LoadedModel("invented:1b", size_bytes=1000, size_vram_bytes=500, context_length=4096),
    )
    chat = _ScriptedChat()

    smoke = _smoke_of(chat, probe=_Probe(loaded=loaded))

    assert smoke.passed
    assert any("partly on the processor" in warning for warning in smoke.warnings)
    assert any("4,096 tokens, not the 8,192 asked" in warning for warning in smoke.warnings)


def test_the_loaded_model_is_matched_by_tag() -> None:
    """
    Given  a server that holds another model, and one whose tag is written with ``:latest``
    When   the loaded models are read for a tag
    Then   only the same model is reported, and nothing is said about the other
    """
    loaded = (
        LoadedModel("other:1b", size_bytes=1000, size_vram_bytes=1000, context_length=8192),
        LoadedModel(
            "invented:1b:latest", size_bytes=1000, size_vram_bytes=1000, context_length=8192
        ),
    )

    assert loaded_warnings(loaded, "invented:1b", 8192) == ()
    assert loaded_warnings(loaded[:1], "invented:1b", 8192) == ()


def test_the_smoke_label_names_the_profile_and_the_window() -> None:
    """
    Given  a model asked with the compact rule at 0.2 and a window of 8192
    When   the setup is named for the record
    Then   the label carries the rule, the temperature and the window, so two setups differ
    """
    profile = defaults.request_profile_for(CANDIDATE, compact_json="on", temperature=0.2)

    assert smoke_label(CANDIDATE, profile, 8192) == f"{CANDIDATE} (compact JSON, T=0.2, 8192)"


def test_the_rule_reads_the_runs_of_one_setup() -> None:
    """
    Given  a run that failed and its retry that passed
    When   the rule is applied to the two runs
    Then   the setup passes with a warning, and a single failing run alone would not
    """
    failed = CheckRun(fixture="plain DE", temperature=0.2, verdict=Verdict.UNCHANGED)
    passed = CheckRun(fixture="plain DE", temperature=0.2, verdict=Verdict.OK)

    assert smoke_decision([failed]).passed is False
    assert smoke_decision([failed, passed]).passed is True


def test_the_text_smoke_fails_an_answer_that_is_not_the_text() -> None:
    """
    Given  a text-mode answer that is an explanation instead of the corrected text, twice
    When   the text-mode rule is applied
    Then   the setup fails, because the answer is not recognisably the input
    """
    source = "Gestern hat sie ins Kino gegangen mit sein Freundin."
    answers = [
        TextAnswer("plain DE", source, "Hier ist die korrigierte Version: " + source * 3),
        TextAnswer("plain DE", source, "Hier ist die korrigierte Version: " + source * 3),
    ]

    smoke = text_smoke_decision(answers)

    assert not smoke.passed
    assert "not the corrected text" in smoke.reason


def test_the_text_smoke_fails_a_runaway_at_the_deadline() -> None:
    """
    Given  a text-mode model that is still writing at the deadline, on both tries
    When   the text smoke check runs
    Then   the setup fails as a runaway after two requests
    """
    chat = _ScriptedChat({"plain DE": [_runaway]})

    smoke = TextSmokeCheck(ports_over(chat)).run(CANDIDATE, 0.2)

    assert not smoke.passed
    assert smoke.reason == "plain DE: still writing at the deadline (a runaway), twice"
    assert chat.deadlines == [SMOKE_DEADLINE, SMOKE_DEADLINE]


def test_the_text_smoke_warns_on_one_empty_answer() -> None:
    """
    Given  one empty text-mode answer and a good one on the retry
    When   the text-mode rule is applied
    Then   the setup passes with a warning, as the review-mode rule does
    """
    source = "Gestern hat sie ins Kino gegangen mit sein Freundin."
    answers = [
        TextAnswer("plain DE", source, ""),
        TextAnswer("plain DE", source, "Gestern ist sie mit ihrer Freundin ins Kino gegangen."),
    ]

    smoke = text_smoke_decision(answers)

    assert smoke.passed
    assert "plain DE: failed once, the second try answered" in smoke.warnings


def test_the_text_smoke_fails_a_markdown_answer_that_lost_its_marks() -> None:
    """
    Given  a Markdown text whose answer dropped the marks, twice
    When   the text-mode rule is applied
    Then   the setup fails, because the marks are what the teacher wrote
    """
    source = "Dear **diary**, my ~~backpack~~ passport went to school."
    answers = [
        TextAnswer(
            "Markdown",
            source,
            "Dear diary, my backpack passport went to school.",
            text_format="markdown",
        ),
        TextAnswer(
            "Markdown",
            source,
            "Dear diary, my backpack passport went to school.",
            text_format="markdown",
        ),
    ]

    smoke = text_smoke_decision(answers)

    assert not smoke.passed
    assert "lost the Markdown marks" in smoke.reason


def test_the_text_smoke_sends_the_apps_text_request() -> None:
    """
    Given  a setup that only runs in text mode
    When   the text-mode smoke check sends its fixtures
    Then   it sends the app's text-mode request, without a schema
    """
    chat = _ScriptedChat({name: [_text_ok(name)] for name in TEXT_SMOKE_FIXTURES})

    smoke = TextSmokeCheck(ports_over(chat)).run(CANDIDATE, 0.2)

    assert smoke.passed
    assert len(chat.requests) == 3
    system, prompt = chat.requests[0][1:]
    assert "JSON" not in system
    assert "Gestern hat sie ins Kino gegangen mit sein Freundin." in prompt


def test_the_step_one_smoke_sends_the_exchanges_request_on_the_plain_fixtures() -> None:
    """
    Given  the smoke check built for step one of the exchange
    When   it sends its fixtures
    Then   it sends step one's own system prompt on the three plain fixtures and none of text
           mode's, and a setup that fails text mode's Markdown fixture still passes
    """
    chat = _ScriptedChat({name: [_text_ok(name)] for name in STEP_ONE_SMOKE_FIXTURES})

    smoke = TextSmokeCheck(
        ports_over(chat), request=step_one_request, fixtures=STEP_ONE_SMOKE_FIXTURES
    ).run(CANDIDATE, 0.2)

    assert smoke.passed
    assert STEP_ONE_SMOKE_FIXTURES == ("plain DE", "plain EN", "plain FR")
    assert [system for _, system, _ in chat.requests] == [CORRECT_SYSTEM] * 3
    assert "Gestern hat sie ins Kino gegangen mit sein Freundin." in chat.requests[0][2]


def test_the_step_one_smoke_fails_a_setup_whose_plain_answer_is_not_the_text() -> None:
    """
    Given  step one's smoke check and a setup that answers a plain German text with a remark
    When   it is run
    Then   the setup fails on that fixture, twice, so a broken step one is still screened out
    """
    chat = _ScriptedChat(
        {"plain DE": [lambda _prompt: ("Sure, here is your text! " * 20, _stats())]}
    )

    smoke = TextSmokeCheck(
        ports_over(chat), request=step_one_request, fixtures=STEP_ONE_SMOKE_FIXTURES
    ).run(CANDIDATE, 0.2)

    assert not smoke.passed
    assert smoke.reason.startswith("plain DE:")


def test_the_smoke_rule_on_saved_answers() -> None:
    """
    Given  the answers of the gate-1 runs of 2026-11-11 (local, not in the repository)
    When   the smoke rule is replayed on them, each run as the smoke run and the next as its
           retry, and a setup fails when any of the three pairings fails
    Then   no model that passed gate 1 is rejected, every recorded systematic failure is, and on
           the compact rule the rule and gate 1 agree on all seven models
    """
    plain = sorted(Path.home().glob("gec-testset/gate1-2026-11/*.jsonl")) + sorted(
        Path.home().glob("gec-testset/gate1-2026-11-v3/off/*.jsonl")
    )
    compact = sorted(Path.home().glob("gec-testset/gate1-2026-11-v3/on-1/*.jsonl"))
    if not plain or not compact:
        pytest.skip("the gate-1 answers of 2026-11-11 are not on this machine")

    rejected = {path: _rejected_setups(path) for path in plain + compact}

    for path in plain:
        for tag in ("qwen3:4b", "gemma4:e4b", "ministral-3:14b"):
            assert tag not in rejected[path], f"{tag} was rejected on {path.name}"
    assert any("gpt-oss:20b" in rejected[path] for path in plain)
    assert any("ministral-3:8b" in rejected[path] for path in plain)
    assert any("gemma4:e2b" in rejected[path] for path in plain)
    assert any("qwen3.5:9b" in rejected[path] for path in compact)
    for path in compact:
        for tag in ("gemma4:e4b", "gemma4:12b"):
            assert tag not in rejected[path], f"{tag} was rejected on {path.name}"


def _rejected_setups(path: Path) -> set[str]:
    """Return the models the smoke rule rejects on the answers of *path*.

    Each fixture's runs are replayed three times, each run as the smoke run and the next as its
    retry; a setup is rejected when any of the three pairings fails, which is the worst case for
    a good model.
    """
    header, answers = gate1_answers.read_answers(path)
    compact = header.compact_json == "on"
    rejected: set[str] = set()
    for tag, saved in gate1_answers.by_tag(answers).items():
        keys = [(attempts[-1].fixture, attempts[-1].run) for attempts in gate_one.by_attempt(saved)]
        runs = gate_one.judge_saved(tag, saved, header)
        per_fixture: dict[str, dict[int, CheckRun]] = {}
        for (fixture, number), run in zip(keys, runs, strict=True):
            per_fixture.setdefault(fixture, {})[number] = run
        for by_run in per_fixture.values():
            numbers = sorted(by_run)
            if len(numbers) < 2:
                continue
            for index, number in enumerate(numbers):
                retry = numbers[(index + 1) % len(numbers)]
                if not smoke_decision([by_run[number], by_run[retry]], compact_json=compact).passed:
                    rejected.add(tag)
    return rejected


def test_an_unreachable_server_stops_the_review_smoke_check_instead_of_failing_the_model() -> None:
    """
    Given  a server that cannot be reached
    When   the smoke check of a review setup runs
    Then   the check stops with ServerUnavailableError and no verdict: an outage says nothing
           about the model, and a "failed" setup would be skipped, or fail gate 1, for good
    """
    chat = _ScriptedChat({"plain DE": [_unreachable]})

    with pytest.raises(ServerUnavailableError):
        _smoke_of(chat)


def test_an_unreachable_server_stops_the_text_smoke_check_too() -> None:
    """
    Given  a server that cannot be reached
    When   the smoke check of a text-mode setup runs
    Then   it stops with ServerUnavailableError, as the review smoke check does
    """
    chat = _ScriptedChat({"plain DE": [_unreachable]})

    with pytest.raises(ServerUnavailableError):
        TextSmokeCheck(ports_over(chat)).run(CANDIDATE, 0.2)


def test_a_tool_bug_is_not_a_failed_model() -> None:
    """
    Given  a chat port that raises an error no server or model can cause
    When   the smoke check runs
    Then   the error reaches the developer instead of becoming "the request failed"
    """

    def broken(_prompt: str) -> tuple[str, ChatStats]:
        raise TypeError("a bug in the tool")

    with pytest.raises(TypeError, match="a bug in the tool"):
        _smoke_of(_ScriptedChat({"plain DE": [broken]}))


def test_next_step_is_the_one_rule_for_the_live_check_and_the_replay() -> None:
    """
    Given  a usable run, an unlucky one, a request the server refused, and the retry of an
           unlucky one
    When   the smoke check asks what to do after each
    Then   a usable run passes, an unlucky first run is asked again, a refused request fails at
           once with its reason, and an unlucky retry fails the fixture
    """
    from tools.evaluation.checks.smoke import StepKind, next_step  # noqa: PLC0415

    good = CheckRun(fixture="plain DE", temperature=0.2, verdict=Verdict.OK)
    unlucky = CheckRun(
        fixture="plain DE", temperature=0.2, verdict=Verdict.OK, explained=0, needed=3
    )
    refused = CheckRun(fixture="plain DE", temperature=0.2, verdict=Verdict.REQUEST_FAILED)

    assert next_step(good).kind is StepKind.PASS
    assert next_step(unlucky).kind is StepKind.RETRY
    assert next_step(refused).kind is StepKind.FAIL
    assert next_step(refused).reason == "the request failed"
    assert next_step(unlucky, retry=True).kind is StepKind.FAIL
    assert next_step(good, retry=True).kind is StepKind.PASS


# ── the command line ──────────────────────────────────────────────────────────


def _install(monkeypatch: pytest.MonkeyPatch, chat: _ScriptedChat, probe=None) -> _ScriptedChat:
    """Make the command talk to a scripted port and probe, and return the client."""
    monkeypatch.setattr(
        gate_one,
        "model_ports",
        lambda _url, *, window, timeout: ports_over(chat, window=window, timeout=timeout),
    )
    for module in (verify_model_catalog, gate_one):
        monkeypatch.setattr(module, "ServerProbe", lambda url: probe or _Probe(url))
    return chat


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    """Run the command with *argv* and return its exit code and what it printed."""
    code = verify_model_catalog.main(list(argv))
    return code, capsys.readouterr().out


def _smoke_argv(answers: Path, *extra: str) -> list[str]:
    """Return the arguments of a smoke run over the candidate, saving its answers."""
    return [
        "smoke",
        "--ollama-url",
        "http://127.0.0.1:1",
        "--temperature",
        "0.2",
        "--tag",
        CANDIDATE,
        "--answers",
        str(answers),
        "--fit-limit",
        "off",
        *extra,
    ]


def _structured_argv(*extra: str) -> list[str]:
    """Return the arguments of a structured-output run over the candidate."""
    return [
        "structured-output",
        "--ollama-url",
        "http://127.0.0.1:1",
        "--temperature",
        "0.2",
        "--tag",
        CANDIDATE,
        "--fit-limit",
        "off",
        *extra,
    ]


def test_the_smoke_command_prints_a_table(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """
    Given  a setup that passes
    When   ``verify_model_catalog smoke`` runs
    Then   it prints the setup's line and a table with the result, the requests and the reason
    """
    _install(monkeypatch, _ScriptedChat())

    code, out = _run(capsys, *_smoke_argv(tmp_path))

    assert code == 0
    assert f"smoke {CANDIDATE} (plain, T=0.2, 8192): PASS" in out
    assert "result  requests  seconds  reason" in out
    assert "no sign of a systematic fault; gate 1 decides" in out


def test_the_smoke_command_fails_a_broken_setup(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """
    Given  a setup that fails the cheapest fixture twice
    When   ``verify_model_catalog smoke`` runs
    Then   it exits with code 1 and the table says FAIL with the reason
    """
    unexplained = _Reply(_word_added, notes="")
    _install(monkeypatch, _ScriptedChat({"plain DE": [unexplained, unexplained]}))

    code, out = _run(capsys, *_smoke_argv(tmp_path))

    assert code == 1
    assert "FAIL" in out
    assert "explained 0 of 2 changes, twice" in out


def test_structured_output_skips_the_runs_of_a_failed_smoke(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Given  a setup whose smoke check fails
    When   ``structured-output`` runs without ``--no-smoke``
    Then   the eighteen runs are not sent; a hard failure is a FAIL as it stands, and a soft one
           is "no verdict", because gate 1 tolerates soft failures
    """
    soft = _install(monkeypatch, _ScriptedChat({"plain DE": [_Reply(_word_added, notes="")]}))

    code, out = _run(capsys, *_structured_argv())

    assert code == 1
    assert "skipped: the smoke check failed" in out
    assert f"{CANDIDATE}: NO VERDICT" in out
    assert len(soft.step_one_prompts) == 2

    hard = _install(monkeypatch, _ScriptedChat({"plain DE": [_failing]}))

    code, out = _run(capsys, *_structured_argv())

    assert code == 1
    assert f"{CANDIDATE}: FAIL" in out
    assert len(hard.requests) == 1


def test_an_interrupted_gate_one_run_is_continued_past_its_two_early_soft_failures(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """
    Given  an answers file of a straight run in which the first two runs of one fixture failed
           softly and the third answered, as gate 1 tolerates
    When   ``--continue`` is given that file without ``--force``
    Then   it is not taken for a failed smoke check: the run went on past that fixture, so it is
           continued
    """
    _install(monkeypatch, _ScriptedChat({"plain DE": [_unchanged, _unchanged, _answered]}))
    _run(capsys, *_structured_argv("--no-smoke", "--answers", str(tmp_path)))
    path = next(tmp_path.glob("*.jsonl"))

    _code, out = _run(capsys, *_structured_argv("--continue", str(path)))

    assert "interrupted gate-1 run, continued" in out
    assert "pass --force" not in out


def test_a_smoke_that_stopped_at_a_fixture_still_needs_force(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """
    Given  an answers file of a smoke check that stopped at the first fixture
    When   ``--continue`` is given that file without ``--force``
    Then   it is refused, because nothing in the file went on past the failure
    """
    _install(monkeypatch, _ScriptedChat({"plain DE": [_unchanged]}))
    _run(capsys, *_smoke_argv(tmp_path))
    path = next(tmp_path.glob("*.jsonl"))

    _code, out = _run(capsys, *_structured_argv("--continue", str(path)))

    assert "pass --force to finish it" in out


def test_a_request_that_waited_in_vain_is_not_saved_as_a_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """
    Given  a smoke run whose first request got no first token and whose retry answered
    When   its answers are read
    Then   the file holds the retry's requests as run 2 and no failed request, so gate 1 asks
           run 1 again
    """
    _install(monkeypatch, _ScriptedChat({"plain DE": [_timed_out, _answered]}))
    _run(capsys, *_smoke_argv(tmp_path))
    path = next(tmp_path.glob("*.jsonl"))

    _header, answers = gate1_answers.read_answers(path)

    assert not any(answer.failure for answer in answers)
    plain_de = [
        (answer.fixture, answer.run, answer.step)
        for answer in answers
        if answer.fixture == "plain DE"
    ]
    assert plain_de == [
        ("plain DE", 2, "correct"),
        ("plain DE", 2, "explain"),
        ("plain DE", 2, "unclear"),
    ]


def test_no_smoke_skips_the_stage(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Given  ``--no-smoke``
    When   ``structured-output`` runs
    Then   the smoke check is not run and every fixture is sent straight away
    """
    chat = _install(monkeypatch, _ScriptedChat())

    code, out = _run(capsys, *_structured_argv("--no-smoke"))

    assert code == 0
    assert "smoke " not in out
    assert len(chat.step_one_prompts) == len(FIXTURES) * 3


def test_continue_sends_only_the_runs_the_smoke_did_not(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """
    Given  a smoke run that made run 1 of five fixtures
    When   ``structured-output --continue`` finishes the setup
    Then   it sends the thirteen missing runs, eighteen in all, and the verdict is the same as
           a straight eighteen-run check on the same answers
    """
    chat = _install(monkeypatch, _ScriptedChat())
    _run(capsys, *_smoke_argv(tmp_path))
    path = next(tmp_path.glob("*.jsonl"))
    assert len(chat.step_one_prompts) == len(SMOKE_FIXTURES)
    chat.requests.clear()

    code, out = _run(capsys, *_structured_argv("--continue", str(path)))

    assert code == 0
    assert len(chat.step_one_prompts) == 18 - len(SMOKE_FIXTURES)
    assert "→ PASS" in out
    straight = _install(monkeypatch, _ScriptedChat())
    _code, straight_out = _run(capsys, *_structured_argv("--no-smoke"))
    assert len(straight.step_one_prompts) == 18
    assert f"{CANDIDATE}: PASS" in straight_out


def test_continue_counts_a_retry_as_run_two(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """
    Given  a smoke run in which one fixture failed once and passed on its retry
    When   ``structured-output --continue`` finishes the setup
    Then   that fixture gets one more run and not two, so the setup ends with three runs each
    """
    chat = _install(monkeypatch, _ScriptedChat({"plain DE": [_unchanged, _answered]}))
    _run(capsys, *_smoke_argv(tmp_path))
    path = next(tmp_path.glob("*.jsonl"))
    assert len(chat.step_one_of("plain DE")) == 2
    chat.requests.clear()

    code, _out = _run(capsys, *_structured_argv("--continue", str(path)))

    assert code == 0
    assert len(chat.step_one_of("plain DE")) == 1
    assert len(chat.step_one_prompts) == 18 - 6


def test_continue_refuses_answers_made_under_another_setup(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """
    Given  answers made with the plain request
    When   ``--continue`` is asked for the compact rule
    Then   it refuses the file by name and sends nothing
    """
    chat = _install(monkeypatch, _ScriptedChat())
    _run(capsys, *_smoke_argv(tmp_path, "--compact-json", "off"))
    path = next(tmp_path.glob("*.jsonl"))
    chat.requests.clear()

    code, out = _run(capsys, *_structured_argv("--continue", str(path), "--compact-json", "on"))

    assert code == 2
    assert "the answers were made with --compact-json off, not on" in out
    assert chat.requests == []


def test_continue_finishes_a_failed_smoke_when_asked(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """
    Given  a setup whose smoke check failed softly, twice on one fixture
    When   ``--continue`` runs without ``--force`` and then with it
    Then   the first refuses to finish it and the second sends the rest and gives a verdict
    """
    chat = _install(monkeypatch, _ScriptedChat({"plain DE": [_Reply(_word_added, notes="")]}))
    _run(capsys, *_smoke_argv(tmp_path))
    path = next(tmp_path.glob("*.jsonl"))
    chat.requests.clear()

    code, out = _run(capsys, *_structured_argv("--continue", str(path)))

    assert code == 1
    assert "not continued: the smoke check failed; pass --force to finish it" in out
    assert chat.requests == []

    code, out = _run(capsys, *_structured_argv("--continue", str(path), "--force"))

    assert "continued anyway (--force)" in out
    assert len(chat.step_one_prompts) == 18 - 2
    assert "→ FAIL" in out


def test_continue_does_not_finish_a_hard_smoke_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """
    Given  a setup whose smoke check failed because the request did not come back
    When   ``--continue --force`` runs
    Then   it still refuses: a second try cannot cure that failure, so it is a verdict
    """
    chat = _install(monkeypatch, _ScriptedChat({"plain DE": [_failing]}))
    _run(capsys, *_smoke_argv(tmp_path))
    path = next(tmp_path.glob("*.jsonl"))
    chat.requests.clear()

    code, out = _run(capsys, *_structured_argv("--continue", str(path), "--force"))

    assert code == 1
    assert "not continued: a second try cannot cure this failure" in out
    assert chat.requests == []
