"""Tests of gate 1 beyond the single request: the saved-answers file and continuing a run."""

from __future__ import annotations

import json
from typing import Any

import pytest

from teachers_teammate.domain.teacher_work import text_identity
from tools.evaluation.checks import gate1_answers, gate_one
from tools.evaluation.checks.check_rule import Verdict
from tools.evaluation.checks.structured_check import fixture_named, sent_for
from tools.evaluation.core.modes import Exchange
from tools.evaluation.run import protocol


def _header(**overrides) -> gate1_answers.Header:
    """Return the header of an answers file made with the current protocol."""
    values: dict[str, Any] = {
        "date": "2026-11-12T10:00:00Z",
        "eval_version": protocol.current_stamp().eval_version,
        "fingerprint": protocol.fingerprint_sha256(),
        "num_ctx": 8192,
        "temperature": None,
        "tool_commit": "abc1234",
        "ollama_version": "0.40.15",
        "compact_json": "off",
        "exchange": Exchange.TEXT_FIRST.value,
    }
    values.update(overrides)
    return gate1_answers.Header(**values)


def _answer_json(**profile) -> dict:
    """Return the JSON line of one saved answer with the given request profile."""
    return {
        "tag": "m",
        "digest": "sha256:1",
        "fixture": "plain DE",
        "text_sha256": "0" * 64,
        "round": 1,
        "run": 1,
        "too_long": False,
        "done_reason": "stop",
        "prompt_eval_count": 1,
        "eval_count": 1,
        "seconds": 1.0,
        "answer": "{}",
        "verdict": "",
        "step": "explain",
        "failure": "",
        "valid": True,
        "timed_out": False,
        "deadline_hit": False,
        "request_profile": profile,
    }


def _saved(step: str, answer: str, *, sha: str, failure: str = "") -> gate1_answers.Answer:
    """Return the saved line of one request of a run at temperature 0.2."""
    return gate1_answers.Answer(
        tag="m",
        digest="sha256:1",
        fixture="plain DE",
        text_sha256=sha,
        round=1,
        run=1,
        too_long=False,
        done_reason="length" if failure else "stop",
        prompt_eval_count=1,
        eval_count=1,
        seconds=1.0,
        answer=answer,
        verdict="",
        step=step,
        failure=failure,
        request_profile={"temperature": 0.2},
    )


def test_a_header_keeps_the_compact_json_choice_as_a_word() -> None:
    """
    Given  a header made for ``--compact-json on``
    When   it is written and read back
    Then   the choice is the word "on", not a boolean
    """
    header = _header(compact_json="on")

    assert gate1_answers.Header.from_json(header.to_json()).compact_json == "on"


def test_a_header_names_the_exchange_its_answers_were_made_by() -> None:
    """
    Given  a header of a text-first run
    When   it is written and read back
    Then   it names the exchange, so an answer is never judged as another exchange's
    """
    header = _header()

    assert gate1_answers.Header.from_json(header.to_json()).exchange == "text-first"


def test_a_header_of_the_older_layout_is_read_as_the_word_it_held() -> None:
    """
    Given  a header of the older layout, which kept the choice inside ``request_profile``
    When   it is read
    Then   the choice is that word; a header without any is "off"
    """
    data = _header().to_json()
    del data["compact_json"]

    assert (
        gate1_answers.Header.from_json(
            {**data, "request_profile": {"compact_json": "on"}}
        ).compact_json
        == "on"
    )
    assert gate1_answers.Header.from_json(data).compact_json == "off"


def test_a_header_that_says_catalog_is_read_as_off() -> None:
    """
    Given  a header that records "catalog", each model's own choice
    When   it is read
    Then   the choice is "off", so its run can be continued
    """
    data = {**_header().to_json(), "compact_json": "catalog"}

    assert gate1_answers.Header.from_json(data).compact_json == "off"


def test_a_header_with_an_unknown_choice_is_refused() -> None:
    """
    Given  a header whose compact_json is not on or off
    When   it is read
    Then   it is refused, so a word cannot be mistaken for anything else
    """
    data = {**_header().to_json(), "compact_json": "maybe"}

    with pytest.raises(ValueError, match="compact_json"):
        gate1_answers.Header.from_json(data)


def test_an_answer_with_a_word_where_a_boolean_belongs_is_refused() -> None:
    """
    Given  an answer whose request profile holds the header's word "off" as compact_json
    When   it is read
    Then   it is refused: bool("off") is True, so it would silently read as the compact rule
    """
    with pytest.raises(ValueError, match="compact_json"):
        gate1_answers.Answer.from_json(_answer_json(compact_json="off", temperature=0.2))

    answer = gate1_answers.Answer.from_json(_answer_json(compact_json=False, temperature=0.2))
    assert answer.compact_json is False


def test_an_answer_keeps_which_step_of_the_run_it_is() -> None:
    """
    Given  the line of one request of a run: its step, how it ended and whether it validated
    When   it is written and read back
    Then   all of it comes back, so a run is replayed as the exchange made it
    """
    answer = gate1_answers.Answer.from_json(
        {
            **_answer_json(),
            "step": "correct",
            "failure": "truncated",
            "valid": None,
            "timed_out": True,
            "deadline_hit": True,
        }
    )

    assert (answer.step, answer.failure, answer.valid) == ("correct", "truncated", None)
    assert (answer.timed_out, answer.deadline_hit) == (True, True)
    written = gate1_answers.Answer.from_json(answer.to_json())
    assert written == answer


def test_the_answers_of_the_current_request_can_be_continued() -> None:
    """
    Given  a header made with the current protocol and the same settings
    When   the continue check runs
    Then   there is no problem
    """
    assert (
        gate_one.continue_problem(_header(), num_ctx=None, temperature=None, compact_json="off")
        is None
    )


def test_the_saved_requests_of_a_run_are_replayed_through_the_exchange() -> None:
    """
    Given  the saved lines of one run: a step ① that ran away, the one that answered, ② and ③
    When   the saved answers are judged again
    Then   the run is replayed as the exchange made it and counted as cut off once
    """
    sent = sent_for(fixture_named("plain DE"), num_ctx=8192, temperature=0.2)
    sha = text_identity(sent.sent_text.text)
    note = {"id": 1, "category": "punctuation", "explanation": "Das Zeichen fehlt."}
    saved = [
        _saved("correct", "", sha=sha, failure="truncated"),
        _saved("correct", f"{sent.sent_text.text}!", sha=sha),
        _saved("explain", json.dumps({"edits": [note]}, ensure_ascii=False), sha=sha),
        _saved("unclear", json.dumps({"unclear": []}), sha=sha),
    ]

    runs = gate_one.judge_saved("m", saved, _header())

    assert len(runs) == 1
    assert runs[0].verdict is Verdict.CUT_OFF_ONCE
    assert runs[0].first_try is not None


@pytest.mark.parametrize(
    ("overrides", "asked", "reason"),
    [
        ({"fingerprint": "f" * 64}, {}, "fingerprint"),
        ({"exchange": Exchange.ONE_REQUEST_TEXT.value}, {}, "exchange"),
        ({}, {"num_ctx": 16384}, "num_ctx"),
        ({"temperature": 0.2}, {"temperature": 0.7}, "temperature"),
        ({"compact_json": "on"}, {"compact_json": "off"}, "compact-json"),
    ],
)
def test_answers_of_another_request_are_not_continued(overrides, asked, reason) -> None:
    """
    Given  a header that differs from this invocation in one thing that decides the request
    When   the continue check runs
    Then   it names that thing and refuses
    """
    settings = {"num_ctx": None, "temperature": None, "compact_json": "off", **asked}

    problem = gate_one.continue_problem(_header(**overrides), **settings)

    assert problem is not None and reason in problem
