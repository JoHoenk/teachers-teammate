"""Unit tests for exchange T (``application/engines/_text_first.py``)."""

from __future__ import annotations

import json
import logging

import pytest

from teachers_teammate.domain.context_budget import ContextBudget, answers_with_the_same_text
from teachers_teammate.domain.correction_prompts import (
    CORRECT_SYSTEM,
    EXPLAIN_SYSTEM,
    correct_system,
)
from teachers_teammate.domain.engine_specs import CORRECT, CORRECTIONS_ONLY, EXPLAIN, FULL_REVIEW
from teachers_teammate.domain.request_profile import RequestProfile, StepProfile
from teachers_teammate.application.engines import (
    APP_EXCHANGES,
    ProofreadContext,
    TextFirstExchange,
    exchange_identity,
)
from teachers_teammate.messages import (
    added_text_warning,
    context_truncated,
    correct_failed,
    correction_failed,
    detail,
    explanations_missing,
    framing_warning,
    left_out,
    left_out_one,
    lost_text_warning,
    unclear_failed,
)
from teachers_teammate.application.engines._text_first import EXPLAIN_EDITS_CHARS
from tests.fakes.fake_port import FakePort, answer, cut_off, explain, invalid, transport
from teachers_teammate.infrastructure.ocr_formats import OcrOutputPostprocessor

NOTATION = OcrOutputPostprocessor()
"""The notation reader a run reads a model's answer with."""

SOURCE = "Ich habe ein grosse Hund. Er ist nett."
CORRECTED = "Ich habe einen großen Hund. Er ist nett."


LONG_SOURCE = "Ich habe ein grosse Hund. Er ist nett und spielt gern im Garten mit meinem Bruder."
LONG_CORRECTED = (
    "Ich habe einen großen Hund. Er ist nett und spielt gern im Garten mit meinem Bruder."
)


SHORT_CUTS_SOURCE = (
    "Heute gehe ich mit meinem kleinen Bruder und unserer Oma in den grossen Park. "
    "Dort spielen wir Fussball und essen danach zusammen ein leckeres Eis."
)
SHORT_CUTS_ANSWER = (
    "Heute gehe ich mit meinem Bruder in den grossen Park. "
    "Dort spielen wir Fussball und essen ein Eis."
)
"""A text and an answer that cuts a few words in four places: 18 of 25 words, no long stretch."""


def _unclear(*quotes: str) -> str:
    """Return an unclear answer as JSON, one expression per quote."""
    return json.dumps(
        {
            "unclear": [
                {
                    "quote": quote,
                    "why": "Der Leser kann es nicht wissen.",
                    "suggestion": "Klarer formulieren.",
                    "determinable": False,
                }
                for quote in quotes
            ]
        }
    )


def _ctx(**overrides: object) -> ProofreadContext:
    """Return the context of a German B1 text, with *overrides* applied."""
    values: dict[str, object] = {"language": "German", "level": "B1", "text_format": "plain"}
    values.update(overrides)
    return ProofreadContext(**values)  # ty: ignore[invalid-argument-type]


def test_a_corrected_text_gets_one_explained_edit() -> None:
    """
    Given  a text with one mistake and a model that corrects and explains it
    When   the exchange proofreads the text
    Then   the corrected text is stored and the edit carries its explanation
    """
    port = FakePort(
        answer(CORRECTED),
        answer(explain((1, "grammar", "Der Akkusativ nach 'haben'."))),
        answer(_unclear()),
    )

    result = TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx())

    assert result.text == CORRECTED
    assert result.failed is False
    assert result.review is not None
    assert [note.id for note in result.review.edits] == [1]
    assert result.review.edits[0].explanation == "Der Akkusativ nach 'haben'."
    assert result.review.edits[0].category == "grammar"


def test_every_step_leaves_a_report() -> None:
    """
    Given  a text that needs all three steps
    When   the exchange proofreads it
    Then   one report per request names its step
    """
    port = FakePort(answer(CORRECTED), answer(explain((1, "grammar", "x"))), answer(_unclear()))

    result = TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx())

    assert [report.step for report in result.reports] == ["correct", "explain", "unclear"]


def test_a_corrected_text_made_earlier_gets_the_review_a_proofreading_gives() -> None:
    """
    Given  a text, the corrected text step ① made of it, and the same answers to steps ② and ③
    When   the exchange reviews that corrected text, and proofreads the text with step ① answering it
    Then   the review sends no step ① and gives the same text and review as the proofreading
    """
    notes, unclear = explain((1, "grammar", "Der Akkusativ.")), _unclear("Er ist nett.")
    review_port = FakePort(answer(notes), answer(unclear))

    reviewed = TextFirstExchange(review_port, notation=NOTATION).review(SOURCE, CORRECTED, _ctx())
    proofread = TextFirstExchange(
        FakePort(answer(CORRECTED), answer(notes), answer(unclear)), notation=NOTATION
    ).proofread(SOURCE, _ctx())

    assert [request.step for request in review_port.requests] == ["explain", "unclear"]
    assert (reviewed.text, reviewed.review) == (proofread.text, proofread.review)


def test_a_text_without_edits_is_not_explained() -> None:
    """
    Given  a text the model leaves unchanged
    When   the exchange proofreads it
    Then   step ② is not sent, because there is nothing to explain
    """
    port = FakePort(answer(SOURCE), answer(_unclear()))

    result = TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx())

    assert [request.step for request in port.requests] == ["correct", "unclear"]
    assert result.review is not None
    assert result.review.edits == ()


def test_a_cut_off_correction_fails_the_file() -> None:
    """
    Given  a model whose correction is cut off
    When   the exchange proofreads the text
    Then   the file fails and the source text is kept
    """
    port = FakePort(cut_off())

    result = TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx())

    assert result.failed is True
    assert result.text == SOURCE
    assert result.review is None


def test_an_online_answer_cut_off_at_its_limit_fails_the_file() -> None:
    """
    Given  an online provider whose text-mode answer the output limit cut off
    When   the exchange proofreads the text
    Then   no half answer is stored: the file fails and keeps the source text
    """
    from langchain_core.language_models.fake_chat_models import (  # noqa: PLC0415
        FakeMessagesListChatModel,
    )
    from langchain_core.messages import AIMessage  # noqa: PLC0415

    from teachers_teammate.messages import context_truncated  # noqa: PLC0415
    from teachers_teammate.infrastructure.proofreading.langchain_port import (  # noqa: PLC0415
        LangChainPort,
    )

    cut_off_answer = AIMessage(
        content=CORRECTED[:10], response_metadata={"finish_reason": "length"}
    )
    port = LangChainPort(FakeMessagesListChatModel(responses=[cut_off_answer]))

    result = TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx())

    assert result.failed is True
    assert result.text == SOURCE
    assert result.review is None
    assert result.warnings == (context_truncated(),)


def test_an_unreachable_server_fails_the_file() -> None:
    """
    Given  a server that cannot be reached
    When   the exchange proofreads the text
    Then   the file fails with the warning of the request
    """
    port = FakePort(transport(detail("connection refused")))

    result = TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx())

    assert result.failed is True
    assert result.warnings == (correction_failed(detail("connection refused")),)


def test_a_lead_in_is_asked_for_once_more() -> None:
    """
    Given  a model that first writes a lead-in and then answers with the text
    When   the exchange proofreads the text
    Then   the second answer is used and the file is corrected
    """
    port = FakePort(
        answer(f"Hier ist der korrigierte Text:\n\n{CORRECTED}"),
        answer(CORRECTED),
        answer(explain((1, "grammar", "x"))),
        answer(_unclear()),
    )

    result = TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx())

    assert result.failed is False
    assert result.text == CORRECTED
    assert [request.step for request in port.requests].count("correct") == 2


def test_a_lead_in_twice_fails_the_file() -> None:
    """
    Given  a model that writes a lead-in twice
    When   the exchange proofreads the text
    Then   the file fails, because a remark must never be stored in the text
    """
    framed = f"Hier ist der korrigierte Text:\n\n{CORRECTED}"
    port = FakePort(answer(framed), answer(framed))

    result = TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx())

    assert result.failed is True
    assert result.warnings == (framing_warning(),)


def test_a_dropped_paragraph_is_asked_for_once_more() -> None:
    """
    Given  a model that first answers with the end of the text missing and then with the whole text
    When   the exchange proofreads the text
    Then   the second answer is used and the file is corrected
    """
    port = FakePort(
        answer("Ich habe einen großen Hund."),
        answer(LONG_CORRECTED),
        answer(explain((1, "grammar", "x"))),
        answer(_unclear()),
    )

    result = TextFirstExchange(port, notation=NOTATION).proofread(LONG_SOURCE, _ctx())

    assert result.failed is False
    assert result.text == LONG_CORRECTED
    assert [request.step for request in port.requests].count("correct") == 2


def test_a_dropped_paragraph_twice_is_put_back_and_the_file_is_stored() -> None:
    """
    Given  a model that answers twice with the end of the text missing
    When   the exchange proofreads the text
    Then   the stretch it left out is put back from the student's text, the rest of the answer is
           kept, the file is stored with a warning that counts the words, and the review lists the
           stretch as an item that was left out
    """
    short = "Ich habe einen großen Hund."
    port = FakePort(
        answer(short),
        answer(short),
        answer(explain((1, "grammar", "x"))),
        answer(_unclear()),
    )

    result = TextFirstExchange(port, notation=NOTATION).proofread(LONG_SOURCE, _ctx())

    assert result.failed is False
    assert result.text == LONG_CORRECTED
    assert result.left_out == 1
    assert left_out_one(11) in result.warnings
    assert result.review is not None
    [note] = [note for note in result.review.unclear if note.left_out]
    assert note.expression == "Er ist nett und spielt gern im Garten mit meinem Bruder."
    assert LONG_SOURCE[note.raw_start : note.raw_end] == note.expression
    assert [edit.id for edit in result.review.edits] == [1]


def test_several_stretches_left_out_are_counted_in_one_warning() -> None:
    """
    Given  a text of three sentences and a model that leaves out the first and the last twice
    When   the exchange proofreads the text
    Then   both stretches are put back and the warning says two passages and their words
    """
    first = "Gestern war ich mit meiner ganzen Familie im Zoo und wir haben viele Tiere gesehen."
    middle = "Der Hund bellt laut."
    last = "Am Abend sind wir müde nach Hause gefahren und haben sofort tief geschlafen."
    source = f"{first} {middle} {last}"
    port = FakePort(
        answer(middle),
        answer(middle),
        answer(explain()),
        answer(_unclear()),
    )

    result = TextFirstExchange(port, notation=NOTATION).proofread(source, _ctx())

    assert result.failed is False
    assert result.text == source
    assert result.left_out == 2
    assert left_out(2, 28) in result.warnings
    assert result.review is not None
    assert [note.expression for note in result.review.unclear if note.left_out] == [first, last]


def test_a_cut_too_short_to_repair_still_fails_the_file() -> None:
    """
    Given  a model that drops a few words in two places, in a text where that is over a fifth of
           the words, twice
    When   the exchange proofreads the text
    Then   no stretch is long enough to be put back, so the file fails with the dropped-text
           warning and the source is kept
    """
    port = FakePort(answer(SHORT_CUTS_ANSWER), answer(SHORT_CUTS_ANSWER))

    result = TextFirstExchange(port, notation=NOTATION).proofread(SHORT_CUTS_SOURCE, _ctx())

    assert result.failed is True
    assert result.text == SHORT_CUTS_SOURCE
    assert result.warnings == (lost_text_warning(),)


def test_a_text_that_is_whole_after_the_repair_is_not_asked_about_again() -> None:
    """
    Given  a model that leaves out the end twice
    When   the exchange proofreads the text with corrections only
    Then   the stretch is put back and the file is stored with the warning, without a review
    """
    short = "Ich habe einen großen Hund."
    port = FakePort(answer(short), answer(short))

    result = TextFirstExchange(port, notation=NOTATION).proofread(
        LONG_SOURCE, _ctx(steps=CORRECTIONS_ONLY)
    )

    assert result.failed is False
    assert result.review is None
    assert result.text == LONG_CORRECTED
    assert result.left_out == 1


def test_a_rejected_answer_leaves_its_measurement_in_its_report(caplog) -> None:
    """
    Given  a model that answers twice with a few words cut in four places
    When   the exchange proofreads the text
    Then   the report of each rejected answer holds the words sent and returned, the longest cut
           and the rule that fired; the log says it with numbers only, and the rejected text is
           written nowhere
    """
    port = FakePort(answer(SHORT_CUTS_ANSWER), answer(SHORT_CUTS_ANSWER))

    with caplog.at_level(logging.DEBUG):
        result = TextFirstExchange(port, notation=NOTATION).proofread(SHORT_CUTS_SOURCE, _ctx())

    rejected = [report for report in result.reports if report.counters]
    assert len(rejected) == 2
    for report in rejected:
        assert report.step == "correct"
        assert report.counters["words_in"] == 25
        assert report.counters["words_out"] == 18
        assert report.counters["cut_run"] < 8
        assert report.counters["rule_ratio_lost"] == 1
        assert report.counters["rule_run_lost"] == 0
        assert report.counters["rule_added"] == 0
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2
    assert "words_in=25" in warnings[0].getMessage()
    assert SHORT_CUTS_ANSWER not in warnings[0].getMessage()
    assert not any(SHORT_CUTS_ANSWER in r.getMessage() for r in caplog.records)


def test_an_accepted_answer_leaves_no_counters() -> None:
    """
    Given  a model that answers well the first time
    When   the exchange proofreads the text
    Then   no report carries the detector's counters
    """
    port = FakePort(answer(CORRECTED), answer(explain((1, "grammar", "x"))), answer(_unclear()))

    result = TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx())

    assert all(not report.counters for report in result.reports)


def test_a_first_answer_that_is_rejected_and_a_second_that_is_good_counts_only_the_first() -> None:
    """
    Given  a model that drops the end once and then answers with the whole text
    When   the exchange proofreads the text
    Then   only the first answer's report holds counters
    """
    port = FakePort(
        answer("Ich habe einen großen Hund."),
        answer(LONG_CORRECTED),
        answer(explain((1, "grammar", "x"))),
        answer(_unclear()),
    )

    result = TextFirstExchange(port, notation=NOTATION).proofread(LONG_SOURCE, _ctx())

    corrects = [report for report in result.reports if report.step == "correct"]
    assert [bool(report.counters) for report in corrects] == [True, False]


def test_text_the_model_added_twice_fails_the_file_with_its_own_warning() -> None:
    """
    Given  a model that answers twice with the text and a sentence of its own in the middle
    When   the exchange proofreads the text
    Then   the file fails, and the warning says text was added, not that text was dropped
    """
    padded = LONG_CORRECTED.replace(
        "Er ist nett", "Er ist nett. Der Hund heißt Bello und ist drei Jahre alt. Er ist nett"
    )
    port = FakePort(answer(padded), answer(padded))

    result = TextFirstExchange(port, notation=NOTATION).proofread(LONG_SOURCE, _ctx())

    assert result.failed is True
    assert result.warnings == (added_text_warning(),)


def test_a_short_text_that_gains_a_full_stop_is_not_a_dropped_or_added_text() -> None:
    """
    Given  a three-word text and a model that answers with a capital letter and a full stop
    When   the exchange proofreads the text
    Then   the answer is used at once, without a second request for step ①
    """
    port = FakePort(
        answer("Ich bin müde."), answer(explain((1, "grammar", "x"))), answer(_unclear())
    )

    result = TextFirstExchange(port, notation=NOTATION).proofread("ich bin müde", _ctx())

    assert result.failed is False
    assert result.text == "Ich bin müde."
    assert [request.step for request in port.requests].count("correct") == 1


def test_an_unusable_explanation_only_warns() -> None:
    """
    Given  a model whose explain answer is not valid JSON twice
    When   the exchange proofreads the text
    Then   the text is corrected, the edit stays unexplained and the file does not fail
    """
    port = FakePort(
        answer(CORRECTED),
        invalid("not json"),
        invalid("still not json"),
        answer(_unclear()),
    )

    result = TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx())

    assert result.failed is False
    assert result.text == CORRECTED
    assert explanations_missing() in result.warnings
    assert result.review is not None
    assert result.review.edits[0].explanation == ""


def test_a_missing_note_is_asked_for_once_more() -> None:
    """
    Given  a correction with two edits and an answer that explains only the first
    When   the exchange proofreads the text
    Then   a second explain request asks for the missing id alone
    """
    source = "Ich habe ein grosse Hund. Er hat ein klein Katze."
    corrected = "Ich habe einen großen Hund. Er hat eine kleine Katze."
    port = FakePort(
        answer(corrected),
        answer(explain((1, "grammar", "x"))),
        answer(explain((2, "grammar", "y"))),
        answer(_unclear()),
    )

    result = TextFirstExchange(port, notation=NOTATION).proofread(source, _ctx())

    asked = [request for request in port.requests if request.step == "explain"]
    assert len(asked) == 2
    assert result.review is not None
    assert [note.explanation for note in result.review.edits] == ["x", "y"]


def test_step_three_can_be_switched_off() -> None:
    """
    Given  a proofreading that asks for steps ① and ② only
    When   the exchange proofreads the text
    Then   step ③ is not sent and the review has no unclear list
    """
    port = FakePort(answer(CORRECTED), answer(explain((1, "grammar", "x"))))

    result = TextFirstExchange(port, notation=NOTATION).proofread(
        SOURCE, _ctx(steps=(CORRECT, EXPLAIN))
    )

    assert [request.step for request in port.requests] == ["correct", "explain"]
    assert result.review is not None
    assert result.review.unclear == ()


@pytest.mark.criterion("AI_Proofreading_Correction_Corrects_Explains_And_Lists_Unclear")
def test_an_unclear_expression_is_anchored_on_the_students_text() -> None:
    """
    Given  a model that quotes the corrected text
    When   the exchange proofreads the text
    Then   the unclear span points at the same words in the student's text
    """
    port = FakePort(
        answer(CORRECTED),
        answer(explain((1, "grammar", "x"))),
        answer(_unclear("Er ist nett.")),
    )

    result = TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx())

    assert result.review is not None
    note = result.review.unclear[0]
    assert SOURCE[note.raw_start : note.raw_end] == "Er ist nett."
    assert note.is_suggestion is True


def test_an_unclear_expression_on_an_edit_is_dropped() -> None:
    """
    Given  a model that flags words the correction changed
    When   the exchange proofreads the text
    Then   the flag is dropped, because the edit already says what is wrong there
    """
    port = FakePort(
        answer(CORRECTED),
        answer(explain((1, "grammar", "x"))),
        answer(_unclear("einen großen Hund")),
    )

    result = TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx())

    assert result.review is not None
    assert result.review.unclear == ()


def test_an_unusable_unclear_answer_only_warns() -> None:
    """
    Given  a model whose unclear answer is not valid JSON twice
    When   the exchange proofreads the text
    Then   the text is corrected and the file does not fail
    """
    port = FakePort(
        answer(CORRECTED), answer(explain((1, "grammar", "x"))), invalid("nope"), invalid("nope")
    )

    result = TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx())

    assert result.failed is False
    assert unclear_failed() in result.warnings


def test_markdown_marks_and_crossed_out_words_survive() -> None:
    """
    Given  a Markdown text with a heading, a crossed-out word and a bold word
    When   the exchange proofreads it
    Then   the stored text keeps the heading, the crossed-out word and the bold mark
    """
    source = "## Mein Tag\n\nIch ~~gehe~~ ging **nach** Hause."
    port = FakePort(
        answer("Mein Tag\n\nIch ging nach Hause."),
        answer(_unclear()),
    )

    result = TextFirstExchange(port, notation=NOTATION).proofread(
        source, _ctx(text_format="markdown")
    )

    assert result.text == source
    assert result.failed is False


def test_the_request_carries_the_notes_and_the_parameters() -> None:
    """
    Given  teacher notes and a level
    When   the exchange proofreads the text
    Then   the first request names the language, the level and the notes
    """
    port = FakePort(answer(SOURCE), answer(_unclear()))

    TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx(teacher_notes="Klasse 7b"))

    user = port.requests[0].user
    assert "Text language: German" in user
    assert "CEFR level of the student: B1" in user
    assert "Klasse 7b" in user


def test_each_step_is_sent_at_its_own_temperature() -> None:
    """
    Given  a profile with a different temperature per step
    When   the exchange proofreads the text
    Then   every request carries the temperature of its own step
    """
    profile = RequestProfile(
        correct=StepProfile(temperature=0.1),
        explain=StepProfile(temperature=0.2),
        unclear=StepProfile(temperature=0.3),
    )
    port = FakePort(answer(CORRECTED), answer(explain((1, "grammar", "x"))), answer(_unclear()))

    TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx(profile=profile))

    assert [request.temperature for request in port.requests] == [0.1, 0.2, 0.3]


def test_a_provider_with_its_own_window_has_no_text_limit() -> None:
    """
    Given  a port that manages its own context window
    When   the exchange is asked how much text one request carries
    Then   there is no limit
    """
    assert TextFirstExchange(FakePort(), notation=NOTATION).max_text_chars(_ctx()) is None


def test_a_local_window_gives_a_text_limit() -> None:
    """
    Given  a port with a context window
    When   the exchange is asked how much text one request carries
    Then   the limit is a positive number of characters
    """
    exchange = TextFirstExchange(FakePort(window=ContextBudget(8192)), notation=NOTATION)

    limit = exchange.max_text_chars(_ctx())

    assert limit is not None
    assert 0 < limit < 8192 * 4


def test_a_text_of_the_limit_passes_the_request_check_of_every_step() -> None:
    """
    Given  a port with an 8192-token window and a text exactly as long as the exchange's limit
    When   the requests of the three steps are sized the way the client checks them
    Then   none is refused: step ① and ③ carry the text once, step ② twice next to its edit list
    """
    window = ContextBudget(8192)
    exchange = TextFirstExchange(FakePort(window=window), notation=NOTATION)
    limit = exchange.max_text_chars(_ctx())
    assert limit is not None
    text = "a" * limit
    allowance = answers_with_the_same_text(8192)

    correct = exchange._correct_request(text, _ctx())
    unclear = exchange._unclear_request(text, _ctx())
    explain = len(EXPLAIN_SYSTEM) + len(exchange._explain_head(_ctx(), text + text))

    assert window.request_fits(len(correct.system) + len(correct.user), answer_tokens=allowance)
    assert window.request_fits(len(unclear.system) + len(unclear.user), answer_tokens=allowance)
    assert window.request_fits(explain + EXPLAIN_EDITS_CHARS, answer_tokens=allowance)


def test_the_cost_model_names_the_three_steps() -> None:
    """
    Given  the exchange
    When   its cost model is read
    Then   every step has a request count and an answer length
    """
    cost = TextFirstExchange(FakePort(), notation=NOTATION).cost_model()

    assert set(cost.requests_per_page) == {"correct", "explain", "unclear"}
    assert set(cost.answers) == {"correct", "explain", "unclear"}


def test_an_empty_correction_fails_the_file() -> None:
    """
    Given  a model that answers with nothing at all
    When   the exchange proofreads the text
    Then   the file fails, because an empty answer must never replace the student's text
    """
    port = FakePort(answer(""))

    result = TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx())

    assert result.failed is True
    assert result.text == SOURCE
    assert result.warnings == (correct_failed(),)


def test_the_sampling_values_of_a_step_reach_its_request_only() -> None:
    """
    Given  a profile with sampling values on step one and on step two, and none on step three
    When   the exchange proofreads the text
    Then   every request carries the values of its own step and no other
    """
    profile = RequestProfile(
        correct=StepProfile(options=(("presence_penalty", 0.0),)),
        explain=StepProfile(options=(("top_k", 20.0),)),
    )
    port = FakePort(answer(CORRECTED), answer(explain((1, "grammar", "x"))), answer(_unclear()))

    TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx(profile=profile))

    assert [request.options for request in port.requests] == [
        (("presence_penalty", 0.0),),
        (("top_k", 20.0),),
        (),
    ]


def test_step_one_sends_the_prompt_variant_of_its_profile_and_no_other_step_does() -> None:
    """
    Given  a profile that names a prompt variant for step one, and the default profile
    When   the exchange proofreads the text with each
    Then   step one's system prompt is the variant's, or the standard one without a variant, and
           steps two and three keep their own prompts
    """
    profile = RequestProfile(correct=StepProfile(prompt="find"))
    port = FakePort(answer(CORRECTED), answer(explain((1, "grammar", "x"))), answer(_unclear()))

    TextFirstExchange(port, notation=NOTATION).proofread(SOURCE, _ctx(profile=profile))

    assert port.requests[0].system == correct_system("find")
    assert port.requests[0].system != CORRECT_SYSTEM
    assert port.requests[1].system == EXPLAIN_SYSTEM

    plain = FakePort(answer(CORRECTED), answer(explain((1, "grammar", "x"))), answer(_unclear()))
    TextFirstExchange(plain, notation=NOTATION).proofread(SOURCE, _ctx())

    assert plain.requests[0].system == CORRECT_SYSTEM


def test_a_stored_proofreading_is_still_found_after_the_exchange_was_renamed() -> None:
    """
    Given  the text-first exchange, by whatever name its module and class carry
    When   the identity of its requests is taken for the cache key
    Then   it still starts at ``T``, so proofreading stored before the rename is reused instead of
           being read again
    """
    identity = exchange_identity(RequestProfile(), steps=FULL_REVIEW, exchanges=APP_EXCHANGES)

    assert identity.split("|")[0] == "T"
