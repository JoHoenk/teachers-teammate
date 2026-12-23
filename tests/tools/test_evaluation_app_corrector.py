"""Tests of the proofreading the tools measure: the app's own, asked for a setup.

The tools build no corrector of their own.  :func:`~.app_corrector.proofreader_factory` turns a
setup into the spec it names and asks the engines for that spec, so what a tool measures is the
request a teacher's run sends: the same exchange, the same chunking, the same connection.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from typing import cast

import pytest

from teachers_teammate.application.engines import ChunkingCorrector
from teachers_teammate.application.ports import Corrector
from teachers_teammate.domain.context_budget import BASE_NUM_CTX
from teachers_teammate.domain.request_profile import DEFAULT_REQUEST_PROFILE, RequestProfile
from teachers_teammate.exceptions import OllamaUnreachableError, StageError, StageErrorKind
from teachers_teammate.messages import cannot_connect, detail
from teachers_teammate.infrastructure.ollama_client import OllamaClient
from teachers_teammate.infrastructure.ollama_request import ChatStats
from teachers_teammate.infrastructure.model_files import ModelStore
from teachers_teammate.infrastructure.speed_store import FileSpeedStore
from teachers_teammate.texts import run as run_text
from teachers_teammate.tool_composition import tool_connections, tool_engines
from tools.evaluation.run.app_corrector import ENGINE_EXCHANGES
from tests.conftest import make_config, text_engines
from tools.evaluation.core.modes import ALL_STEPS, Exchange, Step
from tools.evaluation.run.app_corrector import (
    EngineCorrector,
    pieces_of,
    proofread_spec_for,
    proofreader_factory,
    steps_that_run,
)


#: A short German text with one mistake, as a teacher's file reads.
_TEXT = "Anna Weber hat ein grosse Hund. Er ist nett."


class _RecordingClient(OllamaClient):
    """An Ollama client that answers every step of the exchange and keeps what was sent."""

    def __init__(self) -> None:
        super().__init__("http://recorded.invalid")
        self.requests: list[dict] = []

    def chat_with_stats(  # noqa: PLR0913  # the keyword shape of the client it replaces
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
        """Keep the request and answer it in the shape it asks for."""
        del model, images, timeout, total_timeout
        self.requests.append(
            {
                "step": "structured" if format else "text",
                "system": system,
                "prompt": prompt,
                "format": None if format is None else "schema",
                "options": options,
                "think": think,
            }
        )
        if format is None:
            marker = "Text:\n\n"
            return prompt.split(marker, 1)[-1], ChatStats()
        if "unclear" in str(format):
            return '{"unclear": []}', ChatStats()
        return '{"edits": []}', ChatStats()


def _corrector(
    exchange: Exchange,
    steps: tuple[Step, ...],
    *,
    client: OllamaClient,
    num_ctx: int = BASE_NUM_CTX,
    profile: RequestProfile = DEFAULT_REQUEST_PROFILE,
) -> Corrector:
    """Return the tools' corrector for one setup, sending through *client*."""
    engines = tool_engines(
        "http://x", exchanges=ENGINE_EXCHANGES, client=client, timeout=5.0, window=num_ctx
    )
    return proofreader_factory(
        engines, exchange=exchange, steps=steps, profile=profile, num_ctx=num_ctx
    )("gemma4:e4b", 0.2)


@pytest.mark.use_case("Model_Eval_Comparison")
def test_the_tools_corrector_sends_the_apps_requests() -> None:
    """
    Given  one setup, and a recording client both the tools' corrector and the app's proofreader
           send through
    When   the same text is proofread by each
    Then   the requests are the same, message for message and option for option, so a change of
           how a run asks (a new decorator, another exchange, another window) cannot leave the
           tools measuring something else
    """
    client = _RecordingClient()
    engines = tool_engines(
        "http://x", exchanges=ENGINE_EXCHANGES, client=cast(OllamaClient, client), timeout=5.0
    )
    spec = replace(
        proofread_spec_for(
            Exchange.TEXT_FIRST,
            ALL_STEPS,
            model="gemma4:e4b",
            temperature=0.2,
            profile=DEFAULT_REQUEST_PROFILE,
        ),
        language="German",
    )
    tools = proofreader_factory(
        engines, exchange=Exchange.TEXT_FIRST, steps=ALL_STEPS, profile=DEFAULT_REQUEST_PROFILE
    )("gemma4:e4b", 0.2)

    assert isinstance(tools, EngineCorrector)
    tools.correct(_TEXT, "German", text_format="plain")
    sent_by_tools, client.requests = client.requests, []
    engines.proofreader(spec)(_TEXT, "plain")

    assert sent_by_tools
    assert sent_by_tools == client.requests


@pytest.mark.use_case("Model_Eval_Comparison")
def test_the_tools_open_an_online_model_without_a_key() -> None:
    """
    Given  the tools' connections, which hold no key of their own
    When   a connection to an online provider is opened
    Then   its chat model is built with the model, the temperature and an empty key, so a tool
           measures the app's own request and sends none
    """
    import sys  # noqa: PLC0415
    from types import ModuleType  # noqa: PLC0415

    from langchain_core.language_models import BaseChatModel  # noqa: PLC0415

    built = MagicMock(spec=BaseChatModel)
    fake_mod = ModuleType("langchain_anthropic")
    fake_mod.ChatAnthropic = MagicMock(spec=BaseChatModel, return_value=built)

    with patch.dict(sys.modules, {"langchain_anthropic": fake_mod}):
        port = tool_connections("http://x").open(
            "anthropic", "m", window=BASE_NUM_CTX, temperature=0.2
        )

    assert fake_mod.ChatAnthropic.call_args.kwargs["model"] == "m"
    assert fake_mod.ChatAnthropic.call_args.kwargs["temperature"] == 0.2
    assert fake_mod.ChatAnthropic.call_args.kwargs["api_key"] == ""
    assert port is not None


@pytest.mark.use_case("Model_Eval_Comparison")
def test_the_tools_spec_of_a_setup_is_the_one_a_run_builds(tmp_path: Path) -> None:
    """
    Given  a settings file with Ollama proofreading
    When   the app builds the spec of a run with it and the tools build the spec of the same setup
    Then   the model, the provider, the exchange, the steps and the window agree, so the tool
           measures the run's request and not a copy of it
    """
    config = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider="ollama",
        correction_model="gemma4:e4b",
        anonymization_enabled=False,
    )
    engines = text_engines(
        config,
        events=None,
        samples=FileSpeedStore(tmp_path),
        model_store=ModelStore(tmp_path / "m"),
    )
    run = engines.proofread_spec(config)

    ours = proofread_spec_for(
        Exchange.TEXT_FIRST,
        ALL_STEPS,
        model=config.proofreading.effective_model,
        temperature=DEFAULT_REQUEST_PROFILE.temperature,
        profile=DEFAULT_REQUEST_PROFILE,
        num_ctx=run.window,
    )

    assert (ours.provider, ours.model, ours.exchange_id) == (
        run.provider,
        run.model,
        run.exchange_id,
    )
    assert ours.steps == run.steps
    assert ours.window == run.window


@pytest.mark.use_case("Model_Eval_Comparison")
def test_step_one_alone_is_the_apps_corrections_only() -> None:
    """
    Given  a setup that sends step ① alone and one that sends all three
    When   the tools turn them into specs
    Then   the first names one step, as *Corrections only* does, and the second all three
    """
    only = proofread_spec_for(
        Exchange.TEXT_FIRST,
        (Step.CORRECT,),
        model="m",
        temperature=0.2,
        profile=DEFAULT_REQUEST_PROFILE,
    )
    every = proofread_spec_for(
        Exchange.TEXT_FIRST,
        ALL_STEPS,
        model="m",
        temperature=0.2,
        profile=DEFAULT_REQUEST_PROFILE,
    )

    assert only.steps == (Step.CORRECT.value,)
    assert every.steps == tuple(step.value for step in ALL_STEPS)
    assert only.language == "" or isinstance(only.language, str)


def test_the_factory_refuses_an_exchange_it_has_no_corrector_for() -> None:
    """
    Given  the POC's sentence-walk exchange, which the tools do not build
    When   the factory is asked for a corrector in it
    Then   it is refused, naming the exchange and the ones it does build
    """
    with pytest.raises(
        ValueError, match=r"no corrector for the exchange 'sentence-walk'.*text-first"
    ):
        _corrector(Exchange.SENTENCE_WALK, ALL_STEPS, client=OllamaClient("http://x"))


def test_the_steps_that_run_drop_the_unclear_check_a_profile_switches_off() -> None:
    """
    Given  a profile with the unclear check on and one with it off
    When   the steps of the exchange are narrowed
    Then   the first keeps all three, the second drops step ③, and the order is kept
    """
    assert steps_that_run(ALL_STEPS, RequestProfile()) == ALL_STEPS
    assert steps_that_run(ALL_STEPS, RequestProfile(unclear_check=False)) == (
        Step.CORRECT,
        Step.EXPLAIN,
    )
    assert steps_that_run((Step.CORRECT,), RequestProfile(unclear_check=False)) == (Step.CORRECT,)


def _budgeted(max_chars) -> Corrector:
    """Return the app's chunking wrapper around a stand-in with the request budget *max_chars*."""
    inner = MagicMock()
    inner.max_text_chars.return_value = max_chars
    return ChunkingCorrector(inner)


def test_a_text_within_the_budget_is_one_piece_even_when_it_is_blank() -> None:
    """
    Given  a budget larger than the text, and a text of only blanks
    When   the pieces are counted
    Then   it is one piece, as the wrapper sends it whole, and never 0
    """
    corrector = _budgeted(100)

    assert pieces_of(corrector, "Short text.", "German") == 1
    assert pieces_of(corrector, "   \n  ", "German") == 1


def test_a_text_over_the_budget_counts_its_non_blank_pieces() -> None:
    """
    Given  a budget of 20 characters and a text of three paragraphs
    When   the pieces are counted
    Then   the figure is the number of non-blank pieces of the app's split, more than one
    """
    text = "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph here."

    assert pieces_of(_budgeted(25), text, "German") >= 3


@pytest.mark.parametrize("budget", [None, 0, -5])
def test_a_corrector_without_a_budget_sends_every_text_whole(budget) -> None:
    """
    Given  a corrector that reports no budget, or an unusable one
    When   the pieces of a long text are counted
    Then   it is one piece, as the wrapper sends it
    """
    assert pieces_of(_budgeted(budget), "x" * 500, "German") == 1


def test_a_corrector_that_does_not_chunk_sends_every_text_whole() -> None:
    """
    Given  a corrector that is not the chunking wrapper
    When   the pieces of a long text are counted
    Then   it is one piece
    """
    whole = MagicMock()
    whole.pieces.return_value = None

    assert pieces_of(whole, "x" * 500, "German") == 1


@pytest.mark.use_case("Model_Eval_Comparison")
def test_corrections_only_is_not_cut_to_the_three_step_budget() -> None:
    """
    Given  the app's exchange asked for all three steps and for step ① alone, at one window
    When   each is asked how much text one request carries
    Then   the step-① one carries more, because it is the only request — the budget a run with
           *Corrections only* uses, which is what the tools now send
    """
    client = OllamaClient("http://x")

    every = _corrector(Exchange.TEXT_FIRST, ALL_STEPS, client=client).max_text_chars(
        "German",
        text_format="plain",
    )
    only = _corrector(Exchange.TEXT_FIRST, (Step.CORRECT,), client=client).max_text_chars(
        "German",
        text_format="plain",
    )

    assert every is not None and only is not None
    assert only > every


class _OneStepClient:
    """A client that answers step one and fails the test when any other step asks."""

    def __init__(self, corrected: str = "Ich habe einen Hund.", *, fail: bool = False) -> None:
        self.corrected = corrected
        self.fail = fail
        self.systems: list[str] = []

    def chat_with_stats(self, model, prompt, *, system="", **_):
        """Record the system prompt of the request, and answer it."""
        self.systems.append(system)
        if self.fail:
            raise OllamaUnreachableError(cannot_connect("http://x"))
        return self.corrected, ChatStats()

    @property
    def base_url(self) -> str:
        """Return an address, as the client the engines hold has one."""
        return "http://x"


def _as_client(stand_in: _OneStepClient) -> OllamaClient:
    """Return the stand-in as the client the engines are typed against: it only chats."""
    return cast(OllamaClient, stand_in)


class _CutOffClient(_OneStepClient):
    """A client whose answer the model's window cut off: the beginning of a text, not a text."""

    def __init__(self) -> None:
        super().__init__("Ich habe einen")

    def chat_with_stats(self, model, prompt, *, system="", **_):
        """Record the system prompt of the request, and answer a text the window ended."""
        self.systems.append(system)
        return self.corrected, ChatStats(done_reason="length")


@pytest.mark.use_case("Model_Eval_Comparison")
def test_a_correct_only_corrector_sends_step_one_alone_and_returns_the_text_without_a_review() -> (
    None
):
    """
    Given  the app's exchange asked for step ① alone
    When   a text is proofread
    Then   exactly one request goes out, with step one's prompt, and the outcome is the corrected
           text with no review and no warning about the explanations that were never asked for
    """
    from teachers_teammate.domain.correction_prompts import CORRECT_SYSTEM  # noqa: PLC0415

    client = _OneStepClient()
    corrector = _corrector(Exchange.TEXT_FIRST, (Step.CORRECT,), client=_as_client(client))

    outcome = corrector.correct("Ich habe ein Hund.", "German", text_format="plain")

    assert client.systems == [CORRECT_SYSTEM]
    assert outcome.text == "Ich habe einen Hund."
    assert outcome.review is None
    assert outcome.warnings == ()
    assert not outcome.failed


@pytest.mark.use_case("Model_Eval_Comparison")
def test_a_correct_only_file_whose_step_one_failed_keeps_its_failure() -> None:
    """
    Given  the exchange built to send step one only, and a server that does not answer
    When   a text is proofread
    Then   the proofreading fails with its reason, as in the full exchange
    """
    corrector = _corrector(
        Exchange.TEXT_FIRST,
        (Step.CORRECT,),
        client=_as_client(_OneStepClient(fail=True)),
    )

    with pytest.raises(StageError) as raised:
        corrector.correct("Ich habe ein Hund.", "German", text_format="plain")

    assert raised.value.kind == StageErrorKind.PROVIDER
    assert raised.value.stage == "correction"
    assert str(cannot_connect("http://x")) in str(raised.value)


@pytest.mark.use_case("Model_Eval_Comparison")
def test_a_correct_only_file_that_lost_text_keeps_the_count_of_what_was_put_back() -> None:
    """
    Given  the exchange built to send step one only, and a model that answers only the second of
           two paragraphs
    When   a text is proofread
    Then   the app puts the first paragraph back and the outcome still counts it as left out, so
           the run row shows the drop and the gate's lost-text check can see it
    """
    first = " ".join(f"Am Montag {n} gehe ich mit meinem Hund in den Park." for n in range(12))
    second = " ".join(f"Am Freitag {n} spiele ich mit meinem Bruder Fußball." for n in range(12))
    corrector = _corrector(
        Exchange.TEXT_FIRST,
        (Step.CORRECT,),
        client=_as_client(_OneStepClient(second)),
    )

    outcome = corrector.correct(f"{first}\n\n{second}", "German", text_format="plain")

    assert not outcome.failed
    assert first in outcome.text
    assert outcome.left_out == 1


@pytest.mark.use_case("Model_Eval_Comparison")
def test_a_cut_off_baseline_answer_is_worded_as_the_text_that_was_too_long() -> None:
    """
    Given  the one-request baseline and a model whose window cut its answer off
    When   a text is proofread
    Then   the failure is worded as the text that was too long, the sentence a run stores, and
           not as a provider that could not be asked
    """
    corrector = _corrector(
        Exchange.ONE_REQUEST_TEXT, (Step.CORRECT,), client=_as_client(_CutOffClient())
    )

    outcome = corrector.correct(_TEXT, "German", text_format="plain")

    assert outcome.failed is True
    assert outcome.text == _TEXT
    assert outcome.warnings == (detail(run_text.CONTEXT_TRUNCATED),)
