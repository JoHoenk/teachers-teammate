"""Tests for the developer tool that compares the global and the EU Mistral endpoint."""

from __future__ import annotations

from datetime import date

import pytest

from teachers_teammate.domain.model_listing import ListedModel, ModelListing
from teachers_teammate.domain.providers import PROVIDERS
from teachers_teammate.messages import model_list_key_refused
from tools.dev import compare_mistral_regions as tool

from ..fakes.fake_provider_plugins import FakeProviderPlugins, as_provider_plugins

KEY = "k-secret-value"
BUILTIN = (
    "mistral-large-latest",
    "mistral-medium-latest",
    "mistral-small-latest",
    "open-mistral-nemo",
)


def _listing(
    *models: str,
    also_served: tuple[str, ...] = (),
    retiring: tuple[ListedModel, ...] = (),
) -> ModelListing:
    """Return a live answer with *models* as the offered names."""
    return ModelListing(list(models), "live", also_served=also_served, retiring=retiring)


GLOBAL = _listing("mistral-large-latest", "mistral-medium-latest", "mistral-small-latest")
"""The global endpoint: three of the four built-in models, and nothing else."""
EU = _listing("mistral-large-latest", "mistral-small-latest", "ministral-8b-latest")
"""The EU endpoint: two of the built-in models, and one the global endpoint does not serve."""

ANSWERS = {"global": GLOBAL, "EU": EU}

REFUSED = ModelListing(
    list(PROVIDERS["mistral_eu"].models), "failed", model_list_key_refused("Mistral")
)
"""What the EU plug-in answers when the endpoint refuses the key: the built-in list standing in."""


def _plugins(eu: ModelListing = EU) -> FakeProviderPlugins:
    """Return the online services, the global endpoint answering GLOBAL and the EU one *eu*."""
    return FakeProviderPlugins(lambda provider, **_: GLOBAL if provider == "mistral" else eu)


def test_each_built_in_model_is_looked_up_on_both_endpoints() -> None:
    """
    Given  a global endpoint that serves three built-in models and an EU one that serves two
    When   the endpoints are compared
    Then   every built-in model says whether each endpoint serves it
    """
    result = tool.compare(ANSWERS, BUILTIN)

    assert {name: (on_global, on_eu) for name, on_global, on_eu in result.builtin} == {
        "mistral-large-latest": (True, True),
        "mistral-medium-latest": (True, False),
        "mistral-small-latest": (True, True),
        "open-mistral-nemo": (False, False),
    }


def test_models_only_one_endpoint_offers_are_listed() -> None:
    """
    Given  two answers that differ
    When   the endpoints are compared
    Then   each side lists what only it offers
    """
    result = tool.compare(ANSWERS, BUILTIN)

    assert result.only_global == ["mistral-medium-latest"]
    assert result.only_eu == ["ministral-8b-latest"]


def test_an_alias_counts_as_served() -> None:
    """
    Given  a model that answers to a dated alias
    When   the endpoint's answer is read
    Then   the alias is a served name even though the app offers only the current one
    """
    listing = _listing("mistral-small-latest", also_served=("mistral-small-2506",))
    served = tool.Served("mistral", listing)

    assert "mistral-small-2506" in served.names
    assert "mistral-small-2506" not in served.offered


def test_the_report_marks_a_model_an_endpoint_does_not_serve() -> None:
    """
    Given  a comparison in which the EU endpoint lacks two built-in models
    When   the report is formatted
    Then   those cells read NO and the served ones read yes
    """
    report = tool.format_report(tool.compare(ANSWERS, BUILTIN))
    # The built-in block is a header line, a column line, and one line per declaration model.
    lines = report.split("Built-in list")[1].splitlines()
    sheet = [line.split() for line in lines[2 : 2 + len(BUILTIN)]]

    assert sheet == [
        ["mistral-large-latest", "yes", "yes"],
        ["mistral-medium-latest", "yes", "NO"],
        ["mistral-small-latest", "yes", "yes"],
        ["open-mistral-nemo", "NO", "NO"],
    ]


# Every kind of name the app treats differently, in one answer.
ALL_KINDS = ModelListing(
    ["mistral-small-latest"],
    "live",
    also_served=("mistral-small-2501",),
    retiring=(ListedModel("mistral-large-2407", retires_on=date(2026, 12, 31)),),
)


def test_every_name_says_what_the_app_does_with_it() -> None:
    """
    Given  an answer with a current model, a retiring one and one still accepted under another
           name
    When   the endpoint's answer is read
    Then   each name has the status the Settings window's list would give it
    """
    served = tool.Served("mistral", ALL_KINDS)

    assert {name: str(status) for name, status in served.status.items()} == {
        "mistral-small-latest": "offered",
        "mistral-large-2407": "retiring: 2026-12-31",
        "mistral-small-2501": "also served: alias or older version of an offered model",
    }


def test_the_table_lists_every_name_of_both_endpoints_offered_ones_first() -> None:
    """
    Given  an answer with a retiring model on the global endpoint, and on the EU endpoint one
           offered model the global endpoint lacks
    When   the report is formatted
    Then   the table has a row for every name of either endpoint, says which endpoint has it, and
           lists the offered models before the others
    """
    comparison = tool.compare(
        {"global": ALL_KINDS, "EU": _listing("ministral-3b-latest", "mistral-small-latest")},
        BUILTIN,
    )
    report = tool.format_report(comparison)

    rows = comparison.rows
    assert "All models (4):" in report
    assert rows[0][0] == "ministral-3b-latest"  # offered, sorted by name
    assert (rows[0][1], rows[0][2]) == (False, True)
    assert [row[0] for row in rows][-2:] == ["mistral-large-2407", "mistral-small-2501"]
    assert "retiring: 2026-12-31" in report


def test_a_name_the_endpoints_treat_differently_says_both() -> None:
    """
    Given  a model the global endpoint offers and the EU endpoint only still accepts
    When   the endpoints are compared
    Then   its row says what each endpoint does with it
    """
    comparison = tool.compare(
        {"global": _listing("m-x"), "EU": _listing("m-y", also_served=("m-x",))}, BUILTIN
    )

    assert comparison.rows == [
        (
            "m-x",
            True,
            True,
            "global: offered / EU: also served: alias or older version of an offered model",
        ),
        ("m-y", False, True, "offered"),
    ]


def test_the_summary_counts_the_names_by_what_became_of_them() -> None:
    """
    Given  an endpoint answer with names of several kinds
    When   the report is formatted
    Then   the endpoint's line gives the number of names and a count per kind
    """
    report = tool.format_report(tool.compare({"global": ALL_KINDS, "EU": ALL_KINDS}, BUILTIN))

    assert "global  mistral: 3 models (1 offered, 1 retiring, 1 also served)" in report
    assert "EU      mistral_eu: 3 models (1 offered, 1 retiring, 1 also served)" in report


def test_the_built_in_list_is_the_declarations_own_models() -> None:
    """
    Given  the two Mistral declarations
    When   the built-in models are collected
    Then   they are the models the declarations name, once each, in their order
    """
    declared = [PROVIDERS["mistral"], PROVIDERS["mistral_eu"]]
    named = [*PROVIDERS["mistral"].models, *PROVIDERS["mistral_eu"].models]

    assert tool.builtin_models(declared) == list(dict.fromkeys(named))


def test_without_a_key_the_tool_asks_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Given  no MISTRAL_API_KEY in the environment
    When   the tool runs
    Then   it exits 2, says the key is not set, and asks no endpoint
    """
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    plugins = _plugins()

    assert tool.main([], providers=as_provider_plugins(plugins)) == 2
    assert "MISTRAL_API_KEY is not set" in capsys.readouterr().err
    assert plugins.asked == []


def test_the_tool_asks_each_endpoint_with_the_key_and_never_prints_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Given  a key and two endpoints that answer
    When   the tool runs
    Then   each endpoint is asked once with the key, the report is printed, exit is 0, and the
           key appears in no output
    """
    monkeypatch.setenv("MISTRAL_API_KEY", KEY)
    plugins = _plugins()

    assert tool.main([], providers=as_provider_plugins(plugins)) == 0
    out = capsys.readouterr()
    assert plugins.asked == [("mistral", KEY), ("mistral_eu", KEY)]
    assert "EU      mistral_eu" in out.out
    assert "Offered on the EU endpoint only (1):" in out.out
    assert KEY not in out.out + out.err


def test_an_endpoint_that_does_not_answer_fails_the_run_without_leaking_the_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Given  an EU endpoint that refused the key
    When   the tool runs
    Then   it exits 1, says which endpoint did not answer and why, and prints not the key
    """
    monkeypatch.setenv("MISTRAL_API_KEY", KEY)

    assert tool.main([], providers=as_provider_plugins(_plugins(REFUSED))) == 1
    out = capsys.readouterr()
    assert "EU      mistral_eu: did not answer (model_list_key_refused: service=Mistral)" in out.out
    assert KEY not in out.out + out.err


def test_an_endpoint_that_did_not_answer_is_not_compared() -> None:
    """
    Given  an EU endpoint that refused the key, so the built-in list stands in for its answer
    When   the endpoints are compared and the report is formatted
    Then   no name counts as served on the EU endpoint, and the report says nothing is compared
           instead of calling every global model the global endpoint's alone
    """
    comparison = tool.compare({"global": GLOBAL, "EU": REFUSED}, BUILTIN)
    report = tool.format_report(comparison)

    assert all(not on_eu for _, _, on_eu in comparison.builtin)
    assert all(not on_eu for _, _, on_eu, _ in comparison.rows)
    assert comparison.complete is False
    assert "Not compared: both endpoints have to answer." in report
    assert "Offered on the" not in report
    assert "Built-in list" not in report
