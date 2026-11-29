"""The flat stub a GUI test overrides is handed to its widget as strict groups of services.

A widget that asks the wrong group of ``AppServices``, or a stub whose method drifted from the
class it stands in for, fails here instead of passing silently.
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from teachers_teammate.application.model_recommendations import ModelRecommendationService
from tests.gui._service_stubs import services_of


class _Answers:
    """A flat stub holding one method of ``ModelRecommendationService``."""

    def detect_hardware(self, ollama_url: str, *, refresh: bool = False) -> str:
        """Answer what a widget reads from the recommendation service."""
        return f"{ollama_url} {refresh}"


class _Attributes:
    """A flat stub holding two plain values a widget reads from a service."""

    PLANTED_LIMIT = 3
    planted = "planted"


class _Drifted:
    """The same stub, with a method that no longer takes the arguments the class takes."""

    def detect_hardware(self) -> str:
        """Answer without the arguments a caller passes."""
        return "drifted"


def test_a_group_answers_with_the_method_its_class_has():
    """
    Given  a stub with a method of the model-recommendation service
    When   a widget asks that method through the service's group
    Then   the stub answers, and the answer is the stub's own
    """
    services = services_of(_Answers())

    assert services.recommendations.detect_hardware("http://127.0.0.1:11434", refresh=True) == (
        "http://127.0.0.1:11434 True"
    )


def test_a_name_of_another_group_fails_with_the_group_s_name():
    """
    Given  a stub that answers the model-recommendation service
    When   a widget asks its method through the run service's group
    Then   the call fails, naming the group and the class that has no such method
    """
    services = services_of(_Answers())

    with pytest.raises(AttributeError, match=r"run\.detect_hardware"):
        services.run.detect_hardware("http://127.0.0.1:11434")


def test_a_call_the_class_does_not_take_fails_with_the_group_s_name():
    """
    Given  a stub that answers the model-recommendation service
    When   a widget calls its method with an argument no such method takes
    Then   the call fails, naming the group and the method the widget asked for
    """
    services = services_of(_Answers())

    with pytest.raises(TypeError, match=r"recommendations\.detect_hardware"):
        services.recommendations.detect_hardware("http://127.0.0.1:11434", unknown=True)  # ty: ignore[unknown-argument]


def test_a_stub_that_ignores_the_arguments_fails_the_call():
    """
    Given  a stub whose method takes fewer arguments than the class's
    When   a widget calls it with the arguments the class takes
    Then   the call fails instead of quietly returning the stub's answer
    """
    services = services_of(_Drifted())

    with pytest.raises(TypeError):
        services.recommendations.detect_hardware("http://127.0.0.1:11434")


def test_an_answer_keeps_what_it_carries():
    """
    Given  a stub whose method is a mock
    When   a widget calls it through the group and the test asks what it was called with
    Then   the mock still reports its calls
    """
    answer = Mock(spec=lambda ollama_url, *, refresh=False: None, return_value="answered")
    stub = _Answers()
    stub.detect_hardware = answer
    services = services_of(stub)

    services.recommendations.detect_hardware("http://127.0.0.1:11434")
    services.recommendations.detect_hardware.assert_called_once_with("http://127.0.0.1:11434")


def test_a_class_value_that_is_no_method_is_handed_over_as_it_is(monkeypatch):
    """
    Given  a service class that holds a plain value, and a stub that holds one under its name
    When   a widget reads it through the service's group
    Then   the group hands over the stub's value instead of treating it as a method
    """
    monkeypatch.setattr(ModelRecommendationService, "PLANTED_LIMIT", 5, raising=False)

    assert services_of(_Attributes()).recommendations.PLANTED_LIMIT == 3


def test_an_attribute_the_class_declares_is_answered_by_the_stub(monkeypatch):
    """
    Given  a service class that declares an attribute of its instances without a class value
    When   a widget reads it through the service's group
    Then   the stub's value answers, while a name the class does not declare still fails
    """
    monkeypatch.setattr(
        ModelRecommendationService, "__annotations__", {"planted": "str"}, raising=False
    )
    services = services_of(_Attributes())

    assert services.recommendations.planted == "planted"
    with pytest.raises(AttributeError, match=r"run\.planted"):
        _ = services.run.planted
