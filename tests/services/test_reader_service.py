"""Unit tests for teachers_teammate.application.ai_resources._downloads."""

from __future__ import annotations

import pytest

from teachers_teammate.composition import build_app_services


def test_list_ocr_engines_returns_known_engines() -> None:
    """
    Given  a ReaderService
    When   list_ocr_engines() is called
    Then   the returned list includes 'ollama' and 'ppocr'
    """
    engines = build_app_services().reader.list_ocr_engines()

    assert "ollama" in engines
    assert "ppocr" in engines


def test_list_ocr_models_leaves_out_ollama_cloud_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Given  an Ollama server with a downloaded model and a cloud model
    When   the models usable for text recognition are listed
    Then   only the downloaded model is offered, since the cloud model would receive the pages
    """
    services = build_app_services()
    monkeypatch.setattr(
        services.models,
        "list_provider_models",
        lambda *_a, **_k: ["qwen3-vl:8b", "qwen3-vl:235b-cloud"],
    )

    listed = services.reader.list_ocr_models("http://127.0.0.1:11434")

    assert listed == ["qwen3-vl:8b"]
