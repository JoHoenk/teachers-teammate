"""Unit tests for the install vocabulary: one item, one key."""

from __future__ import annotations

from teachers_teammate.domain.install_item import InstallItem, InstallKind


def test_an_item_is_named_by_its_kind_and_its_name() -> None:
    """
    Given  an item of a kind that has a name, and one that has none
    When   each is read as one string
    Then   the key names both parts, or only the kind when there is no name
    """
    assert InstallItem(InstallKind.SPACY, "de_core_news_sm").key == "spacy:de_core_news_sm"
    assert InstallItem(InstallKind.OLLAMA).key == "ollama"
    assert str(InstallItem(InstallKind.OLLAMA, "qwen3:8b")) == "ollama:qwen3:8b"
