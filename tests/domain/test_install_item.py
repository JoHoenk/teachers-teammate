"""Unit tests for the install vocabulary: one item, one key."""

from __future__ import annotations


from teachers_teammate.domain.install_item import SPACY_ITEM, InstallItem, InstallKind


def test_an_item_is_named_by_its_kind_and_its_name() -> None:
    """
    Given  an item of a kind that has a name, and one that has none
    When   each is read as one string
    Then   the key names both parts, or only the kind when there is no name
    """
    assert InstallItem(InstallKind.PROVIDER, "mistral").key == "provider:mistral"
    assert InstallItem(InstallKind.UPDATE).key == "update"
    assert str(InstallItem(InstallKind.OLLAMA, "qwen3:8b")) == "ollama:qwen3:8b"


def test_the_bundled_item_names_the_item_it_is_asked_about() -> None:
    """
    Given  an item of the install list
    When   its bundled item is taken
    Then   it says "bundled" and carries the other's key as its name
    """
    assert SPACY_ITEM.bundled == InstallItem(InstallKind.BUNDLED, "package:spacy")
