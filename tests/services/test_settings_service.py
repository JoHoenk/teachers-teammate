"""Unit tests for teachers_teammate.application.settings.SettingsService."""

from __future__ import annotations

from pathlib import Path

from teachers_teammate.composition import build_app_services
from teachers_teammate.infrastructure.storage_root import default_config_path


def test_resolve_config_path_delegates(tmp_path: Path) -> None:
    """
    Given  a config file exists at a known path
    When   resolve_config_path() is called with that explicit path as a string
    Then   it returns the resolved Path without error
    """
    cfg = tmp_path / "ocr.toml"
    cfg.write_text("[settings]\n", encoding="utf-8")
    settings = build_app_services().settings

    result = settings.resolve_config_path(str(cfg))

    assert result == cfg


def test_first_start_settings_tells_a_first_start_from_a_saved_setup(tmp_path: Path) -> None:
    """
    Given  no settings file, one with only what the installer writes, one a teacher saved, one
           whose only value is unusable, and one that cannot be read
    When   first_start_settings() is asked about each
    Then   the first two are a first start (carrying the installer's choice), the others are not
    """
    settings = build_app_services().settings
    installer = tmp_path / "installer.toml"
    installer.write_text("check_for_updates = false\n", encoding="utf-8")
    saved = tmp_path / "saved.toml"
    saved.write_text('check_for_updates = false\nlanguage = "German"\n', encoding="utf-8")
    unusable = tmp_path / "unusable.toml"
    unusable.write_text('hardware_profile = "nonsense"\n', encoding="utf-8")
    broken = tmp_path / "broken.toml"
    broken.write_text("this is = = not toml", encoding="utf-8")

    assert settings.first_start_settings(None) == {}
    assert settings.first_start_settings(tmp_path / "missing.toml") == {}
    assert settings.first_start_settings(installer) == {"check_for_updates": False}
    assert settings.first_start_settings(saved) is None
    assert settings.first_start_settings(unusable) is None
    assert settings.first_start_settings(broken) is None


def test_the_default_settings_file_is_the_one_the_config_root_names() -> None:
    """
    Given  the composed services
    When   the default settings file is asked for
    Then   it is the config root's, because the root hands that question in
    """
    assert build_app_services().settings.default_config_path() == default_config_path()
