"""Unit tests for teachers_teammate.cli_composition."""

from __future__ import annotations

import pytest


def test_run_cli_entrypoint_uses_composed_app_service(monkeypatch) -> None:
    """
    Given  run_cli_entrypoint with patched builder and main function
    When   run_cli_entrypoint() is called
    Then   main() receives the built app service and forwards argv/exit_fn
    """
    import teachers_teammate.cli_composition as mod  # noqa: PLC0415

    fake_service = object()
    captured: dict[str, object] = {}

    monkeypatch.setattr(mod, "build_cli_app_service", lambda: fake_service)

    def _fake_main(*, app_service, argv=None, exit_fn=None):
        captured["app_service"] = app_service
        captured["argv"] = argv
        captured["exit_fn"] = exit_fn

    monkeypatch.setattr(mod, "main", _fake_main)

    def exit_fn(_code: int) -> None:
        return None

    mod.run_cli_entrypoint(argv=["--help"], exit_fn=exit_fn)

    assert captured["app_service"] is fake_service
    assert captured["argv"] == ["--help"]
    assert captured["exit_fn"] is exit_fn


def test_run_cli_entrypoint_prints_the_version_before_building_services(
    monkeypatch, capsys
) -> None:
    """
    Given  run_cli_entrypoint whose service builder fails
    When   it is called with --version
    Then   it exits 0 with the version printed and never builds a service
    """

    import teachers_teammate.cli_composition as mod  # noqa: PLC0415

    def _no_services():
        raise AssertionError("--version must not build the services")

    monkeypatch.setattr(mod, "build_cli_app_service", _no_services)

    with pytest.raises(SystemExit) as exit_info:
        mod.run_cli_entrypoint(argv=["--version"])

    assert exit_info.value.code == 0
    assert "Copyright" in capsys.readouterr().out


@pytest.mark.use_case("Keep_Api_Keys")
def test_the_command_line_moves_a_key_left_in_the_window_store(
    credential_file, monkeypatch
) -> None:
    """
    Given  a key an earlier version left in the window store, no keychain, and no window started
    When   the command line builds its services, and a command then reads the key
    Then   nothing moves at start; on that first read the key reaches the app from the key
           file, and the window store no longer holds it
    """
    import teachers_teammate.cli_composition as mod  # noqa: PLC0415

    from tests.fakes.memory_settings import MemorySettings  # noqa: PLC0415

    window_store = MemorySettings({"credentials/OPENAI_API_KEY": "sk-old"})
    monkeypatch.setattr(mod, "old_key_store", lambda: window_store)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    services = mod.build_cli_app_service()

    assert dict(credential_file) == {}
    assert window_store.store == {"credentials/OPENAI_API_KEY": "sk-old"}
    assert services.keys.key("OPENAI_API_KEY") == "sk-old"
    assert credential_file == {"OPENAI_API_KEY": "sk-old"}
    assert window_store.store == {}
