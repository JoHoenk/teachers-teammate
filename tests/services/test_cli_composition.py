"""Unit tests for teachers_teammate.cli_composition."""

from __future__ import annotations

import pytest


def test_main_starts_the_process_before_the_command_runs(monkeypatch) -> None:
    """
    Given  main() with no services handed in
    When   it is called
    Then   the add-on folder and the log start first, the command then runs over the app's
           services, and the process exits with the command's code
    """
    import teachers_teammate.cli_composition as mod  # noqa: PLC0415

    calls: list[str] = []
    app_service = object()
    handed: dict[str, object] = {}

    monkeypatch.setattr(mod, "inject_addon_packages_dir", lambda: calls.append("inject"))
    monkeypatch.setattr(mod, "start_logging", lambda **_kwargs: calls.append("log"))
    monkeypatch.setattr(
        mod, "build_cli_app_service", lambda: (calls.append("services"), app_service)[1]
    )
    # What a command asks of the app is the root's mapping; here it only has to arrive whole.
    monkeypatch.setattr(mod, "cli_services", lambda service: service)

    def _run_cli(*, argv, services) -> int:
        calls.append("command")
        handed["argv"] = argv
        handed["services"] = services
        return 3

    monkeypatch.setattr(mod, "run_cli", _run_cli)
    codes: list[int] = []

    mod.main(argv=["--help"], exit_fn=codes.append)

    assert calls == ["inject", "log", "services", "command"]
    assert codes == [3]
    assert handed["argv"] == ["--help"]
    assert handed["services"] is app_service


def test_main_prints_the_version_before_anything_starts(monkeypatch, capsys) -> None:
    """
    Given  main() whose service builder fails
    When   it is called with --version
    Then   it exits 0 with the version printed, before the log or a service starts
    """
    import teachers_teammate.cli_composition as mod  # noqa: PLC0415

    def _not_reached(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("--version must not start anything")

    monkeypatch.setattr(mod, "inject_addon_packages_dir", _not_reached)
    monkeypatch.setattr(mod, "start_logging", _not_reached)
    monkeypatch.setattr(mod, "build_cli_app_service", _not_reached)

    with pytest.raises(SystemExit) as exit_info:
        mod.main(argv=["--version"])

    assert exit_info.value.code == 0
    assert "Copyright" in capsys.readouterr().out


@pytest.mark.criterion("Keep_Api_Keys_Old_Key_Moves_On_First_Use")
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
