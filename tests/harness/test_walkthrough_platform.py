"""What the walk asks the system: its tools, and how it reads their answers.

The ``keep-awake`` step runs the system's own tool while a run is held, and the keys journey's last
step writes into the system's own store.  What each system answers is read here from the text its
tool prints, so a change in what the step accepts shows without a Windows or macOS machine.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from teachers_teammate.domain.credentials import KeyLocation
from teachers_teammate.infrastructure.power import KEEP_AWAKE_REASON
from tests.e2e._journey_keys import expected_locations
from tests.e2e._journey_teacher import KEEP_AWAKE_OWNER, keep_awake_tool, listed

OWN_PID = 4242

POWERCFG = """DISPLAY:
None.

SYSTEM:
[PROCESS] \\Device\\HarddiskVolume3\\Program Files\\teachers-teammate\\teachers-teammate.exe
{reason}

AWAYMODE:
None.
"""

PMSET = """Assertion status system-wide:
   PreventUserIdleSystemSleep     1
   PreventUserIdleDisplaySleep    0
Listed by owning process:
   pid 77(powerd): [0x1] 00:10:00 PreventUserIdleSystemSleep named: "com.apple.powerd"
   pid {pid}(caffeinate): [0x2] 00:00:05 PreventUserIdleSystemSleep named: "caffeinate command-line tool"
"""

INHIBIT = """WHO                 UID USER PID  COMM            WHAT       WHY                 MODE
Teacher's Teammate 1000 x    321  systemd-inhibit idle:sleep Teacher's Team… block
1 inhibitors listed.
"""


def _not_wsl() -> bool:
    return False


def _commands(table: dict[str, str]):  # a stub of ps
    return lambda pid: table.get(pid, "")


def test_windows_lists_the_app_under_system_only() -> None:
    """
    Given  what ``powercfg /requests`` prints, with the app's request and without it
    When   it is read
    Then   the request under SYSTEM counts, and the same words under another section do not
    """
    held = POWERCFG.format(reason=KEEP_AWAKE_REASON)
    other = (
        "DISPLAY:\n" + KEEP_AWAKE_REASON + "\n\nSYSTEM:\nNone.\n\nAWAYMODE:\n" + KEEP_AWAKE_REASON
    )

    assert listed(held, "win32")
    assert not listed(POWERCFG.format(reason="None."), "win32")
    assert not listed(other, "win32")
    assert not listed("", "win32")


def test_macos_lists_the_helper_told_this_apps_pid() -> None:
    """
    Given  what ``pmset -g assertions`` prints, which names the assertion in its summary whoever
           holds it, and a caffeinate that holds it for another process
    When   it is read
    Then   only a caffeinate started with this app's pid counts
    """
    said = PMSET.format(pid=900)
    mine = _commands({"900": f"caffeinate -i -w {OWN_PID}"})
    another = _commands({"900": "caffeinate -i -w 1"})

    assert listed(said, "darwin", command_of=mine, own_pid=OWN_PID)
    assert not listed(said, "darwin", command_of=another, own_pid=OWN_PID)
    assert not listed(PMSET.format(pid=900).split("Listed")[0], "darwin", command_of=mine)


def test_linux_lists_the_owner_even_where_the_reason_is_cut_short() -> None:
    """
    Given  what ``systemd-inhibit --list`` prints with the reason shortened to fit its column
    When   it is read
    Then   the owner's name is enough, and an empty list is not
    """
    assert KEEP_AWAKE_OWNER in INHIBIT
    assert listed(INHIBIT, "linux")
    assert not listed("0 inhibitors listed.\n", "linux")


def test_a_container_and_a_missing_tool_cannot_be_asked(tmp_path: Path) -> None:
    """
    Given  a Linux machine with its tools but no systemd, a Mac without caffeinate, and Windows
    When   the walk asks which tool answers
    Then   only a machine that can answer is asked, with the tool of its own system
    """

    def has(*names: str):  # a stub of shutil.which
        return lambda name: f"/usr/bin/{name}" if name in names else None

    tools = has("systemd-inhibit", "tail")
    running = tmp_path / "system"
    running.mkdir()

    assert keep_awake_tool("linux", which=tools, in_wsl=_not_wsl, systemd=tmp_path / "none") is None
    assert keep_awake_tool("linux", which=tools, in_wsl=_not_wsl, systemd=running) == (
        "systemd-inhibit",
        "--list",
    )
    assert keep_awake_tool("darwin", which=has()) is None
    assert keep_awake_tool("darwin", which=has("caffeinate")) == ("pmset", "-g", "assertions")
    assert keep_awake_tool("win32", which=has()) == ("powercfg", "/requests")


@pytest.mark.parametrize(
    ("platform", "allowed"),
    [
        ("win32", {KeyLocation.KEYCHAIN}),
        ("darwin", {KeyLocation.KEYCHAIN}),
        ("linux", {KeyLocation.KEYCHAIN, KeyLocation.KEY_FILE}),
    ],
)
def test_a_system_with_its_own_store_may_not_fall_back_to_the_file(
    platform: str, allowed: set[KeyLocation]
) -> None:
    """
    Given  a system with a store of its own (Windows, macOS) and one that may have none (Linux)
    When   the keys journey asks where a key written to the system's store may end up
    Then   the first two accept the store only, so a refused store fails the step
    """
    assert expected_locations(platform) == allowed
