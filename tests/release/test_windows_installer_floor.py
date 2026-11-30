"""The Windows installer's version gate, checked as text (no CI runner is old enough to run it)."""

from __future__ import annotations

from tests._repo import windows_nsi


def test_oninit_refuses_windows_before_1809_and_exits_15_when_silent() -> None:
    """
    Given  the installer script
    When   its .onInit is read
    Then   it includes WinVer.nsh, tests build 17763 and sets error level 15 on both paths
    """
    script = windows_nsi()
    on_init = script[script.index("Function .onInit") :]
    on_init = on_init[: on_init.index("FunctionEnd")]

    assert '!include "WinVer.nsh"' in script
    assert "${IfNot} ${AtLeastBuild} 17763" in on_init
    assert "${If} ${Silent}" in on_init
    assert on_init.count("SetErrorLevel 15") == 2
    assert "MessageBox" in on_init
