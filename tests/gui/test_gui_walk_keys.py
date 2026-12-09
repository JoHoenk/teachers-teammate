"""The keys journey, walked from source in folders of its own.

The journey's last step writes a key into the machine's own secret store, which a developer's
machine must not see: the walk's child runs with a home folder of its own and no session bus, so
the Secret Service has no backend there and the app keeps the key in its file.  The install jobs
walk the same steps against the real store, on every system.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.e2e._journey_keys import STEPS
from tests.gui._walk_runner import assert_journey_passes

pytestmark = [pytest.mark.gui]


@pytest.mark.criterion("Keep_Api_Keys_Keychain_Or_Own_File")
@pytest.mark.criterion("Keep_Api_Keys_Remove")
def test_the_keys_journey_passes(tmp_path: Path) -> None:
    """
    Given  a computer with no secret store, and a folder of its own for the app
    When   the walk saves the key of an online service, restarts, reads the row back and
           removes the key, then writes and removes one through the machine's store
    Then   every step passes, and the walk asked the teacher nothing
    """
    home = tmp_path / "home"
    home.mkdir()
    env = {
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_DATA_HOME": str(home / ".local" / "share"),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "DBUS_SESSION_BUS_ADDRESS": "disabled:",
        "PYTHON_KEYRING_BACKEND": "keyring.backends.fail.Keyring",
    }

    assert_journey_passes(tmp_path, "keys", STEPS, env=env)
