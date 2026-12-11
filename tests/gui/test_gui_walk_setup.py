"""The setup journey run as a bundle runs it: the assistant at a first start, and what it leaves.

The journey writes no settings file, so the app has seen no setup and opens the assistant by
itself.  The documents are text files and the assistant answers "typed texts", so the only model the
setup pulls is the writing one, and the stand-in serves it: nothing is installed from the network.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.e2e._journey_setup import STEPS
from tests.gui._walk_runner import assert_journey_passes

pytestmark = [pytest.mark.gui]


def test_the_setup_journey_passes(tmp_path: Path) -> None:
    """
    Given  a first start, with no settings file the app has seen and no model on the server
    When   the walk sets the app up, changes the computer type and points it at a blocked folder
    Then   every step passes, and no step saw a window or a question it did not expect
    """
    assert_journey_passes(tmp_path, "setup", STEPS)
