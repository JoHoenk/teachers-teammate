"""The worksheets journey run as the bundle runs it: the printed text a run leaves alone.

The proofreading server is a stand-in on this computer with no cloud tag, so no run asks whether the
documents may leave it.  The documents are text files, so no reader model is needed and this walk
runs on any machine with Qt.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.e2e._journey_worksheets import STEPS
from tests.gui._walk_runner import assert_journey_passes

pytestmark = [pytest.mark.gui]


def test_the_worksheets_journey_passes(tmp_path: Path) -> None:
    """
    Given  three text files of one worksheet, their header and tasks the same in each
    When   the walk runs the queue, proofreads one document's print after all, and runs two
    Then   every step passes, and no step saw a window or a question it did not expect
    """
    assert_journey_passes(tmp_path, "worksheets", STEPS)
