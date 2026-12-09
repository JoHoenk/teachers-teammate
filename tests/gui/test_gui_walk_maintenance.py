"""The maintenance journey run as the bundle runs it: the work a teacher keeps, and the store.

The proofreading server is a stand-in on this computer with no cloud tag, so no run asks whether the
documents may leave it; the content review is off, and one is asked for by hand.  The documents are
text files, so no reader model is needed and this walk runs on any machine with Qt.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.e2e._journey_maintenance import STEPS
from tests.gui._walk_runner import assert_journey_passes

pytestmark = [pytest.mark.gui]


def test_the_maintenance_journey_passes(tmp_path: Path) -> None:
    """
    Given  three text files proofread once, and a teacher who edits a correction and asks for more
    When   the walk re-runs one stage, reviews two documents, restarts and clears what is stored
    Then   every step passes, and no step saw a window or a question it did not expect
    """
    assert_journey_passes(tmp_path, "maintenance", STEPS)
