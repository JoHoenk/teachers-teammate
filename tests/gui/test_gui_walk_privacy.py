"""The privacy journey run as the bundle runs it: a stand-in on a cloud tag, and the questions.

The run's model carries a cloud tag, so the proofreading step is *online*
(``domain/data_location.classify_ollama``) while the stand-in server is on this computer: the walk
answers the question before the documents leave it, and nothing leaves the machine.  No reader
model is needed — both documents are text files — so this walk runs on any machine with Qt.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.e2e._journey_privacy import STEPS
from tests.gui._walk_runner import assert_journey_passes

pytestmark = [pytest.mark.gui]


@pytest.mark.rule("What_Was_Sent_Is_Stored")
@pytest.mark.rule("No_Log_Line_Holds_A_Text")
def test_the_privacy_journey_passes(tmp_path: Path) -> None:
    """
    Given  two text files holding a name, an address and a number, and a proofreading on a cloud tag
    When   the walk answers the question, runs, reads what was sent and takes the answer back
    Then   every step passes, and no step saw a window or a question it did not expect
    """
    assert_journey_passes(tmp_path, "privacy", STEPS)
