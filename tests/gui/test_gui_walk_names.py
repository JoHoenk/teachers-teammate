"""The names journey run as a bundle runs it: the name model's stand-ins, and the names on screen.

The walk is the privacy journey's, then the multilingual name model's work on it: what a run sends
in place of a name, an address and a number, what the report shows of it, one word hidden from now
on, and the stored text and the Word file holding the stand-ins while the names come back.

The model is a wheel the gate hands in (:data:`~tests.e2e._journey_privacy.MODEL_VARIABLE`), which
the walk unpacks itself, so this walk runs wherever that wheel is and no add-on is installed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.e2e._journey_names import STEPS
from tests.gui._walk_runner import assert_journey_passes

pytestmark = [pytest.mark.gui]


@pytest.mark.rule("What_Was_Sent_Is_Stored")
@pytest.mark.rule("No_Log_Line_Holds_A_Text")
def test_the_names_journey_passes(tmp_path: Path) -> None:
    """
    Given  two text files holding a name, an address and a number, and the name model installed
    When   the walk runs, reads what was sent, hides one word and reads the texts on screen
    Then   every step passes, and no step saw a window or a question it did not expect
    """
    assert_journey_passes(tmp_path, "names", STEPS)
