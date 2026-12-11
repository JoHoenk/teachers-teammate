"""The names journey: a text whose personal information is hidden before it leaves this computer.

It is the privacy journey and then the multilingual name model's work on the same two letters: what
a run sends in place of a name, an address and a number, what the report shows of it, one word
hidden from now on, and the stored text and the Word file holding the stand-ins while the names come
back on the screen.  The methods are the privacy walk's (``_journey_privacy.py``); what this module
holds is the step list, the settings that name the model, and the criteria those four steps verify.

The model is the wheel the gate hands in (:data:`~tests.e2e._journey_privacy.MODEL_VARIABLE`), which
the walk unpacks into its own folder itself, so the journey runs wherever that wheel is and the
Add-ons page is not needed.  The add-on that loads it, spaCy, is in a checkout from the ``privacy``
extra and in a bundle not at all: there the walk installs it from the network into a folder of its
own, which is why the journey needs one.
"""

from __future__ import annotations

try:  # Bazel and a checkout hold the walk's guards as a module of this package
    from tests.e2e._journey_privacy import (
        MODEL_NAME,
        STEPS as PRIVACY_STEPS,
        PrivacyWalk,
        write_inputs,
    )
    from tests.e2e._stand_in import ProofreadingSetup
    from tests.e2e._walk import Journey, write_text_settings
except ModuleNotFoundError:  # a bundle mounts them beside the script, and no folder joins sys.path
    from _journey_privacy import (  # ty: ignore[unresolved-import]
        MODEL_NAME,
        STEPS as PRIVACY_STEPS,
        PrivacyWalk,
        write_inputs,
    )
    from _stand_in import ProofreadingSetup  # ty: ignore[unresolved-import]
    from _walk import Journey, write_text_settings  # ty: ignore[unresolved-import]

from pathlib import Path


def _settings(root: Path, server: ProofreadingSetup | None) -> None:
    """Write the settings the names journey runs with.

    Nothing here hides a name or a number yet; the name models are named, so the run loads the
    one the walk installed and no second pass.
    """
    write_text_settings(
        root,
        server,
        language="English",
        extra=(
            f'anonymizer_primary_model = "{MODEL_NAME}"',
            'anonymizer_secondary_model = "none"',
        ),
    )


#: The steps of the walk: the privacy journey's, then the name model's stand-ins, what is sent of
#: them, one word hidden from now on, and the names on the screen; the log is last either way.
STEPS: tuple[tuple[str, str], ...] = (
    *PRIVACY_STEPS[:-1],
    ("stand-ins", "_step_stand_ins"),
    ("what-is-sent-stand-ins", "_step_what_is_sent_stand_ins"),
    ("hide-this", "_step_hide_this"),
    ("names-on-screen", "_step_names_on_screen"),
    ("log", "_step_log"),
)

#: The criteria of ``docs/requirements`` the steps of this journey verify, by step name.  The steps
#: it shares with the privacy journey verify that journey's criteria there.
CRITERIA: dict[str, list[str]] = {
    "stand-ins": ["PII_Anonymization_Before_Correction_Real_Values_Come_Back"],
    "what-is-sent-stand-ins": [
        "Show_What_Is_Sent_Personal_Information_Tab",
        "Privacy_Preview_Diff_Compares_With_Marks",
        "Privacy_Preview_Diff_Asks_No_Service",
    ],
    "hide-this": ["PII_Anonymization_Before_Correction_Hide_This_Applies_Next_Time"],
    "names-on-screen": [
        "Hide_Names_On_Screen_Texts_Show_Stand_Ins",
        "Hide_Names_On_Screen_Exports_Keep_The_Names",
    ],
}

#: The names journey: the privacy walk, then what the multilingual name model does with it.  It
#: needs that model, so it runs where the gate hands its wheel in, and the network, which installs
#: the add-on in a bundle: ``frozen_entry.py`` leaves the teacher's add-on folder out of a script.
NAMES = Journey(
    name="names",
    settings=_settings,
    inputs=write_inputs,
    steps=STEPS,
    criteria=CRITERIA,
    needs=frozenset({"proofreading", "name_model", "network"}),
)


class NamesWalk(PrivacyWalk):
    """The walk where the name model is installed: the stand-ins it sends, and the names hidden."""

    JOURNEY = NAMES
