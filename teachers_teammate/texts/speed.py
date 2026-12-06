"""The speed test and the time estimates: what the test says, and how a figure reads.

The Settings page, the Add-ons pages and the main window's status line show these numbers; a
figure is written here, so "about 20-30 s per page" reads the same wherever it appears.
"""

from __future__ import annotations

from .settings import PAGE_AI_MODELS, WHERE_AI_MODELS

# ── What the settings page says about the test ──

SPEED_HEADING = "Speed on this computer"
SPEED_TEST = "Test speed"
SPEED_STOP = "Stop"
SPEED_TEST_TOOLTIP = (
    "Measures how fast the chosen models write on this computer.\n"
    "It uses the graphics card for up to a minute and a half per step, so it runs only\n"
    "when you ask for it. Nothing is sent anywhere else."
)
SPEED_NOTE = (
    f"Measures the models chosen on {PAGE_AI_MODELS}. Runs only when you click the button; "
    "the result is kept for the time estimates."
)
SPEED_NOTHING_TO_MEASURE = (
    f"Nothing to measure: no step uses a model on this computer. The steps and their models "
    f"are chosen on {PAGE_AI_MODELS}."
)
SPEED_STOP_TOOLTIP = "Stop the test. Nothing is saved."
SPEED_STOPPING = "Stopping…"
SPEED_TESTING = "Testing… this takes up to a minute and a half per step."
SPEED_TESTING_STEP = (
    "Step {number} of {total}: {step} with {model}… (up to a minute and a half per step)"
)
SPEED_TEST_FAILED = "The test could not run: {reason}"
SPEED_NEVER_MEASURED = "Not measured on this computer yet."
SPEED_ON_CARD = "on the card ✓"
SPEED_ON_PROCESSOR = "on the processor"
SPEED_TOO_SLOW = "very slow (no answer in time)"
SPEED_BUSY = "The server was busy with another model during the test; the times may be too long."
SPEED_OUT_OF_DATE = (
    "Measured {date}, but the model, the Ollama version or the graphics card has changed "
    "since. Test again for a figure that fits."
)
SPEED_REMOTE = "Tested on the server at {host}; other people may be using it."
SPEED_CARD_NOT_USED = (
    "⚠ Ollama runs {model} on the processor, although {card} was found. "
    "A smaller model fits on the card: {where}."
)
SPEED_SWAPS = (
    "The proofreading and review models don't fit in memory together: "
    "each file adds about {load} of loading."
)
SPEED_CLASS_SET = "{files} two-page essays: about {span}"
SPEED_CLASS_SET_TIME = "Time for a class set ({files} two-page essays): about {span}"
SPEED_CLASS_SET_UNKNOWN = "Time for a class set: not measured yet"
SPEED_CLASS_SET_TEST = "Test the speed to see how long a class set takes."
SPEED_PER_PAGE = "about {span} per page"
SPEED_MEASURED_NOTE = "about {span} per page (measured)"
SPEED_EXPECTED_LABEL = "{band} (expected)"
SPEED_NOT_MEASURED = "not measured"
SPEED_EXPECTED_NOT_MEASURED = "{band} (expected) — not measured"
SPEED_MEMORY = "needs ~{gb:.0f} GB"
SPEED_EXPECTED_NOTE = (
    "Expected speed on this computer: {band}. Worked out from the models measured here, "
    "not measured for this one."
)
SPEED_MEASURED_AT = "Measured {date}."
SPEED_MEASURED_AT_POWER = "Measured {date}, {power}."
SPEED_FROM_RUNS = "Based on your last {count} {unit}."
SPEED_FROM_RUNS_ONE = "Based on your last {unit}."
#: What the count in :data:`SPEED_FROM_RUNS` counts: a run that proofread nothing measured only
#: text recognition, which happens once per page.
SPEED_FROM_RUNS_DOCUMENT = "proofread document"
SPEED_FROM_RUNS_PAGE = "recognised page"
SPEED_PLUGGED_IN = "plugged in"
SPEED_ON_BATTERY = "on battery, so slower than usual"

#: Why a step of the speed test could not be turned into a figure: the answer carried no count.
SPEED_NO_TOKEN_COUNTS_PAGE = "the server reported no token counts for the page"
SPEED_NO_TOKEN_COUNTS_PARAGRAPH = "the server reported no token counts for the paragraph"

#: Teacher-facing names of the steps the test measures.
SPEED_STEP_NAMES: dict[str, str] = {
    "reading": "Reading",
    "proofreading": "Proofreading",
    "review": "Content review",
}

#: Teacher-facing names of the speed bands.
SPEED_BAND_NAMES: dict[str, str] = {
    "fast": "fast",
    "ok": "ok",
    "slow": "slow",
    "very_slow": "very slow",
}


def speed_testing_step(step: str, model: str, number: int, total: int) -> str:
    """Return the line that says which step of the speed test is running now."""
    return SPEED_TESTING_STEP.format(
        step=speed_step_name(step).lower(), model=model, number=number, total=total
    )


def speed_step_name(step: str) -> str:
    """Return the teacher-facing name of a measured *step*."""
    return SPEED_STEP_NAMES.get(step, step)


def speed_band_name(band: str) -> str:
    """Return the teacher-facing name of a speed *band*."""
    return SPEED_BAND_NAMES.get(band, band)


def format_duration(seconds: float) -> str:
    """Return a span of *seconds* the way a teacher reads it: ``"40 s"``, ``"7 min"``, ``"2 h"``.

    Rounded to whole seconds below a minute and to whole minutes above it: an estimate that
    claims a second of precision would be a lie.
    """
    total = max(0, round(seconds))
    if total < 60:
        return f"{total} s"
    if total < 3600:
        return f"{round(total / 60)} min"
    return _hours_text(total)


def _hours_text(seconds: float) -> str:
    """Return whole *seconds* as hours and minutes: ``"1 h 30 min"``, ``"3 h"``."""
    hours, rest = divmod(round(seconds / 60), 60)
    return f"{hours} h {rest} min" if rest else f"{hours} h"


def format_span(low_s: float, high_s: float) -> str:
    """Return a range of seconds as one phrase, both ends in the same unit.

    The unit comes from the high end, so the two ends can be compared at a glance: ``(20, 30)``
    gives ``"20-30 s"``, ``(420, 720)`` gives ``"7-12 min"`` and ``(5400, 10800)`` gives
    ``"1 h 30 min - 3 h"``.  Seconds are kept up to two minutes, because a low end of 25 s would
    otherwise round to ``"0 min"``.
    """
    low, high = max(0, round(low_s)), max(0, round(high_s))
    if low == high:
        return format_duration(low)
    if high < 120:
        return f"{low}-{high} s"
    if high < 3600:
        return f"{round(low / 60)}-{round(high / 60)} min"
    return f"{_hours_text(low)} - {_hours_text(high)}"


def speed_per_page(low_s: float, high_s: float) -> str:
    """Return the per-page figure of one step, e.g. ``"about 20-30 s per page"``."""
    return SPEED_PER_PAGE.format(span=format_span(low_s, high_s))


def speed_measured_note(low_s: float, high_s: float) -> str:
    """Return the tooltip note of a model whose speed was measured on this computer."""
    return SPEED_MEASURED_NOTE.format(span=format_span(low_s, high_s))


def speed_expected_label(band: str) -> str:
    """Return the compact label of a model whose speed was not measured here."""
    return SPEED_EXPECTED_LABEL.format(band=speed_band_name(band))


def speed_expected_note(band: str) -> str:
    """Return the tooltip line behind that label."""
    return SPEED_EXPECTED_NOTE.format(band=speed_band_name(band))


def speed_unmeasured_label(band: str | None) -> str:
    """Return the per-page cell of a step that runs here but was never measured.

    *band* is what the model is expected to reach here; ``None`` when nothing says, and then
    the cell only says it was not measured.
    """
    if band is None:
        return SPEED_NOT_MEASURED
    return SPEED_EXPECTED_NOT_MEASURED.format(band=speed_band_name(band))


def speed_memory(gb: float) -> str:
    """Return the memory a model needs, e.g. ``"needs ~7 GB"``."""
    return SPEED_MEMORY.format(gb=gb)


def speed_class_set(files: int, low_s: float, high_s: float) -> str:
    """Return the example line for a class set of *files* two-page essays."""
    return SPEED_CLASS_SET.format(files=files, span=format_span(low_s, high_s))


def speed_class_set_time(files: int, low_s: float, high_s: float) -> str:
    """Return the labelled class-set line of the read-only "This computer" box."""
    return SPEED_CLASS_SET_TIME.format(files=files, span=format_span(low_s, high_s))


def speed_measured_at(stamp: str, *, on_battery: bool | None) -> str:
    """Return the date line under the rows, or ``""`` when nothing was measured.

    *stamp* is the stored ``YYYY-MM-DD HH:MM`` stamp; only its date is shown, because the
    figure is a property of the machine, not of the minute it was taken.  The power is named
    only when it was read: a computer without a readable battery says nothing about it.
    """
    if not stamp:
        return ""
    if on_battery is None:
        return SPEED_MEASURED_AT.format(date=stamp[:10])
    power = SPEED_ON_BATTERY if on_battery else SPEED_PLUGGED_IN
    return SPEED_MEASURED_AT_POWER.format(date=stamp[:10], power=power)


def speed_from_runs(count: int, *, pages: bool) -> str:
    """Return the line that says the figures come from real runs, or ``""`` without any.

    *pages* says the count is pages rather than documents: a run that proofread nothing
    measured only text recognition, which happens once per page.
    """
    if count <= 0:
        return ""
    unit = SPEED_FROM_RUNS_PAGE if pages else SPEED_FROM_RUNS_DOCUMENT
    if count == 1:
        return SPEED_FROM_RUNS_ONE.format(unit=unit)
    return SPEED_FROM_RUNS.format(count=count, unit=unit + "s")


def speed_card_not_used(model: str, card: str) -> str:
    """Return the warning that Ollama ran *model* on the processor although *card* was found."""
    return SPEED_CARD_NOT_USED.format(model=model, card=card, where=WHERE_AI_MODELS)


def speed_swaps(load_s: float) -> str:
    """Return the warning that the models evict each other, with *load_s* seconds per file."""
    return SPEED_SWAPS.format(load=format_duration(load_s))


def speed_out_of_date(stamp: str) -> str:
    """Return the warning that a measurement from *stamp* no longer fits this machine."""
    return SPEED_OUT_OF_DATE.format(date=stamp[:10])


def speed_remote(host: str) -> str:
    """Return the note that the test ran on the server at *host*."""
    return SPEED_REMOTE.format(host=host)


def speed_test_failed(reason: str) -> str:
    """Return the line shown when the test could not run at all."""
    return SPEED_TEST_FAILED.format(reason=reason)
