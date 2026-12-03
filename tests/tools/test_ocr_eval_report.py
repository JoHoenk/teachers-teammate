"""The report: one row per run and group, each compared page for page with a baseline."""

from __future__ import annotations

from dataclasses import replace

import pytest

from tools.ocr_eval import report, records, runs


def _page(
    page: str = "s01",
    *,
    cer: float = 0.1,
    group: str = "handwritten_scan",
    kept: float | None = 0.5,
    flags: tuple[str, ...] = (),
    characters: int = 50,
    writer: str = "w1",
) -> records.PageNumbers:
    """Return one page read at *cer*."""
    return records.PageNumbers(
        page=page,
        group=group,
        split="tune",
        cer=cer,
        wer=cer,
        bag_wer=cer,
        kept=kept,
        words=10,
        characters=characters,
        writer=writer,
        flags=flags,
        seconds=1.0,
    )


def _stored(model: str, *pages: records.PageNumbers) -> runs.Stored:
    """Return a stored run of *pages*, one page at a tenth wrong when none is given."""
    record = records.RunRecord(
        header=records.Header(
            model=model,
            engine="ollama",
            prompt="app",
            preset="R",
            memory_mb=6144,
        ),
        pages=pages or (_page(),),
    )
    return runs.Stored(runs.run_name(record.header), record)


def _rescored(one: runs.Stored, version: int) -> runs.Stored:
    """Return *one* as scored with *version*."""
    header = replace(one.header, scorer_version=version)
    return runs.Stored(one.name, replace(one.record, header=header))


def _column(text: str, name: str) -> list[str]:
    """Return the cells of the column *name* of a report's table, one per row."""
    header, _rule, *rows = text.splitlines()
    index = [cell.strip() for cell in header.split("|")].index(name)
    return [row.split("|")[index].strip() for row in rows]


def test_a_run_that_reads_better_than_the_baseline_is_a_gain() -> None:
    """Given a baseline at a tenth wrong and a run at a twentieth
    When   the two are paired
    Then   the difference is positive, which is better for a character error rate
    """
    cer, _kept = report.intervals([_page(cer=0.05)], [_page(cer=0.1)])

    assert cer is not None
    assert cer.delta == pytest.approx(0.05)
    assert cer.low >= 0


def test_a_kept_mistakes_gain_keeps_its_sign() -> None:
    """Given a run that keeps half the mistakes the baseline keeps
    When   the kept shares are paired, where higher is better
    Then   the difference is positive too, so both columns are read the same way
    """
    _cer, kept = report.intervals([_page(kept=0.9)], [_page(kept=0.4)])

    assert kept is not None
    assert kept.delta == pytest.approx(0.5)


def test_an_interval_that_holds_zero_is_no_difference() -> None:
    """Given one page read the same by both runs
    When   the two are paired
    Then   the interval is zero on both ends
    """
    cer, _kept = report.intervals([_page()], [_page()])

    assert cer is not None
    assert (cer.delta, cer.low, cer.high) == (0.0, 0.0, 0.0)


def test_runs_of_different_pages_are_not_compared() -> None:
    """Given two runs that share no page
    When   they are paired
    Then   there is no interval, because two pages are not the same pages
    """
    assert report.intervals([_page("s01")], [_page("s02")]) == (None, None)


def test_the_draws_take_writers_and_not_pages() -> None:
    """Given two writers whose pages moved apart, one better and one worse
    When   the difference is drawn once over the writers and once over the pages
    Then   the writers give the wider interval: ten pages of one hand are one piece of evidence
    """
    mine = [_page(f"w1s{index}", cer=0.9) for index in range(1, 6)]
    mine += [_page(f"w2s{index}", cer=0.2, writer="w2") for index in range(1, 6)]
    theirs = [_page(page.page, cer=0.1) for page in mine]
    per_page = [replace(page, writer=page.page) for page in mine]

    over_writers, _ = report.intervals(mine, theirs)
    over_pages, _ = report.intervals(per_page, theirs)

    assert over_writers is not None
    assert over_pages is not None
    assert over_writers.high - over_writers.low > over_pages.high - over_pages.low


def test_the_cer_difference_is_the_difference_of_the_cer_columns() -> None:
    """Given a short page that got much better and a long page that got a little worse
    When   the run is reported against the baseline
    Then   the difference is the two CER columns' difference: both are weighted by characters,
           so a page-by-page mean cannot make a loss look like a gain
    """
    run = _stored(
        "qwen3-vl:8b", _page("s01", cer=0.0, characters=10), _page("s02", cer=0.2, characters=990)
    )
    baseline = _stored(
        "chandra-ocr-2", _page("s01", cer=0.5, characters=10), _page("s02", cer=0.1, characters=990)
    )

    text = report.table([run, baseline], baseline=baseline)

    cer = _column(text, "CER")
    change = _column(text, "CER vs baseline")
    assert cer == ["19.8 %", "10.4 %"]
    assert change[0].startswith("-9.4 ")


def test_a_row_carries_its_group_its_kept_mistakes_and_the_baseline_column() -> None:
    """Given a run and a baseline with a baseline chosen
    When   the table is made
    Then   the row holds the group and the kept share, and the difference names its interval
    """
    run = _stored("qwen3-vl:8b", _page(cer=0.05))
    baseline = _stored("chandra-ocr-2", _page(cer=0.1))

    text = report.table([run, baseline], baseline=baseline)

    assert "handwritten_scan" in text
    assert "50.0 %" in text
    assert "+5.0" in text
    assert "qwen3-vl:8b" in text


def test_the_kept_column_is_a_dash_when_no_page_holds_a_misspelt_word() -> None:
    """Given a run and a baseline whose pages hold no braced word
    When   the table is made
    Then   the kept difference is a dash, because there is no share to compare
    """
    run = _stored("qwen3-vl:8b", _page(kept=None))
    baseline = _stored("chandra-ocr-2", _page(kept=None))

    assert _column(report.table([run], baseline=baseline), "Kept vs baseline") == ["—"]


def test_a_row_says_how_many_pages_failed() -> None:
    """Given a run whose page was flagged as cut off
    When   the table is made
    Then   the row counts it, so a good average with a broken page is visible
    """
    text = report.table([_stored("qwen3-vl:8b", _page(flags=("cut_off",)))])

    assert "1 (100%)" in text


def _run(
    *pages: records.PageNumbers,
    machine: str = "rx9070xt-server",
    cpu_only: bool = False,
    repeat: int = 1,
    baseline_mb: int | None = None,
) -> runs.Stored:
    """Return a stored run of qwen3-vl:8b on *machine*, its device and repeat named."""
    record = records.RunRecord(
        header=records.Header(
            model="qwen3-vl:8b",
            engine="ollama",
            prompt="app",
            preset="R",
            machine=machine,
            cpu_only=cpu_only,
            repeat=repeat,
            memory_mb=6144,
            vram_baseline_mb=baseline_mb,
        ),
        pages=pages or (_page(),),
    )
    return runs.Stored(runs.run_name(record.header), record)


def test_the_card_and_the_processor_stand_in_one_row() -> None:
    """Given one ask read on a machine's card and on another machine's processor
    When   the report is made
    Then   its seconds table has one row for the ask and one column per machine and device
    """
    card = _run(replace(_page(), seconds=2.0))
    processor = _run(replace(_page(), seconds=30.0), machine="rx9070xt-server-cpu", cpu_only=True)

    speed = report.speed_rows([card, processor])

    assert speed[0] == "| Ask | rx9070xt-server (gpu) | rx9070xt-server-cpu (cpu) |"
    assert len(speed) == 3
    assert speed[2].endswith("| 2.0 | 30.0 |")


def test_runs_of_one_machine_get_no_seconds_table() -> None:
    """Given two runs made on one machine's card
    When   the report is made
    Then   there is no seconds table: the first table's column already says it all
    """
    found = [_run(), _run(_page("s02"), repeat=2)]

    assert report.speed_rows(found) == []
    assert "Seconds per page" not in report.table(found)


def test_repeats_show_their_spread_and_stay_out_of_the_first_table() -> None:
    """Given a run and its second repeat, which read one of two pages otherwise
    When   the report is made
    Then   the first table has one row, and the repeats table names the largest gap on one page
    """
    first = _run(_page("s01", cer=0.1), _page("s02", cer=0.2))
    second = _run(_page("s01", cer=0.1), _page("s02", cer=0.3), repeat=2)

    text = report.table([first, second])

    assert len(report.rows([first, second])) == 3
    assert "## Repeats" in text
    spread = report.spread_rows([first, second])
    assert spread[2] == f"| `{first.name}` | 2 | 2 | 15.0 % / 20.0 % | 10.0 | 1 |"


def test_a_page_read_beside_another_model_is_left_out_of_the_seconds() -> None:
    """Given a run of two pages, one read while another model was loaded
    When   the report is made
    Then   the seconds are the clean page's, starred, and a note says why
    """
    clean = replace(_page("s01"), seconds=2.0)
    shared = replace(_page("s02"), seconds=9.0, shared=True)

    text = report.table([_run(clean, shared)])

    assert _column(text.split("\n\n")[0], "s/page") == ["2.0\\*"]
    assert report.SHARED_NOTE in text


def test_a_sampled_run_shows_what_the_card_took_over_its_idle_use() -> None:
    """Given a run whose sampler read 800 MiB idle and a peak of 7,000 MiB
    When   the report is made
    Then   the memory is the rise, marked as sampled
    """
    page = replace(_page(), vram_peak_mb=7000)

    text = report.table([_run(page, baseline_mb=800)])

    assert _column(text, "Memory") == ["6.1 GB (card, sampled)"]


@pytest.mark.parametrize(("pick_baseline", "kept"), [(None, "new"), ("old", "old")])
def test_scores_of_two_scorer_versions_do_not_share_a_table(
    pick_baseline: str | None, kept: str
) -> None:
    """Given a run of an older scorer version beside a current one
    When   the report is made, without a baseline or against the older run
    Then   only the runs of the baseline's version, or else the newest, have a score row, and the
           other is named
    """
    found = {
        "old": _rescored(_stored("older:8b"), 1),
        "new": _rescored(_stored("newer:8b"), 2),
    }
    left_out = found["old" if kept == "new" else "new"]
    baseline = None if pick_baseline is None else found[pick_baseline]

    scores, note = report.table(list(found.values()), baseline=baseline).split("\n\n")

    assert _column(scores, "Run") == [f"`{found[kept].name}`"]
    assert note.endswith(f"left out of the score tables: `{left_out.name}`")
