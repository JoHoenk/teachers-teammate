"""The table a campaign is read from: one row per run and group, against a chosen baseline.

A number on its own says nothing: a CER of 0.18 is good or bad depending on what the other models
read on the same pages.  So every row carries the difference to a baseline run, measured page for
page on the page ids both runs hold — a paired bootstrap, seeded, so the same records always give
the same interval.  A difference whose interval holds zero is no difference.

A row's figures are the run's :class:`~tools.ocr_eval.records.Totals` over the row's pages, and the
difference is weighted the same way: the CER by the characters of each page, the kept mistakes
page by page.  So when both runs read the same pages, the difference is the two CER columns'.

The draws resample writers, not pages: ten pages of one hand are not ten pieces of evidence.  A row
whose pages come from one writer has nothing to resample, and its interval is the difference
itself.

The baseline is what a default would be replaced: ``raw`` for a preparation question, and the
model a campaign would otherwise pick.  Reading the rows:

* a run that wins on average but loses clearly in one group (often photographed handwriting)
  makes a poor single default;
* a gain that appears on the tune set and vanishes on the check set was chance;
* 0.2 points of CER for ten seconds a page is not worth the time;
* a model that reads better but keeps clearly fewer of the student's mistakes hides what
  proofreading is there to find, so its *kept mistakes* column is read next to its CER.

Two more tables follow where the runs hold them.  *Seconds per page* puts the runs of one ask side
by side, one column per machine, so a model's card and processor times are read in one row.
*Repeats* shows how far the readings of one ask on one machine differ from each other: a
difference between two models smaller than that is noise.  A repeat is left out of the first
table, which has a row for each ask's first reading only.

A page read while another model was loaded counts for its numbers but not for its seconds; a
seconds cell that left one out is starred.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import random

from .records import PageNumbers, RunRecord, Totals
from .runs import CPU, GPU, Stored, ask_name, run_name

DRAWS = 2000
"""How often a paired bootstrap resamples the writers; 2000 is steady to about a point."""

SEED = 20261128
"""The seed of the draws: the same records give the same interval, run after run."""

LOW = 2.5
HIGH = 97.5
"""The percentiles of the interval: a 95 % interval, two-sided."""

SHARED_NOTE = "\\* seconds of pages read while another model was loaded are left out"


@dataclass(frozen=True)
class Interval:
    """A difference between two runs, and the range the writers put it in."""

    delta: float
    """The mean difference: positive when the run read better than the baseline."""
    low: float
    high: float


def _percentile(ordered: Sequence[float], share: float) -> float:
    """Return the *share* percentile of an ordered list (nearest rank, no interpolation)."""
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, round(share / 100 * (len(ordered) - 1))))
    return ordered[index]


def _pages(record: RunRecord, *, group: str, split: str) -> list[PageNumbers]:
    """Return the pages of *record* that a row is made of."""
    return [
        page
        for page in record.pages
        if (not group or page.group == group) and (not split or page.split == split)
    ]


def paired(
    run: Mapping[str, float],
    baseline: Mapping[str, float],
    writers: Mapping[str, str],
    *,
    weights: Mapping[str, float] | None = None,
    higher_is_better: bool = False,
    draws: int = DRAWS,
    seed: int = SEED,
) -> Interval | None:
    """Return the run's difference to the baseline, with the range the writers give.

    A positive difference always means *run* did better than *baseline*: lower is better for CER,
    higher for the kept-mistakes share.  Each page counts by its weight (one when *weights* names
    none), as the rate the column shows is weighted.  The draws take writers with replacement, so
    a writer whose pages all moved one way counts once, not per page.  ``None`` when the two share
    no page: two runs of different pages are not compared.
    """
    shared = sorted(set(run) & set(baseline))
    if not shared:
        return None
    sign = 1.0 if higher_is_better else -1.0
    clusters: dict[str, list[tuple[float, float]]] = {}
    for page in shared:
        weight = 1.0 if weights is None else weights.get(page, 0.0)
        clusters.setdefault(writers.get(page, f"unknown:{page}"), []).append(
            (weight, sign * (run[page] - baseline[page]))
        )
    names = sorted(clusters)
    chosen = random.Random(seed)
    means = sorted(
        _mean([one for _ in names for one in clusters[names[chosen.randrange(len(names))]]])
        for _ in range(draws)
    )
    return Interval(
        delta=_mean([one for name in names for one in clusters[name]]),
        low=_percentile(means, LOW),
        high=_percentile(means, HIGH),
    )


def _mean(pairs: Sequence[tuple[float, float]]) -> float:
    """Return the weighted mean of ``(weight, difference)`` pairs; 0 when they weigh nothing."""
    whole = sum(weight for weight, _value in pairs)
    return sum(weight * value for weight, value in pairs) / whole if whole else 0.0


def _cell(share: float | None) -> str:
    """Return a rate as a percentage, or a dash when the run holds none."""
    return "—" if share is None else f"{share * 100:.1f} %"


def _change(interval: Interval | None) -> str:
    """Return a paired difference as points and its interval, or a dash."""
    if interval is None:
        return "—"
    return f"{interval.delta * 100:+.1f} [{interval.low * 100:+.1f}, {interval.high * 100:+.1f}]"


def rows(
    records: Iterable[Stored],
    *,
    baseline: Stored | None = None,
    group: str = "",
    split: str = "",
) -> list[str]:
    """Return the report's markdown table, one row per run and group.

    *baseline* is the run every other is compared against; without one the column is a dash.
    *group* and *split* narrow the pages a row is made of, not the runs.
    """
    lines = [
        "| Run | Model | Prompt | Preset | Group | Pages | CER | WER | Bag WER "
        "| CER vs baseline | Kept mistakes | Kept vs baseline | Failures | s/page | Memory "
        "| Licence (claimed) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- "
        "| --- | --- |",
    ]
    for one_run in records:
        header = one_run.header
        if header.repeat > 1:
            continue
        groups = (
            [group] if group else list(dict.fromkeys(page.group for page in one_run.record.pages))
        )
        for one in groups:
            pages = _pages(one_run.record, group=one, split=split)
            if not pages:
                continue
            theirs = _pages(baseline.record, group=one, split=split) if baseline else []
            cer, kept = _intervals(pages, theirs)
            totals = Totals.of(pages)
            lines.append(
                f"| `{one_run.name}` | `{header.model}` | {header.prompt} | {header.preset} "
                f"| {one} | {totals.pages} | {_cell(totals.cer)} | {_cell(totals.wer)} "
                f"| {_cell(totals.bag_wer)} | {_change(cer)} | {_cell(totals.kept)} "
                f"| {_change(kept)} | {totals.failures} ({totals.failures / totals.pages:.0%}) "
                f"| {_seconds(pages)} | {_memory(one_run.record, pages)} "
                f"| {header.licence or '—'} |"
            )
    return lines


def _intervals(
    mine: Sequence[PageNumbers], theirs: Sequence[PageNumbers]
) -> tuple[Interval | None, Interval | None]:
    """Return the CER and kept-mistakes intervals of *mine* against *theirs*, the baseline's.

    Both are drawn over the writers, and both say "positive is better", so a reader compares the
    two columns without turning a sign around.
    """
    if not theirs:
        return None, None
    writers = {page.page: page.writer or f"unknown:{page.page}" for page in mine}
    return (
        paired(
            {page.page: page.cer for page in mine},
            {page.page: page.cer for page in theirs},
            writers,
            weights={page.page: float(page.characters) for page in mine},
        ),
        paired(
            {page.page: page.kept for page in mine if page.kept is not None},
            {page.page: page.kept for page in theirs if page.kept is not None},
            writers,
            higher_is_better=True,
        ),
    )


def speed_rows(records: Iterable[Stored], *, group: str = "", split: str = "") -> list[str]:
    """Return the seconds a page took per ask, one column per machine and device.

    The rows are asks (:func:`~.runs.ask_name`), so a model read on the card of one machine and on
    the processor of another stands in one row.  Two runs of one ask on one machine pool their
    pages.  ``[]`` when every run was made on one machine and device: the first table says it.
    """
    pooled: dict[str, dict[str, list[PageNumbers]]] = {}
    for one_run in records:
        header = one_run.header
        column = f"{header.machine or '?'} ({CPU if header.cpu_only else GPU})"
        found = _pages(one_run.record, group=group, split=split)
        if found:
            pooled.setdefault(ask_name(header), {}).setdefault(column, []).extend(found)
    columns = sorted({column for row in pooled.values() for column in row})
    if len(columns) < 2:
        return []
    lines = [
        "| Ask | " + " | ".join(columns) + " |",
        "| --- |" + " --- |" * len(columns),
    ]
    for ask, row in pooled.items():
        cells = [_seconds(row[column]) if column in row else "—" for column in columns]
        lines.append(f"| `{ask}` | " + " | ".join(cells) + " |")
    return lines


def spread_rows(records: Iterable[Stored], *, group: str = "", split: str = "") -> list[str]:
    """Return how far the repeats of one ask on one machine read the same pages apart.

    A row is an ask with two repeats or more, over the pages every repeat read.  Its CER per
    repeat is weighted like the first table's, and its largest page spread is the widest gap
    between two repeats on one page.  ``[]`` when no ask was repeated.
    """
    repeats: dict[str, list[Stored]] = {}
    for one_run in records:
        repeats.setdefault(run_name(replace(one_run.header, repeat=1)), []).append(one_run)
    lines: list[str] = []
    for name, found in repeats.items():
        if len({one.header.repeat for one in found}) < 2:
            continue
        by_run = [
            {page.page: page for page in _pages(one.record, group=group, split=split)}
            for one in sorted(found, key=lambda one: one.header.repeat)
        ]
        shared = sorted(set.intersection(*(set(pages) for pages in by_run)))
        if not shared:
            continue
        rates = [Totals.of([pages[page] for page in shared]).cer for pages in by_run]
        gaps = [
            max(pages[page].cer for pages in by_run) - min(pages[page].cer for pages in by_run)
            for page in shared
        ]
        lines.append(
            f"| `{name}` | {len(found)} | {len(shared)} "
            f"| {' / '.join(_cell(rate) for rate in rates)} | {max(gaps) * 100:.1f} "
            f"| {sum(1 for gap in gaps if gap > 0)} |"
        )
    if not lines:
        return []
    return [
        "| Run | Repeats | Pages | CER per repeat | Largest page spread | Pages read differently |",
        "| --- | --- | --- | --- | --- | --- |",
        *lines,
    ]


def table(
    records: Sequence[Stored],
    *,
    baseline: Stored | None = None,
    group: str = "",
    split: str = "",
) -> str:
    """Return the report as one markdown text: the runs, then their seconds and repeats."""
    parts = ["\n".join(rows(records, baseline=baseline, group=group, split=split))]
    speed = speed_rows(records, group=group, split=split)
    if speed:
        parts.append("## Seconds per page\n\n" + "\n".join(speed))
    spread = spread_rows(records, group=group, split=split)
    if spread:
        parts.append("## Repeats\n\n" + "\n".join(spread))
    if any(page.shared for one in records for page in _pages(one.record, group=group, split=split)):
        parts.append(SHARED_NOTE)
    return "\n\n".join(parts)


def _seconds(pages: Sequence[PageNumbers]) -> str:
    """Return the mean seconds a page took, starred when a shared page was left out of it."""
    clean = [page.seconds for page in pages if not page.shared]
    if not clean:
        return "—"
    star = "\\*" if len(clean) < len(pages) else ""
    return f"{sum(clean) / len(clean):.1f}{star}"


def _memory(record: RunRecord, pages: Sequence[PageNumbers]) -> str:
    """Return the model's memory: the card's sampled peak over its idle use, or the server's.

    Says whether the run stayed off the card, and when the sampler measured it.
    """
    header = record.header
    device = "cpu" if header.cpu_only else "card"
    peaks = [page.vram_peak_mb for page in pages if page.vram_peak_mb is not None]
    if peaks and header.vram_baseline_mb is not None:
        rise = max(peaks) - header.vram_baseline_mb
        return f"{rise / 1024:.1f} GB ({device}, sampled)"
    if header.memory_mb:
        return f"{header.memory_mb / 1024:.1f} GB ({device})"
    return f"— ({device})"
