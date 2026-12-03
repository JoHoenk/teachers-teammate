"""The paired bootstrap: one interval, drawn over the units a comparison resamples.

A difference between two runs or two models is only read when the same units are measured for both,
so a draw takes the same units from both sides at once.  What a unit is, the two reports answer
differently: the page report draws **writers** (ten pages of one hand are not ten pieces of
evidence), the proofreading report draws texts, one stream per language, so a language that does not
decide cannot move another's interval.

This module is the arithmetic of that draw and nothing else: the units of a stream are drawn with
replacement, the measure is read off each drawn set, and the drawn values give the interval.  It
reads no file, knows no model, and the seed is the caller's, so the same records give the same
interval on every machine.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import random

DRAWS = 2000
"""How often a paired bootstrap draws; 2000 is steady to about a point."""

LOW = 0.025
HIGH = 0.975
"""The quantiles of the interval: a 95 % interval, two-sided."""


@dataclass(frozen=True)
class Interval:
    """One measure's difference between two sides, over the drawn units."""

    delta: float
    """The difference measured on every unit, not on the draws."""
    low: float
    """The 2.5 % point of the drawn differences."""
    high: float
    """The 97.5 % point of the drawn differences."""
    p_not_better: float
    """The share of draws at or below zero."""
    p_not_worse: float
    """The share of draws at or above zero."""

    def negated(self) -> Interval:
        """Return the same difference the other way round, without a second bootstrap."""
        return Interval(
            delta=-self.delta,
            low=-self.high,
            high=-self.low,
            p_not_better=self.p_not_worse,
            p_not_worse=self.p_not_better,
        )


def paired[T](
    strata: Mapping[str, Mapping[str, T]],
    measure: Callable[[list[T]], float | None],
    *,
    draws: int = DRAWS,
    seed: int,
) -> Interval | None:
    """Return the measured difference of *strata*, with the range the draws put it in.

    *strata* holds one entry per stream of draws: the stream's name, and its units by name — a
    writer with its pages, a text with its counts.  A draw picks as many units of a stream as it
    holds, with replacement, and *measure* reads the drawn units of one stream; a drawn value is the
    mean of the streams' measures, so a stream of one unit weighs what the mean of the languages
    weighs.  A draw in which one stream cannot be measured is left out, and so is ``delta`` when the
    undrawn units cannot be measured at all.

    Each stream draws from its own seed, ``f"{seed}/{name}"``, so the draws of one stream never move
    another's.  ``None`` when a stream holds no unit, or when no draw could be measured.
    """
    if not strata or any(not units for units in strata.values()):
        return None
    names = {name: sorted(units) for name, units in strata.items()}
    delta = _mean_of(strata, names, measure)
    if delta is None:
        return None
    generators = {name: random.Random(f"{seed}/{name}") for name in strata}
    values: list[float] = []
    for _ in range(draws):
        drawn = {
            name: [names[name][generators[name].randrange(len(names[name]))] for _ in names[name]]
            for name in strata
        }
        found = _mean_of(strata, drawn, measure)
        if found is not None:
            values.append(found)
    if not values:
        return None
    ordered = sorted(values)
    return Interval(
        delta=delta,
        low=_quantile(ordered, LOW),
        high=_quantile(ordered, HIGH),
        p_not_better=sum(1 for value in values if value <= 0) / len(values),
        p_not_worse=sum(1 for value in values if value >= 0) / len(values),
    )


def _mean_of[T](
    strata: Mapping[str, Mapping[str, T]],
    picked: Mapping[str, list[str]],
    measure: Callable[[list[T]], float | None],
) -> float | None:
    """Return the mean of *measure* over the picked units of each stream, or ``None``.

    ``None`` when the measure is undefined in one of the streams, so a draw is dropped instead of
    averaging over fewer streams than ``delta`` does.
    """
    measured = [measure([strata[name][one] for one in picked[name]]) for name in strata]
    if any(value is None for value in measured):
        return None
    return sum(value for value in measured if value is not None) / len(measured)


def _quantile(ordered: list[float], share: float) -> float:
    """Return the *share* point of *ordered*, which is sorted, by nearest rank."""
    return ordered[round(share * (len(ordered) - 1))]


__all__ = [
    "DRAWS",
    "HIGH",
    "LOW",
    "Interval",
    "paired",
]
