"""Result of asking an AI service which models it offers.

A provider can answer in three ways, and the settings dialogs say which one they show:
the live list the service returned, the built-in list of a service that cannot be asked, or
the built-in list shown *because* asking failed (no key, key refused, no connection).  A
failed answer must never look like a successful one.

The names alone are enough to fill a combo box, but not to *order* it: an online service
returns several entries per model (a ``-latest`` alias and its dated versions) and knows
which ones retire soon.  :class:`ListedModel` carries that per-model extra, and
:attr:`ModelListing.details` carries it along with the names.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Literal

from ..messages import Message

ListingSource = Literal["live", "builtin", "failed"]
"""``live``: returned by the service; ``builtin``: the service cannot be asked, by design;
``failed``: asking failed, so the built-in list stands in."""

ModelGroup = Literal["current", "pinned", "own", "other"]
"""Where a model belongs in the list: the one entry per model, a dated version of it, a
fine-tuned model of the user's own, or anything else (shown last)."""


class NameStatus(StrEnum):
    """What a list says about one model name."""

    OFFERED = "offered"
    RETIRING = "retiring"
    ALSO_SERVED = "also served"
    """An alias or older version of an offered model: accepted, but not shown."""
    NOT_SERVED = "not served"
    UNKNOWN = "unknown"
    """The list is not the service's own, so it cannot say the name is not served."""


class ModelLabel(StrEnum):
    """What a list says about one entry; the presentation words it."""

    SUGGESTED = "suggested"
    PINNED = "pinned"
    OWN = "own"


@dataclass(frozen=True)
class ListedModel:
    """One model of a curated list: what to offer, and what to say about it."""

    id: str
    """What is stored in the settings and sent to the API."""
    group: ModelGroup = "current"
    label: ModelLabel | None = None
    """What the list says about this entry, if anything: the suggested one, a pinned version,
    or one of the teacher's own models."""
    description: str = ""
    """The service's own one-line description, shown as the entry's tooltip."""
    current_version: str = ""
    """The version this entry's name stands for today, when the service names one."""
    context_tokens: int | None = None
    retires_on: date | None = None
    """The day the service stops serving this model (``None``: no known end)."""
    replacement: str = ""
    """The model the service suggests instead once this one is gone."""


@dataclass(frozen=True)
class CuratedModels:
    """The models of one service to offer, plus the ones hidden for retiring soon."""

    offered: tuple[ListedModel, ...] = ()
    retiring: tuple[ListedModel, ...] = ()
    """Pulled from the list but still served today, so a saved choice can be warned about."""
    also_served: tuple[str, ...] = ()
    """Names the service still accepts but the list does not show (aliases, older dated
    versions), so a saved choice among them is not called "not offered"."""

    @property
    def ids(self) -> list[str]:
        """Return the model IDs to show, in the order to show them."""
        return [model.id for model in self.offered]


@dataclass(frozen=True)
class ModelListing:
    """Model names plus where they came from."""

    models: list[str]
    source: ListingSource = "live"
    reason: Message | None = None
    """Why the list is not the service's own when *source* is ``failed`` (``None`` otherwise).

    A key and its data, worded by ``texts``: the plug-in that failed says *what* went wrong, and
    the sentence the teacher reads is not written below the adapters.
    """
    details: tuple[ListedModel, ...] = ()
    """Per-model extras (group, label, tooltip) when the service provides them."""
    retiring: tuple[ListedModel, ...] = ()
    """Models hidden from the list because they retire soon, kept for a warning."""
    also_served: tuple[str, ...] = ()
    """Names the service still accepts but the list does not show."""

    @property
    def cacheable(self) -> bool:
        """Whether the answer may be remembered for a while.

        A failed or empty answer is never remembered: a key entered or a server started a
        moment later must be noticed on the next look.
        """
        return bool(self.models) and self.source != "failed"

    def retiring_model(self, name: str) -> ListedModel | None:
        """Return the retiring model called *name*, or ``None`` when it is not retiring."""
        return next((model for model in self.retiring if model.id == name), None)

    def name_status(self, name: str) -> NameStatus:
        """Return what this list says about *name*.

        Only a live list can say a name is not served: a built-in list standing in does not know
        what the service accepts.
        """
        if name in self.models:
            return NameStatus.OFFERED
        if self.retiring_model(name) is not None:
            return NameStatus.RETIRING
        if name in self.also_served:
            return NameStatus.ALSO_SERVED
        return NameStatus.NOT_SERVED if self.source == "live" else NameStatus.UNKNOWN


class KeyState(StrEnum):
    """What asking a service with a key says about the key."""

    WORKS = "works"
    """The service answered with its own list: it took the key."""
    FAILED = "failed"
    """The service could not be asked with it; the reason says whether it refused the key."""
    UNCHECKED = "unchecked"
    """The service has no list to ask, so nothing was sent."""


@dataclass(frozen=True)
class KeyCheck:
    """The answer to "does this key work?", read from a model listing made with it."""

    state: KeyState
    reason: Message | None = None
    """Why the check failed (``None`` unless :attr:`state` is ``FAILED``)."""

    @classmethod
    def of(cls, listing: ModelListing) -> KeyCheck:
        """Return what *listing* says about the key it was asked with."""
        if listing.source == "live":
            return cls(KeyState.WORKS)
        if listing.source == "failed":
            return cls(KeyState.FAILED, listing.reason)
        return cls(KeyState.UNCHECKED)
