"""Developer tool: which Mistral models the global and the EU endpoint serve.

NOT run in CI - it needs network access and a Mistral key.  Mistral's documentation says only that
a regional endpoint "only serves models hosted in that region" and names no list, so the one way
to know is to ask both endpoints.  Run it after editing the Mistral entries of
``teachers_teammate/domain/providers.py``, and whenever Mistral changes its models::

    export MISTRAL_API_KEY=...        # in your own shell: the key is read from here only
    bazel run //tools/dev:compare_mistral_regions

Both endpoints are asked the way the app asks them: the two declarations of ``PROVIDERS``, and
each provider's model list through the *ProviderPlugins* port.  What the app does with a name is
``ModelListing.name_status``, the rule the Settings window asks, so the report agrees with it: the
models a teacher is offered, the ones retiring, the ones still accepted under another name, which
endpoint offers a model alone, and, for every model of the built-in list, whether each endpoint
serves it.  Nothing is compared unless both endpoints answer: the built-in list the app shows
instead of an answer is not the endpoint's, so the report is then each endpoint's summary line.

The report does not show the entries the app hides (code, audio, embedding, archived models) or
the fields of a raw entry: the port gives the curated list only.  The key is never printed and
never taken from the command line.

Exit code: 0 when both endpoints answered, 1 when one did not, 2 when no key is set.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
import os
import sys

from teachers_teammate.application.ports import ProviderPlugins
from teachers_teammate.application.tool_composition import tool_providers
from teachers_teammate.domain.model_listing import ModelListing, NameStatus
from teachers_teammate.domain.providers import PROVIDERS, ProviderInfo
from teachers_teammate.messages import plain_text

ENDPOINTS: dict[str, str] = {"global": "mistral", "EU": "mistral_eu"}
"""The endpoints compared, by the name the report calls them, and the provider each one is."""

_KINDS = (NameStatus.OFFERED, NameStatus.RETIRING, NameStatus.ALSO_SERVED)
"""What the app does with a name an endpoint answered with, in the order the report lists them."""


@dataclass(frozen=True)
class Status:
    """What the app does with one model name an endpoint answered with."""

    kind: NameStatus
    detail: str = ""

    def __str__(self) -> str:
        return f"{self.kind}: {self.detail}" if self.detail else self.kind


@dataclass(frozen=True)
class Served:
    """One endpoint's answer: the models it serves, and what the app does with each."""

    provider: str
    listing: ModelListing

    @property
    def answered(self) -> bool:
        """Whether the answer is the endpoint's own, not the built-in list standing in."""
        return self.listing.source == "live"

    @property
    def names(self) -> frozenset[str]:
        """Return every name the endpoint answers to: offered, retiring or still accepted.

        Empty when the endpoint did not answer: the built-in list standing in is not its own.
        """
        if not self.answered:
            return frozenset()
        return frozenset(
            {
                *self.listing.models,
                *(model.id for model in self.listing.retiring),
                *self.listing.also_served,
            }
        )

    @property
    def offered(self) -> frozenset[str]:
        """Return the names the app offers for a teacher (none when the endpoint did not answer)."""
        return frozenset(self.listing.models) if self.answered else frozenset()

    @property
    def status(self) -> Mapping[str, Status]:
        """Return what the app does with each of its names, by name."""
        return {name: status_of(name, self.listing) for name in self.names}


def status_of(name: str, listing: ModelListing) -> Status:
    """Return what the app does with *name*, given the list the endpoint answered with."""
    kind = listing.name_status(name)
    if kind is NameStatus.RETIRING:
        retiring = listing.retiring_model(name)
        return Status(kind, str(retiring.retires_on or "") if retiring else "")
    if kind is NameStatus.ALSO_SERVED:
        return Status(kind, "alias or older version of an offered model")
    return Status(kind)


@dataclass(frozen=True)
class Comparison:
    """The two endpoints side by side."""

    global_: Served
    eu: Served
    builtin: tuple[tuple[str, bool, bool], ...]
    """``(name, served on the global endpoint, served on the EU endpoint)`` per built-in model."""

    @property
    def complete(self) -> bool:
        """Whether both endpoints answered, so the two can be compared."""
        return self.global_.answered and self.eu.answered

    @property
    def only_global(self) -> list[str]:
        """Return the names the app would list for the global endpoint only."""
        return sorted(self.global_.offered - self.eu.offered)

    @property
    def only_eu(self) -> list[str]:
        """Return the names the app would list for the EU endpoint only."""
        return sorted(self.eu.offered - self.global_.offered)

    @property
    def rows(self) -> list[tuple[str, bool, bool, str]]:
        """Return every name of either endpoint as ``(name, on global, on EU, what the app does)``.

        Ordered by what the app does with the name (offered first), then by name.  When the two
        endpoints disagree about a name, the text says both.
        """
        rows: list[tuple[int, str, bool, bool, str]] = []
        for name in sorted({*self.global_.status, *self.eu.status}):
            on_global, on_eu = name in self.global_.status, name in self.eu.status
            seen = self.global_.status.get(name), self.eu.status.get(name)
            first = seen[0] or seen[1]
            if seen[0] and seen[1] and seen[0] != seen[1]:
                text = f"global: {seen[0]} / EU: {seen[1]}"
            else:
                text = str(first)
            rows.append((_KINDS.index(first.kind) if first else 0, name, on_global, on_eu, text))
        rows.sort(key=lambda row: (row[0], row[1]))
        return [(name, on_global, on_eu, text) for _, name, on_global, on_eu, text in rows]


def compare(answers: Mapping[str, ModelListing], builtin: Sequence[str]) -> Comparison:
    """Return the two endpoints' answers compared, with each *builtin* model looked up."""
    served = {name: Served(ENDPOINTS[name], listing) for name, listing in answers.items()}
    global_, eu = served["global"], served["EU"]
    return Comparison(
        global_,
        eu,
        tuple((name, name in global_.names, name in eu.names) for name in builtin),
    )


def builtin_models(declared: Sequence[ProviderInfo]) -> list[str]:
    """Return every model the declarations offer, once each, in the order they name them."""
    return list(dict.fromkeys(name for info in declared for name in info.models))


def _yes_no(value: bool) -> str:
    return "yes" if value else "NO"


def _summary(name: str, served: Served) -> str:
    """Return the one line that says what *name* answered with, or why it could not be asked."""
    if not served.answered:
        reason = served.listing.reason
        said = plain_text(reason, own_words=False) if reason else "no reason"
        return f"{name.ljust(6)}  {served.provider}: did not answer ({said})"
    counts = Counter(status.kind for status in served.status.values())
    parts = ", ".join(f"{counts[kind]} {kind}" for kind in _KINDS if counts[kind])
    return f"{name.ljust(6)}  {served.provider}: {len(served.names)} models ({parts or 'none'})"


def _all_models(comparison: Comparison) -> list[str]:
    """Return the table of every name either endpoint answered with."""
    rows = comparison.rows
    width = max((len(name) for name, *_ in rows), default=len("model"))
    lines = [f"All models ({len(rows)}):", f"  {'model'.ljust(width)}  global  EU     in the app"]
    for name, on_global, on_eu, text in rows:
        lines.append(
            f"  {name.ljust(width)}  {('yes' if on_global else '-').ljust(6)}  "
            f"{('yes' if on_eu else '-').ljust(5)}  {text}"
        )
    return lines


def format_report(comparison: Comparison) -> str:
    """Return the report of *comparison* as text."""
    summaries = [_summary("global", comparison.global_), _summary("EU", comparison.eu)]
    if not comparison.complete:
        return "\n".join([*summaries, "", "Not compared: both endpoints have to answer."])
    lines = [
        *summaries,
        "",
        *_all_models(comparison),
        "",
        "Built-in list (what the app offers when a live list is not available):",
    ]
    width = max((len(name) for name, _, _ in comparison.builtin), default=0)
    lines.append(f"  {'model'.ljust(width)}  global  EU")
    for name, on_global, on_eu in comparison.builtin:
        lines.append(f"  {name.ljust(width)}  {_yes_no(on_global).ljust(6)}  {_yes_no(on_eu)}")
    lines += ["", f"Offered on the global endpoint only ({len(comparison.only_global)}):"]
    lines += [f"  {name}" for name in comparison.only_global] or ["  (none)"]
    lines += ["", f"Offered on the EU endpoint only ({len(comparison.only_eu)}):"]
    lines += [f"  {name}" for name in comparison.only_eu] or ["  (none)"]
    return "\n".join(lines)


def _key(provider: str) -> str:
    """Return the key *provider* declares, read from its environment variable only."""
    return os.environ.get(PROVIDERS[provider].env_key, "").strip()


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    """Return the parsed command line (there are no options; ``--help`` explains the tool)."""
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").splitlines()[0],
        epilog="The key is read from the MISTRAL_API_KEY environment variable.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, *, providers: ProviderPlugins | None = None) -> int:
    """Ask both endpoints for their models and print the comparison.

    *providers* is the port the endpoints are asked through; ``None`` uses the app's plug-ins.
    """
    _parse(argv)
    # A failure the plug-in expected is the summary line's; only a bug's frames go to stderr.
    logging.basicConfig(level=logging.ERROR, stream=sys.stderr)
    keys = {name: _key(provider) for name, provider in ENDPOINTS.items()}
    for name, provider in ENDPOINTS.items():
        if not keys[name]:
            print(f"{PROVIDERS[provider].env_key} is not set", file=sys.stderr)
            return 2
    online = providers or tool_providers()
    answers = {
        name: online.models(provider, api_key=keys[name]) for name, provider in ENDPOINTS.items()
    }
    declared = [PROVIDERS[provider] for provider in ENDPOINTS.values()]
    comparison = compare(answers, builtin_models(declared))
    print(format_report(comparison))
    return 0 if comparison.complete else 1


if __name__ == "__main__":
    sys.exit(main())
