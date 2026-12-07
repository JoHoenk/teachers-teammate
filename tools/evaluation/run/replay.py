"""Steps ② and ③ replayed on the step-① answers of a stored run (``evaluate replay``).

A stored run keeps each text's corrected text, which is what step ① made of it.  A replay sends
steps ② and ③ again on that text, so a setup of the later steps (step ③ on or off) is measured on
the same corrections and without the cost of step ①.

The chain is the app's: ``ChunkingCorrector`` around ``ExchangeCorrector`` around
:class:`ReplayExchange`, which takes step ①'s text from the store and hands it to
:meth:`~teachers_teammate.application.engines.TextFirstExchange.review`.
A long text is cut where the app cuts it today, and the stored corrected text is cut at the same
places (:func:`corrected_pieces`), so each piece's review is the one the app makes of it.  A text
whose step ① failed stays failed and sends nothing.  The stretches step ① left out are counted as
the stored answer counts them, but they get no note: the store does not keep them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from teachers_teammate.application.engines import (
    APP_EXCHANGES,
    ChunkingCorrector,
    ExchangeCorrector,
    ExchangeResult,
    TextFirstExchange,
    build_exchange,
)
from teachers_teammate.domain.engine_specs import ProofreadSpec, steps_of
from teachers_teammate.domain.formatted_text import PLAIN
from teachers_teammate.domain.offset_map import OffsetMap
from teachers_teammate.domain.proofreading.result import ExchangeKind
from teachers_teammate.domain.providers import OLLAMA_PROVIDER
from teachers_teammate.messages import detail
from teachers_teammate.tool_composition import tool_connections, tool_notation

from ..core import axes
from ..core.axis_table import axis_label, axis_values, plain
from ..core.languages import LANGUAGE_NAMES
from ..core.modes import Exchange, Step
from ..core.records import RunFile, RunHeader, TestRecord, text_id
from ..store import reader
from .app_corrector import CorrectorFactory
from .runner import WARM_UP_TEXT

if TYPE_CHECKING:
    from teachers_teammate.application.engines import ProofreadContext
    from teachers_teammate.application.ports import ModelPort
    from teachers_teammate.domain.proofreading.result import ExchangeCost, StepName
    from teachers_teammate.domain.request_profile import RequestProfile
    from teachers_teammate.domain.text_chunks import Chunk

    from .recording import PortFor

REPLAY_STEPS: tuple[Step, ...] = (Step.EXPLAIN, Step.UNCLEAR)
"""The steps a replay can send; step ① is the stored run's."""

WARM_UP_CORRECTED = "Dies ist ein Test."
"""The warm-up's step-① text: one edit, so step ② sends one request and the model loads."""

SAME_REQUEST: tuple[str, ...] = (
    "model",
    "model_digest",
    "step_one_prompt",
    "temperature",
    "sampling",
    "compact_json",
    "num_ctx",
)
"""The axes a replay shares with its source: the model and the request step ① was made with."""


@dataclass(frozen=True)
class Stored:
    """What step ① left of one piece: its corrected text, or the failure of its text."""

    corrected: str = ""
    failed: bool = False
    warning: str = ""
    left_out: int = 0
    """The stretches step ① left out of the whole text, counted on its first piece."""


@dataclass(frozen=True)
class ReplaySource:
    """A stored run whose step-① answers a replay reviews."""

    path: Path
    run: RunFile

    @property
    def header(self) -> RunHeader:
        """Return the stored run's header."""
        return self.run.header

    @property
    def series(self) -> str:
        """Return the hash a replay records as its ``replay`` axis: the source's series key.

        The series key leaves out the repeat, so the replays of a setup's repeats pool like the
        repeats themselves.
        """
        return axes.series_key_sha256(self.header)


def read_source(path: Path) -> ReplaySource:
    """Return the stored run at *path* as the source of a replay.

    Raises:
        FormatError: if the file is not a run file this reader knows.
        OSError: if it cannot be read.
    """
    return ReplaySource(path=path, run=reader.read_run(path))


def source_problem(source: ReplaySource) -> str | None:
    """Return why *source* cannot be replayed, or ``None``.

    Only the app's exchange keeps step ①'s own text; a replay of a replay would review a copy; an
    incomplete run has texts without a step-① answer.
    """
    protocol = source.header.protocol
    name = source.path.name
    if protocol.exchange is not Exchange.TEXT_FIRST or Step.CORRECT not in protocol.steps:
        return f"{name}: only a run of the text-first exchange's step ① can be replayed"
    if protocol.replay:
        return f"{name}: is itself a replay; replay the run it was made from"
    if len(source.run.answers) < source.header.input.texts:
        return (
            f"{name}: answers {len(source.run.answers)} of {source.header.input.texts} texts; "
            "finish the run first"
        )
    return None


def request_mismatch(source: RunHeader, replay: RunHeader) -> str | None:
    """Return how *replay* would ask otherwise than *source* asked step ①, or ``None``.

    A replay names the source's model and step-① request, so they must be what the server holds
    and the tools send now: another digest is other weights.
    """
    before = axis_values(source.protocol)
    now = axis_values(replay.protocol)
    differ = [
        f"{name} {axis_label(name, before[name])} → {axis_label(name, now[name])}"
        for name in SAME_REQUEST
        if plain(before[name]) != plain(now[name])
    ]
    if not differ:
        return None
    return "the replay would not ask as its source asked: " + "; ".join(differ)


def corrected_pieces(source: str, corrected: str, chunks: Sequence[Chunk]) -> tuple[str, ...]:
    """Return *corrected* cut where *chunks* cut *source*: one corrected piece per chunk.

    Each chunk's span in the source is mapped into the corrected text through the word diff; the
    gaps between the pieces are the corrected text's own layout and are left out, as the app joins
    the pieces with the source's separators.

    Raises:
        ValueError: if the chunks do not make up *source*, or a gap between two mapped pieces holds
            a word, so the corrected text cannot be cut there.
    """
    if "".join(chunk.text + chunk.separator for chunk in chunks) != source:
        raise ValueError("the pieces do not make up the text")
    offsets = OffsetMap.between(source, corrected)
    spans: list[tuple[int, int]] = []
    start = 0
    for chunk in chunks:
        end = start + len(chunk.text)
        spans.append((offsets.start(start), offsets.end(end)))
        start = end + len(chunk.separator)
    bounds = [0, *(edge for span in spans for edge in span), len(corrected)]
    gaps = [corrected[bounds[i] : bounds[i + 1]] for i in range(0, len(bounds), 2)]
    if any(gap.strip() for gap in gaps) or sorted(bounds) != bounds:
        raise ValueError("a word of the corrected text lies between two pieces")
    return tuple(corrected[begin:end] for begin, end in spans)


def stored_table(
    run: RunFile, records: Sequence[TestRecord], splitter: ChunkingCorrector
) -> dict[str, Stored]:
    """Return step ①'s answer for every piece the app sends of *records*, keyed by the piece.

    The warm-up's text is in it too.  A piece of only whitespace is never sent, so it is left out.

    Raises:
        ValueError: naming the text, if a stored answer is of another text, a record has no
            stored answer, its corrected text cannot be cut, or two texts share a piece that step ①
            answered differently.
    """
    answers = {answer.text: answer for answer in run.answers}
    table: dict[str, Stored] = {WARM_UP_TEXT: Stored(corrected=WARM_UP_CORRECTED)}
    for record in records:
        name = text_id(record)
        answer = answers.get(name)
        if answer is None:
            raise ValueError(f"{name}: the run has no answer for it")
        if answer.text_sha256 != record.text_sha256:
            raise ValueError(f"{name}: the stored answer is of another text")
        chunks = splitter.split(record.source, LANGUAGE_NAMES[record.language], text_format=PLAIN)
        sources = (record.source,) if chunks is None else tuple(chunk.text for chunk in chunks)
        if answer.failed:
            corrected: tuple[str, ...] = ("",) * len(sources)
        elif chunks is None:
            corrected = (answer.output,)
        else:
            try:
                corrected = corrected_pieces(record.source, answer.output, chunks)
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from None
        first = True
        for piece, text in zip(sources, corrected, strict=True):
            if not piece.strip():
                continue
            entry = Stored(
                corrected=text,
                failed=answer.failed,
                warning=answer.warning if answer.failed else "",
                left_out=answer.left_out if first else 0,
            )
            first = False
            if table.setdefault(piece, entry) != entry:
                raise ValueError(f"{name}: a piece of it is in another text, answered otherwise")
    return table


class ReplayExchange:
    """The text-first exchange with step ①'s answer taken from the store.

    Everything but :meth:`proofread` is the wrapped exchange's own, so the budget a text is cut by
    and the prompts are the app's.
    """

    kind: ExchangeKind = ExchangeKind.TEXT_FIRST
    id: str = ExchangeKind.TEXT_FIRST.value

    def __init__(self, inner: TextFirstExchange, stored: Mapping[str, Stored]) -> None:
        self._inner = inner
        self._stored = stored

    def proofread(self, source: str, ctx: ProofreadContext) -> ExchangeResult:
        """Return the review steps ② and ③ make of the stored step-① text of *source*.

        Raises:
            KeyError: if the store has no step-① answer for *source*; :func:`stored_table` holds
                one for every piece the app sends.
        """
        entry = self._stored[source]
        if entry.failed:
            return ExchangeResult(
                text=source, failed=True, warnings=(detail(entry.warning),) if entry.warning else ()
            )
        result = self._inner.review(source, entry.corrected, ctx)
        return replace(result, left_out=entry.left_out) if entry.left_out else result

    def max_text_chars(self, ctx: ProofreadContext) -> int | None:
        """Return the wrapped exchange's budget, so a text is cut where the app cuts it."""
        return self._inner.max_text_chars(ctx)

    def prompts(
        self, profile: RequestProfile, *, steps: tuple[StepName, ...]
    ) -> tuple[tuple[StepName, str], ...]:
        """Return the wrapped exchange's prompts."""
        return self._inner.prompts(profile, steps=steps)

    def cost_model(self) -> ExchangeCost:
        """Return the wrapped exchange's cost."""
        return self._inner.cost_model()


def _replay_spec(profile: RequestProfile) -> ProofreadSpec:
    """Return the spec a replay proofreads with: every step *profile* lets run.

    Step ① is answered from the store; step ③ runs only when the replay asks it and the profile
    allows it (:func:`replay_profile`).
    """
    return ProofreadSpec(
        profile=profile, steps=steps_of(review=True, unclear=profile.unclear_check)
    )


def replay_profile(profile: RequestProfile, steps: Sequence[Step]) -> RequestProfile:
    """Return *profile* with step ③ only when *steps* asks for it and the profile allows it."""
    return replace(profile, unclear_check=profile.unclear_check and Step.UNCLEAR in steps)


_OFFLINE_URL = "http://replay.invalid"
"""The server of a replay that only cuts texts: its port is built, never asked."""


def _text_first(port: ModelPort) -> TextFirstExchange:
    """Return the app's text-first exchange on *port*, the connection to the model."""
    exchange = build_exchange(
        ExchangeKind.TEXT_FIRST.value,
        port,
        exchanges=APP_EXCHANGES,
        notation=tool_notation(),
    )
    if not isinstance(exchange, TextFirstExchange):
        raise TypeError(f"the text-first exchange is a {type(exchange).__name__}")
    return exchange


def _cut_only_port(model: str, *, num_ctx: int) -> ModelPort:
    """Return the connection of a replay that only cuts texts: its server is never reached."""
    return tool_connections(_OFFLINE_URL, timeout=1.0).open(
        OLLAMA_PROVIDER, model, window=num_ctx, temperature=0.0
    )


def check_source(
    source: ReplaySource,
    records: Sequence[TestRecord],
    *,
    profile: RequestProfile,
    steps: Sequence[Step],
    num_ctx: int,
) -> str | None:
    """Return why the step-① answers of *source* cannot be replayed on *records*, or ``None``.

    Builds the table a session builds, without a server: the budget a text is cut by is local.
    """
    exchange = _text_first(_cut_only_port(source.header.protocol.model, num_ctx=num_ctx))
    splitter = ChunkingCorrector(
        ExchangeCorrector(exchange, spec=_replay_spec(replay_profile(profile, steps)))
    )
    try:
        stored_table(source.run, records, splitter)
    except ValueError as error:
        return f"{source.path.name}: {error}"
    return None


def replay_factory(
    ports: PortFor,
    *,
    profile: RequestProfile,
    steps: Sequence[Step],
    source: ReplaySource,
    records: Sequence[TestRecord],
) -> CorrectorFactory:
    """Return a factory building the replay chain of *source* on *ports*.

    The temperature the factory is asked for is not used: steps ② and ③ are asked at the
    profile's own.
    """
    chosen = replay_profile(profile, steps)

    def build(model: str, temperature: float) -> ChunkingCorrector:  # noqa: ARG001  # see above
        exchange = _text_first(ports(model))
        spec = _replay_spec(chosen)
        splitter = ChunkingCorrector(ExchangeCorrector(exchange, spec=spec))
        table = stored_table(source.run, records, splitter)
        return ChunkingCorrector(ExchangeCorrector(ReplayExchange(exchange, table), spec=spec))

    return build


__all__ = [
    "REPLAY_STEPS",
    "SAME_REQUEST",
    "WARM_UP_CORRECTED",
    "ReplayExchange",
    "ReplaySource",
    "Stored",
    "check_source",
    "corrected_pieces",
    "read_source",
    "replay_factory",
    "replay_profile",
    "request_mismatch",
    "source_problem",
    "stored_table",
]
