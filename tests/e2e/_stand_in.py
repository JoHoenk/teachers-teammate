"""The proofreading stand-in as the walk and its server both know it: its models and its words.

A bundle's walk proofreads against a server of its own (``tests/fakes/serve_stand_in.py``), and the
two sides must agree on the models it serves, on what it answers, and on the word that takes it
away.  They agree here, in a module
that imports no Qt and no app window — the server runs in a venv that only has to import the
answer schema — and that a bundle mounts beside the walk like the others (``tools/build/run_scripts.py``).
"""

from __future__ import annotations

import dataclasses

from teachers_teammate.application.engines._schemas import Category

# ── the proofreading ─────────────────────────────────────────────────────────
#: What the model writes in place of the last word of every text, and what it answers when the app
#: asks why.  The last word, whatever the reader made of it: the stand-in cannot know what a page
#: was read as, and one change per document is what the walk needs, the same on every machine.
PROOFREADING_WORD = "Zielwort"
PROOFREADING_EXPLANATION = "The student chose the wrong word."
#: The category the stand-in files its change under; ``word_choice`` is not a minor one, so the
#: list counts the item on its own.
PROOFREADING_CATEGORY: Category = "word_choice"
#: What the second model of the comparison writes in place of the same last word, so the two
#: models disagree at exactly one place.
COMPARE_WORD = "Vergleichswort"
#: The sentence the stand-in writes under the first line of every text it reviews.
REVIEW_REPORT = "The text is complete and consistent."

#: The models the proofreading stand-in serves: the tag the run proofreads with, and the second
#: model the compare window asks beside it.  Neither is in the catalog, so no run warns about the
#: memory it would need and nothing is downloaded.  The privacy journey's tags carry ``cloud``, so
#: ``classify_ollama`` makes that step *online* while the stand-in stays on this computer — the
#: question it walks.  ``tests.fakes.serve_stand_in`` serves them to a bundle, which has no
#: :class:`~tests.fakes.fake_ollama.FakeOllama` in the walk's process.
PROOFREADING_MODEL = "walkthrough-proofreader:1b"
COMPARE_MODEL = "walkthrough-second:1b"
PRIVACY_MODEL = "walkthrough-proofreader:cloud"
PRIVACY_COMPARE_MODEL = "walkthrough-second:cloud"

#: The stand-in's two models by the name ``--journey`` takes, one entry per journey that
#: proofreads; a walk that names no journey is the teacher's.
STAND_IN_MODELS: dict[str, tuple[str, str]] = {
    "teacher": (PROOFREADING_MODEL, COMPARE_MODEL),
    "maintenance": (PROOFREADING_MODEL, COMPARE_MODEL),
    "worksheets": (PROOFREADING_MODEL, COMPARE_MODEL),
    "privacy": (PRIVACY_MODEL, PRIVACY_COMPARE_MODEL),
    # The names journey is the privacy one and the name model's work on it: the same text leaves
    # this computer, so it is served the same pair.
    "names": (PRIVACY_MODEL, PRIVACY_COMPARE_MODEL),
    # The setup journey proofreads nothing: it names a model only because the file a bundle
    # reads must name one, and the assistant pulls the model the app suggests.
    "setup": (PROOFREADING_MODEL, COMPARE_MODEL),
}

#: The journeys whose stand-in holds no model when the walk starts: the setup journey's
#: assistant is the one that pulls a model, so it has to find none installed.
STAND_IN_EMPTY: frozenset[str] = frozenset({"setup"})


@dataclasses.dataclass(frozen=True)
class ProofreadingSetup:
    """A proofreading server and the model the walk asks: the stand-in's address, tag and words.

    The walk knows nothing else about the stand-in: it names what the run is pointed at and what
    the model answers — the word it writes in place of the last word of every text, and the
    sentence and category it explains each change with.
    """

    url: str
    model: str
    compare_model: str
    """A second model on the same server, which the compare window asks beside :attr:`model`."""
    word: str = PROOFREADING_WORD
    explanation: str = PROOFREADING_EXPLANATION
    category: Category = PROOFREADING_CATEGORY
    compare_word: str = COMPARE_WORD
    report: str = REVIEW_REPORT
    """The sentence the stand-in writes into every content review it answers."""


# ── the server ───────────────────────────────────────────────────────────────
#: The word that takes the stand-in away: the chat request whose text holds it, and every chat
#: request after it, is not answered at all — the connection ends, as it does when a server stops
#: in the middle of a run.  The walk writes it into a document, so it reaches the server wherever
#: it runs.
STOP_WORD = "midrunstop"
