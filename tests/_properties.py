"""The examples the property tests draw from.

``word_diff`` anchors a review on a plain text, the offset maps move a position through one, and
the chunking and the sentence split cover one; the properties over all of them hold over plain
texts.  The strategies here make such a text out of words the tokenizer keeps whole, joined by one
space, and a pair of a raw text and a corrected one that differs from it by whole words.
"""

from __future__ import annotations

import hypothesis.strategies as st

#: One word of a plain text: letters, optionally followed by one mark of punctuation.
WORD = st.from_regex(r"[A-Za-zÄÖÜäöüß]{1,8}[.,!?]?", fullmatch=True)

#: The words of a text, in order.
WORDS = st.lists(WORD, max_size=12)

#: A plain text: its words, joined by one space.
PLAIN = WORDS.map(" ".join)

#: What becomes of one word of the raw text in the corrected one.
_ACTION = st.sampled_from(["keep", "replace", "insert", "drop"])


@st.composite
def word_replacements(draw: st.DrawFn) -> tuple[str, str]:
    """Draw a raw text and a corrected text whose words stand one to one in it.

    A word is either kept or replaced, so the two texts have the same layout: the hunks applied
    to the raw text must give the corrected one character for character.
    """
    raw: list[str] = []
    corrected: list[str] = []
    for _ in range(draw(st.integers(max_value=12))):
        word = draw(WORD)
        raw.append(word)
        corrected.append(word if draw(st.booleans()) else draw(WORD))
    return " ".join(raw), " ".join(corrected)


@st.composite
def word_edits(draw: st.DrawFn) -> tuple[str, str]:
    """Draw a raw text and a corrected text that differs from it by whole words.

    A word is kept, replaced, followed by a new one, or gone; the two texts are joined by one
    space each, so a dropped word leaves the layout to the diff as well.
    """
    raw: list[str] = []
    corrected: list[str] = []
    for _ in range(draw(st.integers(max_value=12))):
        word = draw(WORD)
        raw.append(word)
        action = draw(_ACTION)
        if action == "keep":
            corrected.append(word)
        elif action == "replace":
            corrected.append(draw(WORD))
        elif action == "insert":
            corrected.extend((word, draw(WORD)))
    return " ".join(raw), " ".join(corrected)
