"""The requests each evaluation setup sends, recorded before the tools moved.

An evaluation run measures a model on the requests the app sends, so a change to those requests
changes what a saved run measured.  :data:`GOLDENS` holds one digest per request body — the
messages, the answer shape and the options — and :data:`SHAPES` the small readable part of the
same body, so a changed digest says which request changed.  :func:`digest_of` is the one rule for
the digest of a body.

One entry moved with the tools' move onto the Engine API: ``text-first-1-long``, the app's exchange
with step ① alone.  The tools used to deny steps ② and ③ at the port, so step ① was cut to the
three-step budget; a run with *Corrections only* gives it the budget of the one request it sends.
The tools now send that, so the setup measures the run.
"""

from __future__ import annotations
import hashlib
import json
from typing import Any


def digest_of(body: dict[str, Any]) -> str:
    """Return the digest of one request body, in the canonical JSON form."""
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


#: One digest per request body, in the order the requests went out.
GOLDENS: dict[str, tuple[str, ...]] = {
    "one-request-review-3-long": (
        "bb2793c350289bc1c60238e20ef52f86a7c412fa3364e6bb9953d53469dbb003",
        "9425a14e5f630f7bd2018d934d5e6dd3427c9dffd92aaf90e0303f62d49a7830",
        "752699b83f4f91e7c5ba48e0afe186016e986934859ecddd3aef7da9a1642409",
        "bb2793c350289bc1c60238e20ef52f86a7c412fa3364e6bb9953d53469dbb003",
        "9425a14e5f630f7bd2018d934d5e6dd3427c9dffd92aaf90e0303f62d49a7830",
        "752699b83f4f91e7c5ba48e0afe186016e986934859ecddd3aef7da9a1642409",
        "bb2793c350289bc1c60238e20ef52f86a7c412fa3364e6bb9953d53469dbb003",
        "9425a14e5f630f7bd2018d934d5e6dd3427c9dffd92aaf90e0303f62d49a7830",
        "752699b83f4f91e7c5ba48e0afe186016e986934859ecddd3aef7da9a1642409",
        "bb2793c350289bc1c60238e20ef52f86a7c412fa3364e6bb9953d53469dbb003",
        "9425a14e5f630f7bd2018d934d5e6dd3427c9dffd92aaf90e0303f62d49a7830",
        "752699b83f4f91e7c5ba48e0afe186016e986934859ecddd3aef7da9a1642409",
        "bb2793c350289bc1c60238e20ef52f86a7c412fa3364e6bb9953d53469dbb003",
        "9425a14e5f630f7bd2018d934d5e6dd3427c9dffd92aaf90e0303f62d49a7830",
        "752699b83f4f91e7c5ba48e0afe186016e986934859ecddd3aef7da9a1642409",
        "bb2793c350289bc1c60238e20ef52f86a7c412fa3364e6bb9953d53469dbb003",
        "9425a14e5f630f7bd2018d934d5e6dd3427c9dffd92aaf90e0303f62d49a7830",
        "752699b83f4f91e7c5ba48e0afe186016e986934859ecddd3aef7da9a1642409",
        "41d181b531dabfc97a3ca139d78bb47288a4c53eedd5362c1d5b2708d495faa3",
        "4aaefb5cd159d728b5a0084e5685fb2657c2e103d245e924f7540b29c7cc3aa0",
        "2ec084ae2cd75b79ed69e2c346758ffe90e89edb013153db22cf0221782e9d79",
    ),
    "one-request-review-3-markdown": (
        "85d6e9ed9a46ead6c36a66980423f70671dbb6a44c653520eaa1256d65be3b37",
        "35ec1bc16af76a9dc5c48531b6c469beecec51e9c15b795b62bec75030cd5d6f",
        "e9b5e7d4fd778d25a8e38f3ebdc08d526eee07567de1ef2aca7439cc81f29684",
    ),
    "one-request-review-3-plain": (
        "9c53758a847269eb499679a908230f7fd6eb4554c82775061b5489dbad215957",
        "4e53f50d4e9d7133533124e4e6a8d382f6407e82d00387c556ab806b6a0cc0a2",
        "32e11394721fcb72542bc0e258109595902f8e672cf46ce039a546d93775e264",
    ),
    "one-request-text-1-long": (
        "752699b83f4f91e7c5ba48e0afe186016e986934859ecddd3aef7da9a1642409",
        "752699b83f4f91e7c5ba48e0afe186016e986934859ecddd3aef7da9a1642409",
        "752699b83f4f91e7c5ba48e0afe186016e986934859ecddd3aef7da9a1642409",
        "752699b83f4f91e7c5ba48e0afe186016e986934859ecddd3aef7da9a1642409",
        "752699b83f4f91e7c5ba48e0afe186016e986934859ecddd3aef7da9a1642409",
        "752699b83f4f91e7c5ba48e0afe186016e986934859ecddd3aef7da9a1642409",
        "2ec084ae2cd75b79ed69e2c346758ffe90e89edb013153db22cf0221782e9d79",
    ),
    "one-request-text-1-markdown": (
        "e9b5e7d4fd778d25a8e38f3ebdc08d526eee07567de1ef2aca7439cc81f29684",
    ),
    "one-request-text-1-plain": (
        "32e11394721fcb72542bc0e258109595902f8e672cf46ce039a546d93775e264",
    ),
    "text-first-1-long": (
        "66f4f6a07aeea9fd583f014933cc53e7ce4fc918d169043c25c5bb8db1c2296c",
        "5c41729bdff4011642b283050d1f262878842ff425242f1c01d3b3f27c657b73",
    ),
    "text-first-1-markdown": ("05c01e6b06dcd488d09a64eef6c6a2e95bc3330aa30be486f0b43f505c2a83d2",),
    "text-first-1-plain": ("e07387bf5542dbfb8dafbd0e0344975d61e869d8662863a2cd6b0bb04366fe47",),
    "text-first-3-long": (
        "6a065fa244c5176ddcaa88b952a47d8935a62d65ad3a885cfd158bcb88bd1bb0",
        "1424da90b2afc94676045dae3b9591c0e0e3fc7bfd9d61a026ef04d00e28ceb8",
        "6a065fa244c5176ddcaa88b952a47d8935a62d65ad3a885cfd158bcb88bd1bb0",
        "1424da90b2afc94676045dae3b9591c0e0e3fc7bfd9d61a026ef04d00e28ceb8",
        "6a065fa244c5176ddcaa88b952a47d8935a62d65ad3a885cfd158bcb88bd1bb0",
        "1424da90b2afc94676045dae3b9591c0e0e3fc7bfd9d61a026ef04d00e28ceb8",
        "6a065fa244c5176ddcaa88b952a47d8935a62d65ad3a885cfd158bcb88bd1bb0",
        "1424da90b2afc94676045dae3b9591c0e0e3fc7bfd9d61a026ef04d00e28ceb8",
        "045b0be0bc61c362ffd96cf7195a08300357e4f876830d772172d67d890d0ecd",
        "0cdda9e9bea4791919bce73113be153c67472798194a36fade1752b039957017",
    ),
    "text-first-3-markdown": (
        "05c01e6b06dcd488d09a64eef6c6a2e95bc3330aa30be486f0b43f505c2a83d2",
        "d1380d68f7aea3185adf15ce0c9cc832d871a3df7a5ef325b1b713ee84077b86",
    ),
    "text-first-3-plain": (
        "e07387bf5542dbfb8dafbd0e0344975d61e869d8662863a2cd6b0bb04366fe47",
        "b085fdc4ba8c85a642950d5236123b5306adc2c50012c51fe46a47f9bbcf8b84",
    ),
}

#: The readable part of each of those requests: model, thinking, options, answer shape, lengths.
SHAPES: dict[str, tuple[tuple[Any, ...], ...]] = {
    "one-request-review-3-long": (
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2140, 2842),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2140, 3183),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1097, 2813),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2140, 2842),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2140, 3183),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1097, 2813),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2140, 2842),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2140, 3183),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1097, 2813),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2140, 2842),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2140, 3183),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1097, 2813),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2140, 2842),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2140, 3183),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1097, 2813),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2140, 2842),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2140, 3183),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1097, 2813),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2140, 2554),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2140, 2895),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1097, 2525),
    ),
    "one-request-review-3-markdown": (
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2484, 116),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2484, 457),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1441, 87),
    ),
    "one-request-review-3-plain": (
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2140, 103),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 2140, 444),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1097, 74),
    ),
    "one-request-text-1-long": (
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1097, 2813),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1097, 2813),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1097, 2813),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1097, 2813),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1097, 2813),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1097, 2813),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1097, 2525),
    ),
    "one-request-text-1-markdown": (
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1441, 87),
    ),
    "one-request-text-1-plain": (
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 1097, 74),
    ),
    "text-first-1-long": (
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 746, 11512),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 746, 7864),
    ),
    "text-first-1-markdown": (
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 746, 143),
    ),
    "text-first-1-plain": (
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 746, 133),
    ),
    "text-first-3-long": (
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 746, 4824),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 746, 4824),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 746, 4824),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 746, 4824),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 746, 4824),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 746, 4824),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 746, 4824),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 746, 4824),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 746, 344),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 746, 344),
    ),
    "text-first-3-markdown": (
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 746, 143),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 746, 143),
    ),
    "text-first-3-plain": (
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, None, 746, 133),
        ("gemma4:e4b", False, {"num_ctx": 8192, "temperature": 0.2}, "structured", 746, 133),
    ),
}
