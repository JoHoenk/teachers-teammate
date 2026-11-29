"""The colours, font sizes and widget looks still written outside the theme module.

Every entry is a ``(path, finding)`` pair the ratchet test tolerates: a colour, a
``font-size`` or one of the calls that set a look, as ``tools/style/inventory.py`` names it.
The dictionary only shrinks — an entry that matches no finding fails the test too, so a step
that moves a value into ``gui/_theme.py`` deletes its entry instead of leaving it behind.

A size the teacher chooses is no style of the theme: that one is exempt in the inventory,
not here.

Written from the output of ``tools/style/inventory.py``.
"""

from __future__ import annotations

#: The findings still written at a call site, by module.
ALLOWED: dict[str, frozenset[str]] = {}
