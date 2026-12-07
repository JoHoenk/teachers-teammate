"""The single-shot timer of the windows: a debounce, a retry or a delayed label.

Starting it while it runs starts the wait again rather than adding a second call.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, QTimer


def single_shot(parent: QObject, interval_ms: int, slot: Callable[[], object]) -> QTimer:
    """Return a stopped timer that calls *slot* once, *interval_ms* after it is started."""
    timer = QTimer(parent)
    timer.setSingleShot(True)
    timer.setInterval(interval_ms)
    timer.timeout.connect(slot)
    return timer
