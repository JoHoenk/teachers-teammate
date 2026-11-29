"""Deliver what the GUI thread has queued, for the conftest fixture and the GUI harness."""

from __future__ import annotations


def deliver_queued_events() -> None:
    """Deliver queued signals and deferred deletes, and run what they post in turn."""
    from PySide6.QtCore import QCoreApplication, QEvent  # noqa: PLC0415

    if QCoreApplication.instance() is None:  # no GUI in this target
        return
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QCoreApplication.sendPostedEvents()
    QCoreApplication.processEvents()
