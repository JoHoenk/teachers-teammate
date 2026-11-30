"""A release feed that answers with what a test needs, and counts the asks.

The real feed reads GitHub over HTTPS; a test that watches what a start-up asks for gets its
answers here instead, and reads the count afterwards.
"""

from __future__ import annotations

from teachers_teammate.application.ports import ReleaseFeed


class FakeReleaseFeed:
    """A feed that answers the same release every time, counting how often it was asked."""

    def __init__(
        self,
        tag: str = "v1.0.0",
        url: str = "https://example.invalid/release",
    ) -> None:
        self.tag = tag
        self.url = url
        #: How often the app asked, which is what a test of a start-up reads.
        self.asked = 0

    def latest(self) -> tuple[str, str]:
        """Return the release this feed reports, counting the ask."""
        self.asked += 1
        return self.tag, self.url


def as_release_feed(feed: FakeReleaseFeed) -> ReleaseFeed:
    """Return *feed* as the port the services take, so the type checker holds the fake to it."""
    return feed
