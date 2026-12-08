"""The request the app's own update check puts on the wire."""

from __future__ import annotations

from urllib.request import Request

import pytest

import teachers_teammate
from teachers_teammate.composition import build_app_services
from teachers_teammate.domain.releases import RELEASES_API


@pytest.mark.criterion("Check_For_Updates_At_Start_Sends_Nothing_About_Me")
def test_the_check_sends_one_plain_request_for_the_newest_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Given  the app's services as a released build has them
    When   they are asked for a newer release
    Then   one request without a body goes to the project's release address, with no header but
           the answer's format
    """
    sent: list[Request] = []

    def offline(request: Request, **_kwargs: object) -> None:
        sent.append(request)
        raise OSError("offline")

    monkeypatch.setattr("teachers_teammate.infrastructure.release_feed.urlopen", offline)
    monkeypatch.setattr(teachers_teammate, "__version__", "0.9.0")

    build_app_services().releases.newer_release()

    assert [(request.full_url, request.data, request.header_items()) for request in sent] == [
        (RELEASES_API, None, [("Accept", "application/vnd.github+json")])
    ]
