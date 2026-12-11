"""Unit tests for teachers_teammate.domain.model_listing."""

from __future__ import annotations

import pytest

from teachers_teammate.domain.model_listing import (
    KeyCheck,
    KeyState,
    ListedModel,
    ModelListing,
    NameStatus,
)
from teachers_teammate.messages import model_list_no_key


@pytest.mark.parametrize(
    ("listing", "cacheable"),
    [
        (ModelListing(["a"]), True),
        (ModelListing(["a"], "builtin"), True),
        (ModelListing(["a"], "failed", model_list_no_key("OpenAI")), False),
        (ModelListing([]), False),
    ],
)
def test_only_a_non_empty_answer_that_did_not_fail_is_cacheable(
    listing: ModelListing, cacheable: bool
) -> None:
    """
    Given  a listing that is live, built-in, failed or empty
    When   cacheable is read
    Then   only a non-empty live or built-in one may be remembered, so a key entered or a
           server started a moment later is noticed on the next look
    """
    assert listing.cacheable is cacheable


_LIVE = ModelListing(
    ["m-small"],
    also_served=("m-small-2501",),
    retiring=(ListedModel("m-large-2407"),),
)


@pytest.mark.parametrize(
    ("listing", "name", "status"),
    [
        (_LIVE, "m-small", NameStatus.OFFERED),
        (_LIVE, "m-large-2407", NameStatus.RETIRING),
        (_LIVE, "m-small-2501", NameStatus.ALSO_SERVED),
        (_LIVE, "m-gone", NameStatus.NOT_SERVED),
        (
            ModelListing(["m-small"], "failed", model_list_no_key("Mistral")),
            "m-gone",
            NameStatus.UNKNOWN,
        ),
        (ModelListing(["m-small"], "builtin"), "m-gone", NameStatus.UNKNOWN),
    ],
)
def test_a_name_is_offered_retiring_also_served_or_not_served(
    listing: ModelListing, name: str, status: NameStatus
) -> None:
    """
    Given  a live list with an offered, a retiring and an also-served name, and two lists that
           are not the service's own
    When   the status of a name is read
    Then   the live list says which of the four the name is, and only a live list calls a name
           it does not hold not served
    """
    assert listing.name_status(name) is status


@pytest.mark.parametrize(
    ("listing", "check"),
    [
        (ModelListing(["a"]), KeyCheck(KeyState.WORKS)),
        (ModelListing(["a"], "builtin"), KeyCheck(KeyState.UNCHECKED)),
        (
            ModelListing(["a"], "failed", model_list_no_key("OpenAI")),
            KeyCheck(KeyState.FAILED, model_list_no_key("OpenAI")),
        ),
    ],
)
def test_what_a_listing_says_about_the_key_it_was_asked_with(
    listing: ModelListing, check: KeyCheck
) -> None:
    """
    Given  a listing that is live, built-in or failed
    When   it is read as a key check
    Then   a live one says the key works, a failed one passes its reason on, and a built-in one
           says the key was not tried
    """
    assert KeyCheck.of(listing) == check
