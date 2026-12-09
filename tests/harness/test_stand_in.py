"""The proofreading stand-in of a bundle walk: the server, the file it writes, and the walk's read.

A bundle's walk cannot share a test's server, so ``tests/fakes/serve_stand_in.py`` runs one of its
own and ``walkthrough.py --proofreading <file>`` reads where it listens.  The two ends meet in that
file, and the checks here hold each end to it.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import urllib.error
import urllib.request

import pytest

from teachers_teammate.domain.data_location import is_ollama_cloud_model
from tests.e2e import walkthrough
from tests.e2e._stand_in import PROOFREADING_WORD, STAND_IN_MODELS, ProofreadingSetup
from tests.fakes import serve_stand_in

#: A command for the stand-in to serve while it runs: it reads the file, asks the server and
#: ends with the status it is given.
ASKS_THE_SERVER = (
    "import json, sys, urllib.request;"
    "said = json.load(open(sys.argv[1]));"
    "urllib.request.urlopen(said['url'] + '/api/tags', timeout=30).read();"
    "sys.exit(int(sys.argv[2]))"
)


def test_the_stand_in_serves_while_its_command_runs_and_returns_the_status(tmp_path: Path) -> None:
    """
    Given  a command that reads the stand-in's file, asks the server it names, and exits 7
    When   the stand-in is run with that command
    Then   the file named the teacher's two models and an address that answered, the exit status is
           the command's, and the server is gone afterwards
    """
    where = tmp_path / "out" / "stand-in.json"

    code = serve_stand_in.main(
        [str(where), "--", sys.executable, "-c", ASKS_THE_SERVER, str(where), "7"]
    )

    said = json.loads(where.read_text(encoding="utf-8"))
    assert code == 7
    assert (said["model"], said["compare_model"]) == STAND_IN_MODELS["teacher"]
    assert said["url"].startswith("http://127.0.0.1:")
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(said["url"] + "/api/tags", timeout=5)


def test_a_journey_about_text_leaving_is_served_cloud_tags(tmp_path: Path) -> None:
    """
    Given  the privacy journey
    When   the stand-in is started for it
    Then   its file names models whose tag makes proofreading an online step
    """
    where = tmp_path / "stand-in.json"

    serve_stand_in.main([str(where), "--journey", "privacy", "--", sys.executable, "-c", "pass"])

    said = json.loads(where.read_text(encoding="utf-8"))
    assert is_ollama_cloud_model(said["model"])
    assert is_ollama_cloud_model(said["compare_model"])


def test_a_command_that_cannot_start_is_a_failure_that_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Given  a command that is not on the machine
    When   the stand-in is run with it
    Then   the exit status is 127 and stderr names the command
    """
    code = serve_stand_in.main([str(tmp_path / "s.json"), "--", "no-such-program-here"])

    assert code == 127
    assert "no-such-program-here" in capsys.readouterr().err


def test_a_journey_nobody_has_is_refused(tmp_path: Path) -> None:
    """
    Given  a journey name that has no models
    When   the stand-in is started for it
    Then   it is refused, and does not serve the teacher's models in its place
    """
    with pytest.raises(SystemExit):
        serve_stand_in.main([str(tmp_path / "s.json"), "--journey", "nope", "--", "true"])


def test_the_walk_reads_what_the_stand_in_wrote(tmp_path: Path) -> None:
    """
    Given  the file the stand-in writes for the teacher's journey
    When   the walk reads it
    Then   it proofreads at that address with those models, and the words are the walk's own
    """
    where = tmp_path / "stand-in.json"
    serve_stand_in.main([str(where), "--", sys.executable, "-c", "pass"])

    setup = walkthrough._stand_in(where)

    assert isinstance(setup, ProofreadingSetup)
    assert (setup.model, setup.compare_model) == STAND_IN_MODELS["teacher"]
    assert setup.url == json.loads(where.read_text(encoding="utf-8"))["url"]
    assert setup.word == PROOFREADING_WORD


@pytest.mark.parametrize(
    "content",
    [
        "[]",
        '{"url": "http://127.0.0.1:1", "model": "m"}',
        '{"url": "", "model": "m", "compare_model": "c"}',
        "{",
    ],
)
def test_a_file_that_names_no_stand_in_ends_the_walk_before_it_starts(
    tmp_path: Path, content: str
) -> None:
    """
    Given  a --proofreading file that is not a stand-in's: wrong shape, a name missing or empty, or
           half written
    When   the walk is started with it
    Then   nothing is walked, the exit status is 1, and the result says what was wrong with the file
    """
    where = tmp_path / "stand-in.json"
    where.write_text(content, encoding="utf-8")
    out = tmp_path / "result.json"

    code = walkthrough.main([str(out), "--proofreading", str(where)])

    result = json.loads(out.read_text(encoding="utf-8"))
    assert code == 1
    assert result["ok"] is False
    assert any("--proofreading" in failed for failed in result["failed"])


def test_a_file_that_is_not_there_ends_the_walk_before_it_starts(tmp_path: Path) -> None:
    """
    Given  a --proofreading file that does not exist
    When   the walk is started with it
    Then   nothing is walked and the result names the option
    """
    out = tmp_path / "result.json"

    code = walkthrough.main([str(out), "--proofreading", str(tmp_path / "missing.json")])

    assert code == 1
    assert "--proofreading" in json.loads(out.read_text(encoding="utf-8"))["failed"][0]
