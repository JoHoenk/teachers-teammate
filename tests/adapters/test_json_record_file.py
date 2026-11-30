"""One JSON record file, doing to it what the policy of the store that owns it says.

The five stores keep different things in their files, so what a file this app cannot use gets is
each store's decision, not this module's.  What is settled here is that every decision is one code
path: a file that is not there, a file that holds no record, a file another version wrote, and a
file that cannot be opened right now.  The bytes are the policy's, too, so each store keeps its own.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from teachers_teammate.infrastructure.json_record_file import (
    Damaged,
    JsonRecordFile,
    Newer,
    RecordKeptError,
    RecordPolicy,
    RecordState,
)

#: A record of a store that carries no version, written as the compared results are.
PLAIN = RecordPolicy(indent=1, keys_sorted=True, ensure_ascii=False)

#: A store whose files say which version wrote them, and which reads one version only.
VERSIONED = RecordPolicy(
    indent=1,
    keys_sorted=True,
    ensure_ascii=False,
    version_key="format",
    versions=("marks/1",),
)

KEPT = {"format": "marks/1", "text_sha": "a1b2c3", "marks": []}


def _written(path: Path, data: object) -> None:
    """Write *data* at *path* as it comes, without a policy in the way."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_a_file_that_is_not_there_holds_nothing(tmp_path: Path) -> None:
    """
    Given  a record file that was never written
    When   it is read
    Then   it is missing, holds no record, and nothing raises
    """
    record = JsonRecordFile(tmp_path / "a1b2c3.json", PLAIN).read()

    assert record.state is RecordState.MISSING
    assert record.data is None
    assert record.error is None


def test_a_written_record_comes_back_in_the_policy_bytes(tmp_path: Path) -> None:
    """
    Given  a policy of one indented level with sorted keys, and a record of four keys
    When   it is written and read back
    Then   the file holds exactly those bytes, and the record reads back as it went in
    """
    path = tmp_path / "a1b2c3.json"
    file = JsonRecordFile(path, PLAIN)
    data = {"text": "Der Hund ist laut.", "b": 1, "a": [2, 3], "nested": {"y": None, "x": True}}

    file.write(data)

    assert path.read_text(encoding="utf-8") == (
        '{\n "a": [\n  2,\n  3\n ],\n "b": 1,\n "nested": {\n  "x": true,\n  "y": null\n },\n'
        ' "text": "Der Hund ist laut."\n}'
    )
    assert file.read().data == data
    assert file.read().state is RecordState.READ


@pytest.mark.parametrize("broken", ["{not json", "[]", '{"format": "marks/1"', ""])
def test_a_file_that_holds_no_record_is_damaged(tmp_path: Path, broken: str) -> None:
    """
    Given  a file that is no JSON, no JSON object, cut off, or empty
    When   it is read by a policy that leaves a damaged file where it is
    Then   it holds no record, and it is still on disk as it was
    """
    path = tmp_path / "a1b2c3.json"
    path.write_text(broken, encoding="utf-8")

    record = JsonRecordFile(path, PLAIN).read()

    assert record.state is RecordState.DAMAGED
    assert record.data is None
    assert record.error is None
    assert path.read_text(encoding="utf-8") == broken


#: Bytes that are no UTF-8 text at all: a file another program wrote, or one cut short on a disk.
NOT_TEXT = b'{"name": "\xff\xfe"}'


@pytest.mark.parametrize("policy", [PLAIN, VERSIONED])
def test_a_file_that_is_no_text_is_damaged(tmp_path: Path, policy: RecordPolicy) -> None:
    """
    Given  a file whose bytes are not UTF-8
    When   it is read by a policy that leaves a damaged file where it is
    Then   it is damaged like a file of broken JSON, and nothing raises
    """
    path = tmp_path / "a1b2c3.json"
    path.write_bytes(NOT_TEXT)

    record = JsonRecordFile(path, policy).read()

    assert record.state is RecordState.DAMAGED
    assert record.data is None
    assert path.read_bytes() == NOT_TEXT


def test_a_file_that_is_no_text_is_moved_beside_itself(tmp_path: Path) -> None:
    """
    Given  a file whose bytes are not UTF-8, and a policy that sets a damaged file aside
    When   it is read
    Then   it is damaged and sits beside its name with its bytes
    """
    path = tmp_path / "hash-1.json"
    path.write_bytes(NOT_TEXT)

    record = JsonRecordFile(path, RecordPolicy(damaged=Damaged.SET_ASIDE)).read()

    assert record.state is RecordState.DAMAGED
    assert not path.exists()
    beside = [entry for entry in tmp_path.iterdir() if entry.name.startswith("hash-1.json.broken-")]
    assert [entry.read_bytes() for entry in beside] == [NOT_TEXT]


@pytest.mark.parametrize("newer", [Newer.REFUSED, Newer.KEPT_ASIDE])
def test_a_record_is_written_over_a_file_that_is_no_text(tmp_path: Path, newer: Newer) -> None:
    """
    Given  a file whose bytes are not UTF-8, and a policy that guards another version's record
    When   a record is written over it
    Then   it is written: such a file holds no record of any version to keep
    """
    path = tmp_path / "a1b2c3.json"
    path.write_bytes(NOT_TEXT)
    file = JsonRecordFile(path, replace(VERSIONED, newer=newer))

    file.write(KEPT)

    assert file.read().data == KEPT


def test_a_written_record_replaces_a_damaged_file_the_policy_leaves(tmp_path: Path) -> None:
    """
    Given  a damaged file and a policy that leaves it there
    When   a record is written over it
    Then   the file holds the record, and nothing else is left beside it
    """
    path = tmp_path / "a1b2c3.json"
    path.write_text("{not json", encoding="utf-8")
    file = JsonRecordFile(path, PLAIN)

    file.write(KEPT)

    assert file.read().data == KEPT
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["a1b2c3.json"]


def test_a_damaged_file_is_moved_beside_itself(tmp_path: Path) -> None:
    """
    Given  a file of no record at all, and a policy that sets a damaged file aside
    When   it is read
    Then   it holds no record, is gone from its name, and sits beside it with its bytes
    """
    path = tmp_path / "hash-1.json"
    path.write_text("{not json", encoding="utf-8")
    policy = RecordPolicy(damaged=Damaged.SET_ASIDE)

    record = JsonRecordFile(path, policy).read()

    assert record.state is RecordState.DAMAGED
    assert record.data is None
    assert not path.exists()
    beside = [entry for entry in tmp_path.iterdir() if entry.name.startswith("hash-1.json.broken-")]
    assert len(beside) == 1
    assert beside[0].read_text(encoding="utf-8") == "{not json"


def test_a_damaged_file_that_cannot_be_moved_is_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a damaged file that another program holds, so it cannot be moved aside
    When   it is read by a policy that sets a damaged file aside
    Then   it is locked, says why, and stays where it is
    """
    path = tmp_path / "hash-1.json"
    path.write_text("{not json", encoding="utf-8")

    def _held(self: JsonRecordFile) -> None:
        raise PermissionError(13, "Permission denied", str(self.path))

    monkeypatch.setattr(JsonRecordFile, "set_aside", _held)

    record = JsonRecordFile(path, RecordPolicy(damaged=Damaged.SET_ASIDE)).read()

    assert record.state is RecordState.LOCKED
    assert record.data is None
    assert isinstance(record.error, PermissionError)
    assert path.read_text(encoding="utf-8") == "{not json"


def test_a_record_of_another_version_is_foreign(tmp_path: Path) -> None:
    """
    Given  a file of a newer version, a file of an older one, and one without a version at all
    When   each is read by a policy that reads one version only
    Then   none of them is a record, and none raises
    """
    for name, data in (
        ("newer", {"format": "marks/2", "marks": []}),
        ("older", {"format": "marks/0", "marks": []}),
        ("bare", {"marks": []}),
    ):
        path = tmp_path / f"{name}.json"
        _written(path, data)

        record = JsonRecordFile(path, VERSIONED).read()

        assert record.state is RecordState.FOREIGN, name
        assert record.data is None, name


def test_a_record_without_a_version_is_read_by_a_policy_that_wants_none(tmp_path: Path) -> None:
    """
    Given  a store whose records carry no version, holding a file with no version in it
    When   it is read
    Then   it is a record, as the store's own reader decides what shape it has
    """
    path = tmp_path / "key-1.json"
    _written(path, {"text": "Der Hund ist laut."})

    record = JsonRecordFile(path, PLAIN).read()

    assert record.state is RecordState.READ
    assert record.data == {"text": "Der Hund ist laut."}


def test_a_write_over_another_version_is_refused(tmp_path: Path) -> None:
    """
    Given  a file a newer version wrote, and a policy that refuses to write over one
    When   a record is written
    Then   the write raises with the file named as not held open, and the file keeps its bytes
    """
    path = tmp_path / "a1b2c3.json"
    newer = {"format": "marks/2", "marks": [{"start": 4}]}
    _written(path, newer)

    with pytest.raises(RecordKeptError) as raised:
        JsonRecordFile(path, replace(VERSIONED, newer=Newer.REFUSED)).write(KEPT)

    assert raised.value.path == path
    assert raised.value.locked is False
    assert json.loads(path.read_text(encoding="utf-8")) == newer


def test_a_write_over_a_file_of_a_version_the_policy_reads_goes_ahead(tmp_path: Path) -> None:
    """
    Given  a file of the version the policy reads
    When   a record is written over it, by a policy that refuses a newer file
    Then   the write goes ahead and the record is the new one
    """
    path = tmp_path / "a1b2c3.json"
    _written(path, {"format": "marks/1", "text_sha": "old", "marks": []})
    file = JsonRecordFile(path, replace(VERSIONED, newer=Newer.REFUSED))

    file.write(KEPT)

    assert file.read().data == KEPT


def test_a_write_keeps_a_newer_file_beside_it_as_a_backup(tmp_path: Path) -> None:
    """
    Given  a file a newer version wrote, and a policy that keeps such a file aside
    When   a record is written
    Then   the write goes ahead, and the newer file is at ``<name>.bak`` with its own bytes
    """
    path = tmp_path / "record.json"
    newer = {"format": "marks/2", "marks": [{"start": 4}]}
    _written(path, newer)
    file = JsonRecordFile(path, replace(VERSIONED, newer=Newer.KEPT_ASIDE))

    file.write(KEPT)

    assert file.read().data == KEPT
    assert json.loads((tmp_path / "record.json.bak").read_text(encoding="utf-8")) == newer


def test_a_write_over_a_file_that_cannot_be_read_now_is_refused(tmp_path: Path) -> None:
    """
    Given  a file another program holds, so it cannot be read
    When   a record is written by a policy that refuses to write over such a file
    Then   the write raises with the file named as held open, and nothing is written
    """
    path = tmp_path / "a1b2c3.json"
    path.mkdir()

    with pytest.raises(RecordKeptError) as raised:
        JsonRecordFile(path, RecordPolicy(newer=Newer.REFUSED)).write(KEPT)

    assert raised.value.path == path
    assert raised.value.locked is True
    assert path.is_dir()


def test_a_file_that_cannot_be_read_now_is_locked(tmp_path: Path) -> None:
    """
    Given  a record file that cannot be opened at all
    When   it is read
    Then   it is locked, says why, and holds no record
    """
    path = tmp_path / "a1b2c3.json"
    path.mkdir()

    record = JsonRecordFile(path, PLAIN).read()

    assert record.state is RecordState.LOCKED
    assert record.data is None
    assert isinstance(record.error, OSError)


def test_a_record_of_an_older_version_is_read_after_its_upgrade(tmp_path: Path) -> None:
    """
    Given  a record of the version before, and an upgrade that renames one of its keys
    When   it is read by a policy that reads only the version after
    Then   the record comes back upgraded, and its version is the one the policy reads
    """
    path = tmp_path / "state.json"
    _written(path, {"schema_version": 3, "text_sha": "a1b2c3", "old_name": 1})

    def _upgrade(raw: dict) -> dict:
        if raw.get("schema_version") != 3:
            return raw
        upgraded = dict(raw)
        upgraded["new_name"] = upgraded.pop("old_name")
        upgraded["schema_version"] = 4
        return upgraded

    policy = RecordPolicy(
        version_key="schema_version",
        versions=(4,),
        upgrade=_upgrade,
    )

    record = JsonRecordFile(path, policy).read()

    assert record.state is RecordState.READ
    assert record.data == {"schema_version": 4, "text_sha": "a1b2c3", "new_name": 1}
