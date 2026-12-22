"""Unit tests for teachers_teammate.gui.__main__."""

from __future__ import annotations

from pathlib import Path

import pytest

from teachers_teammate.infrastructure import storage_root


@pytest.mark.criterion("Open_The_Data_Of_An_Earlier_Version_Add_On_Folder_Is_Removed")
def test_the_gui_script_removes_the_old_add_on_folder_before_the_window(
    monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a data folder holding an earlier version's add-on folder beside its documents
    When   the teachers-teammate-gui script starts
    Then   the add-on folder is gone before the window starts, and the documents stay
    """
    from teachers_teammate.gui import __main__ as entry  # noqa: PLC0415

    monkeypatch.setattr(storage_root, "_platform_dir", lambda kind: tmp_path / kind)
    data = storage_root.app_data_folder()
    (data / "packages" / "spacy").mkdir(parents=True)
    (data / "documents").mkdir()
    at_window: list[list[str]] = []
    monkeypatch.setattr(entry, "gui_start", lambda: None)
    monkeypatch.setattr(
        entry,
        "main_gui",
        lambda **_kwargs: at_window.append(sorted(p.name for p in data.iterdir())),
    )

    entry.main()

    assert at_window == [["documents"]]
