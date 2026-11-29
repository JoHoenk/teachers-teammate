"""The ratchet: a colour, a font size and a widget's look are defined in ``gui/_theme.py``.

The theme module is the one home for the GUI's look; every other widget names a role.  This test
is what keeps that true: it parses the sources with ``ast`` and fails on a hex colour or a
``font-size`` in a string literal, and on a call that sets a look (``setStyleSheet``,
``setPointSize``, ``setPointSizeF``, ``setPixelSize``), unless the finding is still on the
allowlist.  The allowlist may only shrink — an entry that no longer matches a finding fails too,
so a step that moves a value into the theme deletes its entry instead of leaving it behind.

The inventory itself is ``tools/style/inventory.py``; run it as a program to write the CSV the
migration works from.
"""

from __future__ import annotations

import os
from pathlib import Path

from tools.style import inventory
from tools.style.allowlist import ALLOWED


def _root() -> Path:
    """Return the repository root, from the Bazel runfiles or from the source checkout."""
    runfiles = os.environ.get("TEST_SRCDIR", "")
    workspace = os.environ.get("TEST_WORKSPACE", "")
    if runfiles and workspace:
        return Path(runfiles) / workspace
    return Path(__file__).resolve().parents[2]


def _findings() -> list[inventory.Finding]:
    """Return every look written outside the theme module."""
    return inventory.scan(_root())


def test_no_colour_or_size_is_written_outside_the_theme() -> None:
    """
    Given  every module a teacher's look comes from, the theme module itself left out
    When   each hex colour, each ``font-size`` and each call that sets a look is collected
    Then   every finding is already on the allowlist, so no new value sits at a call site
    """
    unexpected = [
        finding
        for finding in _findings()
        if finding.text not in ALLOWED.get(finding.path, frozenset())
    ]

    assert not unexpected, (
        "Move these into teachers_teammate/gui/_theme.py and name a role instead:\n"
        + "\n".join(f"  {f.path}:{f.line}  {f.sink}  {f.text!r}" for f in unexpected)
    )


def test_the_allowlist_has_no_stale_entries() -> None:
    """
    Given  the allowlist of findings still at their call site
    When   it is compared with what the sources actually contain
    Then   no entry is left over, so a value that moved into the theme deletes its entry
    """
    present = {(finding.path, finding.text) for finding in _findings()}
    stale = [
        (path, text)
        for path, texts in ALLOWED.items()
        for text in texts
        if (path, text) not in present
    ]

    assert not stale, "Delete these allowlist entries; the findings are gone:\n" + "\n".join(
        f"  {path}  {text!r}" for path, text in sorted(stale)
    )


def test_the_reading_size_of_the_check_tab_is_the_one_exemption() -> None:
    """
    Given  the exemption of the teacher's reading size in the Check tab, and the same call in a
           second function of the same module
    When   the module is scanned
    Then   only the font the zoom sets is no finding, and the reason is written down
    """
    source = (
        "def _text_font(size):\n"
        "    font = QFont()\n"
        "    font.setPointSize(size)\n"
        "def _other(size):\n"
        "    font = QFont()\n"
        "    font.setPointSize(size)\n"
    )

    found = inventory.scan_source(source, path="teachers_teammate/gui/check/_text_views.py")

    assert [(finding.function, finding.text) for finding in found] == [("_other", "setPointSize")]
    assert inventory.EXEMPT[
        ("teachers_teammate/gui/check/_text_views.py", "_text_font", "setPointSize")
    ], "the exemption says why the size may stay"


def test_a_colour_and_a_size_are_found_in_a_literal_and_a_comment_is_not() -> None:
    """
    Given  a note styled at its call site, an f-string with a size, a plain colour and a colour
          named in a comment
    When   the source is scanned
    Then   the literal findings are the colours, the declarations and the size, the comment says
           nothing
    """
    source = (
        'note.setStyleSheet("color: #888; font-size: 11px;")\n'
        "html = f'<span style=\"color:{IMPORT_COLOUR};\"></span>'\n"
        'INSERT_COLOUR = "#1F6FEB"\n'
        "# the old one was #c0392b\n"
    )

    found = [(finding.kind, finding.text) for finding in inventory.scan_source(source, path="x.py")]

    assert found == [
        (inventory.COLOUR, "#888"),
        (inventory.DECLARATION, "color: #888"),
        (inventory.FONT_SIZE, "font-size: 11px"),
        (inventory.STYLESHEET, "setStyleSheet"),
        (inventory.DECLARATION, "color:"),
        (inventory.COLOUR, "#1f6feb"),
    ]


def test_a_declaration_is_a_finding_at_a_call_site_and_the_two_homes_keep_theirs() -> None:
    """
    Given  a colour declared in one widget's fragment, a weight in another's, a sentence that
           mentions a background, and the same fragments seen from the two home modules
    When   each source is scanned at a call site and at a home's path
    Then   a declaration a call site writes is a finding, a home keeps its own, the sentence is
           none
    """
    source = (
        "note.setText(f'<span style=\"color:{_theme.MUTED};\">x</span>')\n"
        'bold = f"<b style=\\"font-weight: bold;\\">x</b>"\n'
        'PROSE = "assume no technical background"\n'
    )

    found = [(finding.kind, finding.text) for finding in inventory.scan_source(source, path="x.py")]

    assert found == [
        (inventory.DECLARATION, "color:"),
        (inventory.DECLARATION, "font-weight: bold"),
    ]
    for home in inventory.HOMES:
        assert inventory.scan_source(source, path=home) == []


def test_a_colour_built_from_numbers_or_named_over_a_style_is_found() -> None:
    """
    Given  a wash built from four numbers, a colour named in a style attribute, a colour out of
           Qt's own list, and a sentence that mentions a background
    When   the source is scanned
    Then   each colour is found and the sentence is none, so no colour of any spelling is left
           out and no prose is taken for one
    """
    source = (
        "painter.fillRect(option.rect, QColor(255, 255, 255, 18))\n"
        'note.setText("<span style=\\"color: red;\\"></span>")\n'
        "pen = Qt.GlobalColor.darkGray\n"
        'brush = QColor("#123456")\n'
        "wash = QColor(*HOVER_WASH)\n"
        'PROSE = "assume no technical background: no VRAM"\n'
    )

    found = [(finding.kind, finding.text) for finding in inventory.scan_source(source, path="x.py")]

    assert found == [
        (inventory.COLOUR, "QColor(255, 255, 255, 18)"),
        (inventory.COLOUR, "color: red"),
        (inventory.COLOUR, "Qt.GlobalColor.darkGray"),
        (inventory.COLOUR, "#123456"),
    ]


def test_a_size_whose_number_is_a_placeholder_is_found() -> None:
    """
    Given  a size inside an f-string, its number built from a name rather than written out
    When   the source is scanned
    Then   the declaration is found all the same, so no size slips past because a placeholder
           follows it
    """
    source = 'html = f"<pre style=\\"font-size: {size}pt;\\">x</pre>"\n'

    found = [(finding.kind, finding.text) for finding in inventory.scan_source(source, path="x.py")]

    assert found == [(inventory.FONT_SIZE, "font-size:")]


def test_a_name_that_only_renames_a_theme_value_is_found() -> None:
    """
    Given  a module-level name bound to a theme colour, one bound to a ``QColor`` of it, and one
           bound to the module itself
    When   the source is scanned
    Then   the two aliases are found and the module reference is not, so a hue keeps one name
    """
    source = "_GREY = _theme.MUTED\nWASH = QColor(_theme.HOVER_WASH)\nTHEME = _theme\n"

    found = [(finding.kind, finding.text) for finding in inventory.scan_source(source, path="x.py")]

    assert found == [(inventory.ALIAS, "_GREY"), (inventory.ALIAS, "WASH")]


def test_a_look_written_in_any_other_spelling_is_found() -> None:
    """
    Given  a font built with its size, a colour built from numbers through ``QColor.from…``, a
           colour out of Qt's own list, a theme value imported by name, and a role or tone set
           as a property instead of through ``set_role``
    When   the source is scanned
    Then   each is found, so no spelling of a look slips past the ratchet
    """
    source = (
        "from ._theme import MUTED\n"
        'font = QFont("Arial", 12)\n'
        "wash = QColor.fromRgb(255, 0, 0)\n"
        "pen = Qt.white\n"
        'label.setProperty("role", "note")\n'
        'label.setProperty("tone", "warning")\n'
    )

    found = [(finding.kind, finding.text) for finding in inventory.scan_source(source, path="x.py")]

    assert found == [
        (inventory.ALIAS, "MUTED"),
        (inventory.FONT, "QFont('Arial', 12)"),
        (inventory.COLOUR, "QColor.fromRgb(255, 0, 0)"),
        (inventory.COLOUR, "Qt.white"),
        (inventory.STYLESHEET, "setProperty('role')"),
        (inventory.STYLESHEET, "setProperty('tone')"),
    ]


def test_what_only_looks_like_a_look_is_not_found() -> None:
    """
    Given  a font copied without a size, a transparent fill out of Qt's list, a plain property,
           and a reference with five hex digits
    When   the source is scanned
    Then   none is a finding: a hex colour has 3, 4, 6 or 8 digits
    """
    source = (
        "font = QFont(other)\n"
        "brush = Qt.transparent\n"
        'label.setProperty("source_id", sid)\n'
        'NOTE = "see #12345"\n'
    )

    assert inventory.scan_source(source, path="x.py") == []
