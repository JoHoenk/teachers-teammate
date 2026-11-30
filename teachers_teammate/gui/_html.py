"""The few HTML fragments a widget puts around a sentence.

Colour, bold and a path in a monospaced font are layout: the sentence itself comes from
``teachers_teammate/texts``.  A widget that shows a marked-up line calls one of these instead of
building the markup at its own call site, so the colour lives in one place: this module and
``_theme`` are the only two that word a ``style`` attribute, which
``tests/architecture/test_styles_centralised.py`` keeps true.

A *label* argument is plain text and is escaped here; a *body* argument may hold markup of its
own and is not.  ``headline``, ``with_path`` and ``error_line`` take a body next to their label or
path; ``toned`` takes a label; ``span``, ``block`` and ``highlighted`` take a body only.
"""

from __future__ import annotations

import html

from . import _theme


def toned(text: str, tone: _theme.Tone) -> str:
    """Return the label *text* in the colour of *tone*."""
    return span(html.escape(text), colour=_theme.TONE_COLOURS[tone])


def highlighted(body: str) -> str:
    """Return the escaped HTML *body* on the highlighter's fill: a replaced placeholder."""
    return span(body, colour=_theme.HIGHLIGHT_TEXT, background=_theme.HIGHLIGHT, bold=True)


def span(
    body: str,
    *,
    colour: str = "",
    background: str = "",
    bold: bool = False,
    strike: bool = False,
    raised: bool = False,
) -> str:
    """Return the escaped HTML *body* in one span, with the look the arguments name."""
    style = _style(colour=colour, background=background, bold=bold)
    if strike:
        body = f"<s>{body}</s>"
    if raised:
        body = f"<sup>{body}</sup>"
    return f'<span style="{style}">{body}</span>' if style else body


def block(body: str, *, colour: str = "", background: str = "", tag: str = "p") -> str:
    """Return the escaped HTML *body* in a *tag* of its own, with the look the arguments name."""
    style = _style(colour=colour, background=background)
    return f'<{tag} style="{style}">{body}</{tag}>' if style else f"<{tag}>{body}</{tag}>"


def _style(*, colour: str = "", background: str = "", bold: bool = False) -> str:
    """Return the declarations the arguments name, as one ``style`` attribute holds them."""
    declarations = [f"color:{colour};"] if colour else []
    declarations += [f"background-color:{background};"] if background else []
    declarations += ["font-weight:bold;"] if bold else []
    return " ".join(declarations)


def bold(text: str) -> str:
    """Return the label *text* in bold."""
    return f"<b>{html.escape(text)}</b>"


def bold_with_note(head: str, note: str) -> str:
    """Return the label *head* in bold, followed by the label *note* in the muted colour."""
    return f"<b>{html.escape(head)}</b> {toned(f'({note})', _theme.Tone.MUTED)}"


def heading(text: str) -> str:
    """Return the label *text* in bold with a colon, as the first line of a message."""
    return f"<b>{html.escape(text)}:</b>"


def headline(head: str, rest: str) -> str:
    """Return the label *head* in bold with a full stop, followed by the body *rest*."""
    return f"<b>{html.escape(head)}.</b> {rest}"


def error_line(label: str, detail: str) -> str:
    """Return the label *label* in bold, then the plain message *detail*, all in red."""
    return span(f"<b>{html.escape(label)}</b> {html.escape(detail)}", colour=_theme.ERROR)


def link(href: str, label: str) -> str:
    """Return the label *label* as a link the widget's ``linkActivated`` signal reports as *href*."""
    return f'<a href="{html.escape(href)}">{html.escape(label)}</a>'


def with_path(intro: str, path: str) -> str:
    """Return the body *intro* followed by *path* in a monospaced font, below it."""
    return f"{intro}<br><tt>{html.escape(path)}</tt>"
