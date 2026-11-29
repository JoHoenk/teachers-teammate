"""The renderer adapters the pipeline and the formatters hold.

The rendering itself is pure and lives next to the model it renders
(:mod:`teachers_teammate.domain.markdown_render`); these are the
:class:`~teachers_teammate.interfaces.TextRenderer` values the stages and the
:class:`~teachers_teammate.application.formatting.TextFormatter` are given.
"""

from __future__ import annotations

from ...domain.formatted_text import FormattedDocument
from ...domain.markdown_render import render_markdown, render_plain
from ...interfaces import TextRenderer


class MarkdownRenderer(TextRenderer):
    """Render a document as canonical Markdown."""

    def render(self, doc: FormattedDocument) -> str:
        return render_markdown(doc)


class PlainTextRenderer(TextRenderer):
    """Render a document as markup-free text (struck-out text is kept)."""

    def render(self, doc: FormattedDocument) -> str:
        return render_plain(doc)
