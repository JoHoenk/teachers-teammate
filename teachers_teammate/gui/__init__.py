"""Teacher's Teammate — GUI sub-package.

Entry point::

    python -m teachers_teammate.gui

Public API re-exported for convenience:

- :class:`MainWindow`
- :func:`main_gui`
"""

from ..texts import app as app_text

try:
    from ._app_bootstrap import main_gui
    from ._main_window import MainWindow
except ImportError as _exc:
    raise ImportError(app_text.MISSING_PYSIDE) from _exc

__all__ = ["MainWindow", "main_gui"]
