"""Entry point: ``python -m teachers_teammate.gui`` and the ``teachers-teammate-gui`` script.

The wording, the add-on folder and the log belong to the process, not to a window: they are
started here, before anything a teacher can see exists, and :func:`main_gui` starts the Qt part.
"""

from ..texts.messages import install

# First: a start-up that fails below is read by a teacher, as a sentence.
install()

from ..composition import inject_addon_packages_dir  # noqa: E402

# What a teacher installed under Settings → Add-ons must be importable in every way of starting
# the app, so its folder joins sys.path before anything imports an add-on.
inject_addon_packages_dir()

from ._app_bootstrap import main_gui  # noqa: E402
from .composition import build_main_window, gui_start  # noqa: E402


def main() -> None:
    """Start the window of this process."""
    main_gui(window_factory=build_main_window, start=gui_start())


if __name__ == "__main__":
    main()
