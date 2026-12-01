"""The "don't ask again" answers before a run that sends content away, in a file of their own.

One fingerprint per answer (``DataFlow.fingerprint``), in ``sending_answers.json`` in the config
root.  Not in ``ocr.toml``: a settings file passed on or copied to another computer carries no
consent, and each teacher answers on their own computer.  A file that cannot be read holds no
answer, so the app asks again, which is the safe direction.
"""

from __future__ import annotations

from collections.abc import Iterable
import json
import logging
from pathlib import Path

from ..atomic_file import write_text_atomic
from ..messages import kind_of
from .storage_root import config_file_written

LOG = logging.getLogger(__name__)

#: The file in the config root.
SENDING_ANSWERS_FILE_NAME = "sending_answers.json"


class SendingAnswersFile:
    """Reads and writes the remembered answers: a JSON list of fingerprints."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def remembered_fingerprints(self) -> frozenset[str]:
        """Return the fingerprints the file holds (none when there is no file or it is damaged)."""
        try:
            stored = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return frozenset()  # nothing answered yet
        except (OSError, ValueError) as exc:
            LOG.warning("the sending answers could not be read: %s", kind_of(exc))
            return frozenset()
        if not isinstance(stored, list):
            LOG.warning("the sending answers file holds no list; it is read as empty")
            return frozenset()
        return frozenset(str(item) for item in stored if item)

    def keep_fingerprints(self, fingerprints: Iterable[str]) -> None:
        """Keep exactly *fingerprints*; with none, the file goes.

        Raises:
            ConfigFileNotWrittenError: the file cannot be written or removed (an ``OSError``).
        """
        kept = sorted(set(fingerprints) - {""})
        with config_file_written(SENDING_ANSWERS_FILE_NAME):
            if not kept:
                self._path.unlink(missing_ok=True)
                return
            write_text_atomic(self._path, json.dumps(kept, indent=2) + "\n")
