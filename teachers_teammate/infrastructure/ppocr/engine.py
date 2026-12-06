"""The built-in reader as a :class:`~teachers_teammate.application.ports.PageReader`.

Five steps per page: load the image, find the line boxes, order them into rows, cut and read
each box, join the words of a row with a space and the rows with a newline.  The models run on
the processor through OpenCV; no server, nothing leaves the computer.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING

import numpy as np

from ...application.ports import PageReader
from ...domain.language import Language
from ...domain.local_models import PPOCR_SMALL_DET, PPOCR_SMALL_REC
from ...domain.page_layout import Box, PageReading, ReadLine
from ...exceptions import ModelMissingError, OCRError, RunStoppedError, stop_requested
from ...messages import (
    image_unreadable,
    kind_of,
    message_of,
    reader_model_mismatch,
    reader_not_downloaded,
    reader_page_failed,
)
from ..image_io import read_image
from ..onnx.runner import CvDnnNet, OnnxNet
from .detect import DetectorSettings, detect
from .reading_order import reading_order
from .recognise import crop_line, ctc_decode, load_characters, recogniser_input

if TYPE_CHECKING:
    from ...application.ports import InstalledModelFiles

_logger = logging.getLogger(__name__)

NetFactory = Callable[[Path], OnnxNet]


class PpOcrProcessor(PageReader):
    """The built-in reader: PP-OCRv6 small text detection and recognition, run by OpenCV."""

    def __init__(
        self,
        store: InstalledModelFiles,
        *,
        stop_event: threading.Event | None = None,
        net_factory: NetFactory = CvDnnNet,
        settings: DetectorSettings | None = None,
    ) -> None:
        self._store = store
        self._stop_event = stop_event
        self._net_factory = net_factory
        self._settings = settings or DetectorSettings()
        self._detector: OnnxNet | None = None
        self._recogniser: OnnxNet | None = None
        self._characters: list[str] = []

    def process_image(self, image_path: Path, language: Language) -> str:
        """Read the page.  *language* is not used: one model reads 50 languages.

        Raises:
            ModelMissingError: if the models are not downloaded.
            RunStoppedError: if "Stop now" was pressed while reading.
            OCRError: if the image cannot be read or the models misbehave.
        """
        return self.read(image_path, language=language).text

    def read(self, image: Path, *, language: Language) -> PageReading:  # noqa: ARG002
        """Read the page and keep its lines: their text, their boxes and their confidence.

        *language* is not used: one model reads 50 languages.  The corners are fractions of the
        page's width and height, so a mark drawn over an image of another size still sits on the
        line.

        Raises:
            ModelMissingError: if the models are not downloaded.
            RunStoppedError: if "Stop now" was pressed while reading.
            OCRError: if the image cannot be read or the models misbehave.
        """
        detector, recogniser = self._load()
        page = read_image(image)
        if page is None:
            raise OCRError(image_unreadable(image))
        height, width = page.shape[:2]
        try:
            started = time.perf_counter()
            boxes = detect(detector, page, self._settings)
            detected = time.perf_counter()
            rows = reading_order(boxes)
            lines: list[ReadLine] = []
            for row in rows:
                words: list[str] = []
                confidences: list[float] = []
                corners: list[Box] = []
                for box in row:
                    if stop_requested(self._stop_event):
                        raise RunStoppedError
                    text, confidence = self._read(recogniser, crop_line(page, box))
                    if text.strip():
                        words.append(text.strip())
                        confidences.append(confidence)
                        corners.append(_fractional(box.corners(), width, height))
                if words:
                    lines.append(
                        ReadLine(
                            text=" ".join(words),
                            confidence=min(confidences),
                            boxes=tuple(corners),
                            box_texts=tuple(words),
                        )
                    )
        except RunStoppedError, OCRError:
            raise
        except Exception as exc:  # cv2.error and shape errors from the models
            _logger.warning("built-in reader failed on %s: %s", image, kind_of(exc))
            raise OCRError(reader_page_failed()) from exc
        _logger.debug(
            "built-in reader: %d boxes, %d lines, detection %.2fs, recognition %.2fs",
            len(boxes),
            len(lines),
            detected - started,
            time.perf_counter() - detected,
        )
        return PageReading("\n".join(line.text for line in lines), tuple(lines))

    def _read(self, recogniser: OnnxNet, line: np.ndarray) -> tuple[str, float]:
        output = recogniser.run(recogniser_input(line))
        if output.ndim != 3 or output.shape[2] != len(self._characters):
            raise OCRError(reader_model_mismatch())
        return ctc_decode(output, self._characters)

    def _load(self) -> tuple[OnnxNet, OnnxNet]:
        if self._detector is None or self._recogniser is None:
            try:
                det_path = self._store.file(PPOCR_SMALL_DET, "inference.onnx")
                rec_path = self._store.file(PPOCR_SMALL_REC, "inference.onnx")
                yml_path = self._store.file(PPOCR_SMALL_REC, "inference.yml")
            except ModelMissingError as exc:
                raise ModelMissingError(reader_not_downloaded()) from exc
            try:
                self._characters = load_characters(yml_path)
                self._detector = self._net_factory(det_path)
                self._recogniser = self._net_factory(rec_path)
            except Exception as exc:  # cv2.error, yaml errors, KeyError of a changed file
                self._detector = self._recogniser = None
                raise OCRError(reader_model_mismatch(message_of(exc))) from exc
        return self._detector, self._recogniser


def _fractional(points: np.ndarray, width: int, height: int) -> Box:
    """Return *points* (page pixels) as fractions of a *width* x *height* page."""
    return tuple((float(x) / width, float(y) / height) for x, y in points)
