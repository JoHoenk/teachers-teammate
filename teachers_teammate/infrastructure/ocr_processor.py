"""OCR processors: extract text from a single preprocessed image.

:class:`OllamaOCRProcessor` — uses an Ollama vision model (default).
:class:`~teachers_teammate.infrastructure.ppocr.engine.PpOcrProcessor` — the built-in reader
(fully local, no server needed).

Both implement :class:`~teachers_teammate.application.ports.PageReader`.  Online vision
models are intentionally not supported: a page cannot be anonymised before it is read.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from ..application.ports import PageReader
from ..domain.context_budget import BASE_NUM_CTX
from ..domain.language import Language
from ..domain.ocr_prompt import get_ocr_prompt
from ..domain.page_layout import PageReading
from .ollama_client import OllamaClient

if TYPE_CHECKING:
    from .ollama_request import ChatStats

OCR_ANSWER_TOKENS = 2048
"""Tokens a page's answer may take.  A page of handwriting needs more than a short answer, and a
page that runs into the limit keeps the text read so far."""


class OllamaOCRProcessor(PageReader):
    """Calls an Ollama vision model to extract text from a single image via streaming.

    The request is the app's own: its prompt in the page's language and its options.  A caller
    that measures a page adds what a run does not send — *prompt* is the one a model's card
    transcribes, *options* the ones a measurement's device asks for, *total_timeout* the bound on
    a whole answer — and a run leaves all three out.
    """

    def __init__(
        self,
        model_name: str,
        client: OllamaClient,
        timeout: int = 300,
        temperature: float = 0.0,
        total_timeout: float | None = None,
        options: Mapping[str, float | int] | None = None,
        prompt: str = "",
    ) -> None:
        self._model = model_name
        self._client = client
        self._timeout = timeout
        self._temperature = temperature
        self._total_timeout = total_timeout
        self._options = dict(options or {})
        self._prompt = prompt

    def process_image(self, image_path: Path, language: Language) -> str:
        """Extract text from a single preprocessed image.

        The page's token limit is deliberate, so an answer the limit cut off is kept: the text
        read so far is the best the page has.  An answer without a word of it is nothing, and
        raising keeps it from being read as an empty page.

        Raises:
            :exc:`~teachers_teammate.exceptions.OCRError`: on failure.
        """
        text, _stats = self.read_page(image_path, language)
        return text

    def read(self, image: Path, *, language: Language) -> PageReading:
        """Read *image* and report what the request cost, a page the limit cut off included.

        The figures are what the speed test measures a page with: the tokens of one page image
        are the reading rate's own unit, and no caller has to count them a second time.
        """
        text, stats = self.read_page(image, language)
        prompt = self._prompt or get_ocr_prompt(language)
        return PageReading(
            text=text,
            figures=stats.figures(model=self._model, prompt_chars=len(prompt)),
        )

    def read_page(self, image: Path, language: Language) -> tuple[str, ChatStats]:
        """Send the page at *image* and return its text with what the request cost."""
        return self._client.read_page(
            self._model,
            self._prompt or get_ocr_prompt(language),
            images=[encode_image(image)],
            options={**ocr_options(self._temperature), **self._options},
            timeout=self._timeout,
            total_timeout=self._total_timeout,
        )


def ocr_options(temperature: float) -> dict[str, float | int]:
    """Return the options a page's OCR request carries: its temperature, answer limit and window.

    The window is set: Ollama's own is 4096 tokens on a graphics card under 24 GiB, and a page
    image takes nearly all of it (Chandra: 3823), so the answer would stop after a few lines.
    """
    return {"temperature": temperature, "num_predict": OCR_ANSWER_TOKENS, "num_ctx": BASE_NUM_CTX}


def encode_image(image_path: Path) -> str:
    """Return the page image at *image_path* as an OCR request carries it: base64 text."""
    with image_path.open("rb") as fh:
        return base64.b64encode(fh.read()).decode("utf-8")
