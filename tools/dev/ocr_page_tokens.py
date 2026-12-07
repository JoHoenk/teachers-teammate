"""Developer tool: what a reading model costs on one page of handwriting.

NOT run in CI - it needs a running Ollama server and the developer's own test pages.

    bazel run //tools/dev:ocr_page_tokens -- --pages ~/handwriting

Every catalogued reading model reads the pages through the app's own reader - the same prompt,
the same options, the page prepared the same way - once per page, after a warm-up request so the
model's load time is not counted.  The report prints, per model and page, the tokens of the image,
the tokens of the answer, the words the model read, and the two rates.  The figures the catalog needs are the answer
tokens per page (``answer_length``) and the words per page (``TYPICAL_PAGE_WORDS``); the last lines
of the report are those, ready to paste.

``--pages`` takes image files or a directory of them.  The pages are preprocessed exactly as a run
preprocesses them, because the image the model sees decides the image token count.

``--models`` defaults to every catalogued reading model; a tag the catalog does not know is
measured too, so a candidate can be compared before it is entered.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import median
import sys
import tempfile

from teachers_teammate.application.engines import APP_EXCHANGES, TextEngines
from teachers_teammate.application.ports import InstalledModelFiles
from teachers_teammate.config import OcrConfig
from teachers_teammate.domain.engine_specs import ReadSpec
from teachers_teammate.domain.model_catalog import OLLAMA_CATALOG
from teachers_teammate.domain.ocr_engines import ENGINE_OLLAMA
from teachers_teammate.domain.request_figures import RequestFigures
from teachers_teammate.exceptions import OCRError, StageError
from teachers_teammate.infrastructure.preprocessing.recipes import steps_for
from teachers_teammate.infrastructure.preprocessing.steps import StepPipeline
from teachers_teammate.tool_composition import (
    ToolRequests,
    tool_engines,
    tool_page_ports,
    tool_reading_client,
    tool_requests,
)
from teachers_teammate.tool_files import tool_model_store
from tools.evaluation.core.performance import Spread

TIMEOUT = 120
"""How long one page's request may wait for the server, in seconds."""

_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"})

DEFAULT_URL = "http://127.0.0.1:11434"


@dataclass(frozen=True)
class Reading:
    """One page read by one model, as Ollama and the clock saw it."""

    model: str
    page: str
    image_tokens: int
    """Tokens of the request: the image, plus the few words of the prompt."""
    answer_tokens: int
    words: int
    """Words the model wrote: what the page carries, as the model read it."""
    read_tps: float
    """Request tokens per second: how fast the model takes a page in."""
    write_tps: float
    """Answer tokens per second: how fast it writes the text out."""
    done_reason: str = ""

    @property
    def truncated(self) -> bool:
        """Whether the answer stopped at the token cap instead of at the end of the page."""
        return self.done_reason == "length"


def _rate(tokens: int, seconds: float) -> float:
    """Return tokens per second of *tokens* over *seconds* (0 when the server said nothing)."""
    return tokens / seconds if seconds > 0 else 0.0


def _pages(paths: Sequence[Path]) -> list[Path]:
    """Return the image files among *paths*, a directory contributing its own images."""
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            found.extend(sorted(p for p in path.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES))
        elif path.suffix.lower() in _IMAGE_SUFFIXES:
            found.append(path)
    return found


def _prepared(page: Path, tmp_dir: Path, ocr: OcrConfig, store: InstalledModelFiles) -> Path:
    """Return *page* preprocessed the way a run preprocesses it."""
    preprocessor = StepPipeline(steps_for(ocr.recipe, store), tmp_dir=tmp_dir)
    return preprocessor.preprocess(page).path


def _warm_up(requests: ToolRequests, model: str) -> None:
    """Load *model* with a one-token request, so the page's timing carries no load."""
    try:
        requests.warm_up(model, timeout=float(TIMEOUT))
    except OCRError as error:
        print(f"{model}: the warm-up failed: {error}", file=sys.stderr)


class _Figures:
    """What the answers read since the last page cost, as the server reported them."""

    def __init__(self) -> None:
        self._answers: list[RequestFigures] = []

    def add(self, figures: RequestFigures) -> None:
        """Keep the figures of one answer."""
        self._answers.append(figures)

    def clear(self) -> None:
        """Forget every answer: the next one is the next page's."""
        self._answers.clear()

    def take(self) -> RequestFigures:
        """Return the last answer's figures and forget every one of them."""
        taken = self._answers[-1] if self._answers else RequestFigures()
        self._answers.clear()
        return taken


def _read(
    engines: TextEngines, figures: _Figures, model: str, page: Path, image: Path, language: str
) -> Reading | None:
    """Read *image* as the app reads a page and return what it cost, or ``None`` on a failure."""
    read = engines.reader(
        ReadSpec(
            engine=ENGINE_OLLAMA,
            model=model,
            language=language,
            timeout=TIMEOUT,
            temperature=OcrConfig().temperature,
        )
    )
    figures.clear()
    try:
        document = read.read_pages([read.prepare(image).path])
    except (StageError, OCRError) as error:
        print(f"{model} on {page.name}: {error}", file=sys.stderr)
        return None
    return _reading(model, page.name, document.page_texts[0], figures.take())


def _reading(model: str, page: str, text: str, figures: RequestFigures) -> Reading:
    """Build the record of one page from the text read and the figures the server reported."""
    image_tokens = figures.prompt_tokens or 0
    answer_tokens = figures.answer_tokens or 0
    return Reading(
        model=model,
        page=page,
        image_tokens=image_tokens,
        answer_tokens=answer_tokens,
        words=len(text.split()),
        read_tps=_rate(image_tokens, figures.prompt_seconds),
        write_tps=_rate(answer_tokens, figures.answer_seconds),
        done_reason=figures.done_reason,
    )


def _spread(values: Sequence[float]) -> tuple[int, int, int]:
    """Return the 10th percentile, median and 90th percentile of *values*, as whole numbers."""
    spread = Spread.of(values)
    return (0, 0, 0) if spread is None else spread.rounded()


def _report(readings: Sequence[Reading]) -> str:
    """Return the per-page table and, per model, the figures the catalog wants."""
    if not readings:
        return "No page was read."
    lines = [
        "| Model | Page | Image tokens | Answer tokens | Words | Read tokens/s "
        "| Write tokens/s | Stopped at |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in readings:
        stopped = "the token cap" if item.truncated else "the end of the page"
        lines.append(
            f"| `{item.model}` | {item.page} | {item.image_tokens} | {item.answer_tokens} "
            f"| {item.words} | {item.read_tps:.0f} | {item.write_tps:.0f} | {stopped} |"
        )
    lines += ["", "Per model, over the pages it read:", ""]
    for model in dict.fromkeys(item.model for item in readings):
        mine = [item for item in readings if item.model == model]
        low, typical, high = _spread([item.answer_tokens for item in mine])
        words_low, words_typical, words_high = _spread([item.words for item in mine])
        lines.append(
            f"- `{model}`: answer tokens per page {low} / {typical} / {high}, "
            f"words per page {words_low} / {words_typical} / {words_high}, "
            f"read {median(item.read_tps for item in mine):.0f} tokens/s, "
            f"write {median(item.write_tps for item in mine):.0f} tokens/s "
            f"({len(mine)} pages)"
        )
    return "\n".join(lines)


def _catalog_lines(readings: Sequence[Reading]) -> str:
    """Return the catalog entries to paste: the answer length and the page's word count."""
    if not readings:
        return ""
    lines = ["", "For the catalog, from the pages above:", ""]
    for model in dict.fromkeys(item.model for item in readings):
        mine = [item for item in readings if item.model == model]
        low, typical, high = _spread([item.answer_tokens for item in mine])
        lines.append(
            f"`{model}`: answer_length=AnswerLength(low={low}, typical={typical}, high={high})"
        )
    words = _spread([item.words for item in readings])[1]
    lines += [
        "",
        f"TYPICAL_PAGE_WORDS = {words}",
        "",
        "Answer tokens per page, not per 100 words: a reading model answers with the page's text.  "
        "A page whose answer stopped at the token cap is a lower bound, not a measurement.",
    ]
    return "\n".join(lines)


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    """Return the parsed command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--pages",
        nargs="+",
        required=True,
        type=Path,
        help="the test pages: image files, or directories of them",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="the models to measure (default: every catalogued reading model)",
    )
    parser.add_argument(
        "--url", default=DEFAULT_URL, help="the Ollama server (default: %(default)s)"
    )
    parser.add_argument("--language", default="English", help="the language of the pages")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Measure every model on every page and print the report; return the exit code."""
    args = _parse(argv)
    pages = _pages(args.pages)
    if not pages:
        print(f"no image below {', '.join(str(path) for path in args.pages)}", file=sys.stderr)
        return 1
    models = args.models or [spec.tag for spec in OLLAMA_CATALOG if spec.category == "ocr"]
    ocr = OcrConfig()
    figures = _Figures()
    client = tool_reading_client(args.url)
    requests = tool_requests(args.url)
    store = tool_model_store()
    engines = tool_engines(
        args.url,
        exchanges=APP_EXCHANGES,
        client=client,
        pages=tool_page_ports(args.url, client=client, store=store),
        figures=figures.add,
    )
    readings: list[Reading] = []
    with tempfile.TemporaryDirectory(prefix="ocr-page-tokens-") as tmp:
        tmp_dir = Path(tmp)
        prepared = [(page, _prepared(page, tmp_dir, ocr, store)) for page in pages]
        for model in models:
            _warm_up(requests, model)
            for page, image in prepared:
                reading = _read(engines, figures, model, page, image, args.language)
                if reading is not None:
                    readings.append(reading)
    print(_report(readings))
    print(_catalog_lines(readings))
    return 0 if readings else 1


if __name__ == "__main__":
    sys.exit(main())
