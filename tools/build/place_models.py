#!/usr/bin/env python3
"""Lay the model files the wheel carries out beside the package.

The eight files pinned in ``teachers_teammate/domain/local_models.py`` are Bazel ``http_file``
downloads (``MODULE.bazel``); this tool writes them as ``_models/<repo>/<revision>/<file>``
below the folder it is given, with each model folder's ``.verified`` marker, and refuses a file
whose size or SHA-256 is not the pinned one.  A pin that changes without its ``http_file``
following it fails the build here, not on a teacher's computer.

Usage (a genrule in ``teachers_teammate/BUILD`` runs this; ``wheel_data`` names the outputs):

    place_models.py OUTDIR FILE...

*FILE* are the downloads, in the order :func:`bundled_files` names them.  A source checkout gets
the same layout by downloading instead: ``tools/build/fetch_models.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
from pathlib import Path
import shutil
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from teachers_teammate.domain.local_models import LocalModel, ModelFile

ROOT = Path(__file__).resolve().parent.parent.parent

# The build runs inside the build environment, which has the project installed; a developer
# running this from a plain checkout does not.  The repo root makes it importable either way.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_CHUNK = 1024 * 1024


def bundled_models() -> tuple[LocalModel, ...]:
    """Return the model sets every install carries: the reader, then the page models."""
    from teachers_teammate.domain.local_models import (  # noqa: PLC0415
        PAGE_MODELS,
        READER_MODELS,
    )

    return (*READER_MODELS, *PAGE_MODELS)


def bundled_files() -> tuple[tuple[LocalModel, ModelFile], ...]:
    """Return every file of the bundled models, in the order the arguments arrive."""
    return tuple((model, file) for model in bundled_models() for file in model.files)


def place(output: Path, sources: Sequence[Path]) -> None:
    """Write *sources* into *output* as the bundled models, checking each against its pin."""
    from teachers_teammate.domain.local_models import MODEL_MARKER, model_folder  # noqa: PLC0415

    pairs = bundled_files()
    if len(sources) != len(pairs):
        raise SystemExit(f"expected {len(pairs)} model files, got {len(sources)}")
    for (model, file), source in zip(pairs, sources, strict=True):
        target = output / model_folder(model) / file.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        check(target, file)
    for model in bundled_models():
        marker = output / model_folder(model) / MODEL_MARKER
        marker.write_text(model.revision, encoding="utf-8")


def check(path: Path, file: ModelFile) -> None:
    """Fail the build when *path* is not the file *file* pins."""
    size = path.stat().st_size
    if size != file.size:
        raise SystemExit(f"{path}: {size} bytes, the pin says {file.size}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    if digest.hexdigest() != file.sha256:
        raise SystemExit(f"{path}: SHA-256 {digest.hexdigest()}, the pin says {file.sha256}")


def main(argv: list[str]) -> int:
    """Place the model files *argv* names below the folder it names first."""
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    place(Path(argv[0]), [Path(argument) for argument in argv[1:]])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
