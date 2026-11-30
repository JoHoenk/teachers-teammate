"""Shared helpers for the unit tests of the add-on folder, its staging and its pip runs.

What pip leaves in a folder is the same in four test files: a ``<name>-<version>.dist-info`` with a
RECORD (and a WHEEL when the wheels' tags matter), a frozen bundle with its pins file, and the
version the installed app reports.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

from teachers_teammate.infrastructure import addon_folder, addon_list


def _dist_info(
    pkg_dir: Path,
    name: str,
    version: str,
    files: tuple[str, ...] = (),
    tags: tuple[str, ...] = (),
) -> None:
    """Plant what pip leaves for a package: ``<name>-<version>.dist-info`` with a RECORD.

    *tags* become the ``Tag:`` lines of the ``WHEEL`` file pip writes beside the RECORD; without
    them the distribution has no WHEEL file at all.
    """
    info = pkg_dir / f"{name}-{version}.dist-info"
    info.mkdir(parents=True)
    record = [f"{name}/__init__.py,sha256=x,1", *(f"{file},sha256=x,1" for file in files)]
    (pkg_dir / name).mkdir(exist_ok=True)
    (pkg_dir / name / "__init__.py").write_text("", encoding="utf-8")
    for file in files:
        (pkg_dir / file).parent.mkdir(parents=True, exist_ok=True)
        (pkg_dir / file).write_text("", encoding="utf-8")
    (info / "RECORD").write_text("\n".join(record) + "\n", encoding="utf-8")
    if tags:
        wheel = ["Wheel-Version: 1.0", "Generator: bdist_wheel (0.43.0)", "Root-Is-Purelib: false"]
        wheel += [f"Tag: {tag}" for tag in tags]
        (info / "WHEEL").write_text("\n".join(wheel) + "\n", encoding="utf-8")


def _frozen_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A frozen app whose bundle pins numpy 2.5.4 and pydantic 2.14.3; returns the pins file."""
    bundle = tmp_path / "bundle"
    pins = bundle / addon_list.ADDON_CONSTRAINTS_RELATIVE
    pins.parent.mkdir(parents=True)
    pins.write_text("numpy==2.5.4\npydantic==2.14.3\n", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    return pins


def _python_314(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend the installed app runs CPython 3.14 (the version is patched, not read)."""
    monkeypatch.setattr(addon_folder, "_running_python", lambda: (3, 14))
    monkeypatch.setattr(sys, "frozen", True, raising=False)


def _plant_package(pkg_dir: Path, dist: str, files: list[str], *, record: bool = True) -> None:
    """Create *files* under *pkg_dir* and a ``<dist>.dist-info`` that lists them in RECORD."""
    dist_info = pkg_dir / f"{dist}.dist-info"
    dist_info.mkdir(parents=True)
    for name in files:
        path = pkg_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    if record:
        lines = [f"{name},sha256=abc,1" for name in files]
        lines.append(f"{dist}.dist-info/RECORD,,")
        (dist_info / "RECORD").write_text("\n".join(lines), encoding="utf-8")
