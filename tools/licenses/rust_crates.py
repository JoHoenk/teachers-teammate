"""The Rust crates compiled into a wheel, and the licence files each of them publishes.

A Rust extension links its crates into one binary, while its wheel carries only the package's own
licence.  Most such wheels list their crates in a CycloneDX SBOM; ``[crates]`` in ``policy.toml``
lists them for one that does not.  Only what a crate's licence asks of a binary is printed: its
notices are read from its release on crates.io and checked against the digest the registry's index
states.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
import tomllib
import urllib.request
import zipfile

_INDEX = "https://index.crates.io"
_DOWNLOADS = "https://static.crates.io/crates"

_NATIVE = re.compile(r"\.(so|pyd|dylib)(\.|$)")
#: What a Rust binary still names after stripping: a crate's source path, or the compiler.
_RUST_MARK = re.compile(rb"[/\\]cargo[/\\]registry|\.cargo[/\\]registry|rustc[ /-](version )?\d")
_LICENSE_FILE = re.compile(r"^(UN)?(LICEN[CS]E|COPYING|COPYRIGHT|NOTICE)", re.IGNORECASE)
#: Folders of a crate that are not compiled into what links it.
_NOT_LINKED = frozenset({"tests", "test", "benches", "examples"})

_APACHE = "Apache-2.0"
#: Licences that ask nothing of a binary.
_NOTICE_FREE = ("0BSD", "BSL-1.0", "CC0-1.0", "MIT-0", "Unlicense", "Zlib")

#: The first line of a compiled file, which names the row it was made for.
HEADING = "Rust crates compiled into "


@dataclass(frozen=True, order=True)
class Crate:
    """One crate release."""

    name: str
    version: str

    @property
    def label(self) -> str:
        """Return ``name version``."""
        return f"{self.name} {self.version}"


@dataclass(frozen=True)
class Release:
    """What a crate's published archive says about its licence."""

    license: str
    files: dict[str, bytes]


def parse(spec: str) -> Crate:
    """Return the crate a ``name@version`` entry names."""
    name, _, version = spec.partition("@")
    return Crate(name, version)


def sbom_crates(wheel: Path) -> set[Crate]:
    """Return the registry crates a wheel's SBOMs say are linked into it.

    A crate built from a path is the package's own code, and one of scope ``excluded`` only
    runs at build time.
    """
    found: set[Crate] = set()
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if ".dist-info/sboms/" not in name or not name.endswith(".json"):
                continue
            for entry in json.loads(archive.read(name)).get("components", []):
                if not str(entry.get("purl", "")).startswith("pkg:cargo/"):
                    continue
                if str(entry.get("bom-ref", "")).startswith("path+"):
                    continue
                if entry.get("scope") != "excluded":
                    found.add(Crate(entry["name"], entry["version"]))
    return found


def has_rust(wheel: Path) -> bool:
    """Return whether a library inside *wheel* was built by the Rust compiler."""
    with zipfile.ZipFile(wheel) as archive:
        return any(
            _RUST_MARK.search(archive.read(name))
            for name in archive.namelist()
            if _NATIVE.search(name)
        )


def expression(license_field: str) -> str:
    """Return a ``Cargo.toml`` license field as SPDX writes it (the old ``/`` means ``OR``)."""
    return " ".join(license_field.replace("/", " OR ").split())


def taken(license_expression: str) -> str:
    """Return the licence a crate is used under: of a choice, the one that asks the least."""
    if " AND " in license_expression:
        return license_expression
    options = license_expression.split(" OR ")
    return next((c for c in (*_NOTICE_FREE, _APACHE, "MIT") if c in options), license_expression)


def read_archive(data: bytes, crate: Crate) -> Release:
    """Return the licence and the licence files of a ``.crate`` archive."""
    root = f"{crate.name}-{crate.version}"
    files: dict[str, bytes] = {}
    package: dict = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive.getmembers():
            path = PurePosixPath(member.name)
            if not member.isfile() or path.parts[0] != root:
                continue
            inner = PurePosixPath(*path.parts[1:])
            content = archive.extractfile(member)
            if content is None:
                continue
            if str(inner) == "Cargo.toml":
                package = tomllib.loads(content.read().decode("utf-8")).get("package", {})
            elif (
                _LICENSE_FILE.match(inner.name)
                and inner.suffix != ".rs"
                and not _NOT_LINKED.intersection(inner.parts[:-1])
            ):
                files[str(inner)] = content.read()
    return Release(expression(str(package.get("license", ""))), files)


def _index_path(name: str) -> str:
    """Return where the registry index keeps the releases of *name*."""
    name = name.lower()
    if len(name) <= 2:
        return f"{len(name)}/{name}"
    if len(name) == 3:
        return f"3/{name[0]}/{name}"
    return f"{name[:2]}/{name[2:4]}/{name}"


def _get(url: str) -> bytes:
    """Return the body of *url*; the registry asks a client to name itself."""
    request = urllib.request.Request(url, headers={"User-Agent": "license-inventory"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def release(crate: Crate) -> Release:
    """Download *crate* and return what its archive says, if the digest is the index's."""
    lines = _get(f"{_INDEX}/{_index_path(crate.name)}").decode("utf-8").splitlines()
    digests = {entry["vers"]: entry["cksum"] for entry in map(json.loads, lines)}
    version = crate.version
    if version not in digests:
        raise SystemExit(f"crates.io has no {crate.label}")
    data = _get(f"{_DOWNLOADS}/{crate.name}/{crate.name}-{version}.crate")
    digest = hashlib.sha256(data).hexdigest()
    if digest != digests[version]:
        raise SystemExit(f"{crate.label} does not match the digest of the index ({digest})")
    return read_archive(data, crate)


def _text(data: bytes) -> str:
    """Return a licence file as text with plain line breaks."""
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n").strip()


def _apache_text(releases: Iterable[tuple[Crate, Release]]) -> str:
    """Return the Apache-2.0 text as one of the crates publishes it."""
    for _, found in releases:
        for data in found.files.values():
            text = _text(data)
            if "Version 2.0, January 2004" in text and "TERMS AND CONDITIONS" in text:
                return text
    raise SystemExit("no crate publishes the Apache-2.0 text")


def render(component: str, version: str, releases: Iterable[tuple[Crate, Release]]) -> str:
    """Return the notices of *component*'s crates: the list, then what their licences ask for.

    Apache-2.0 is printed once, with the ``NOTICE`` files of the crates taken under it.  Another
    licence that asks for its notice brings the crate's own files; identical ones, apart from
    their line breaks, are printed once.
    """
    releases = sorted(releases, key=lambda pair: pair[0])
    lines = [
        f"{HEADING}{component} {version}",
        "",
        "Each under the license named; its source is https://crates.io/crates/<name>/<version>.",
        "",
    ]
    lines += [f"  {crate.label}: {taken(found.license)}" for crate, found in releases]
    if any(taken(found.license) == _APACHE for _, found in releases):
        lines += ["", f"----- {_APACHE} -----", "", _apache_text(releases)]
    texts: dict[str, tuple[str, list[str]]] = {}
    for crate, found in releases:
        choice = taken(found.license)
        if choice in _NOTICE_FREE:
            continue
        files = {
            path: data
            for path, data in found.files.items()
            if choice != _APACHE or PurePosixPath(path).name.upper().startswith("NOTICE")
        }
        if choice != _APACHE and not files:
            raise SystemExit(f"{crate.label} is {choice} and publishes no text for it")
        for path, data in sorted(files.items()):
            text = _text(data)
            _, owners = texts.setdefault(" ".join(text.split()), (text, []))
            owners.append(f"{crate.label} ({path})")
    for text, owners in texts.values():
        lines += ["", f"----- {', '.join(owners)} -----", "", text]
    return "\n".join(lines) + "\n"
