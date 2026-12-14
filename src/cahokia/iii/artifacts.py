"""Private III namespace and immutable, authenticated artifact directories."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from cahokia.campaign import artifact_home, STORAGE_CAP_GIB
from cahokia.cli import GIB, storage_plan

from .config import canonical, fingerprint

SHA = re.compile("[a-f0-9]{64}")
SLUG = re.compile("[a-z][a-z0-9_-]{0,62}")
RESERVE = 2 * GIB
FLOOR = 15 * GIB
# The III-only December 14 extension was specified in decimal GB.
PROJECT_BYTES = STORAGE_CAP_GIB * GIB + 15_000_000_000


def root(area, name=None):
    if area not in {
        "input",
        "data",
        "runs",
        "exports",
        "decisions",
        "reports",
        "scratch",
        "protected",
    }:
        raise ValueError("invalid III artifact area")
    if name is not None and (not isinstance(name, str) or not SLUG.fullmatch(name)):
        raise ValueError("invalid III artifact name")
    base = artifact_home() / "iii" / area
    path = base if name is None else base / name
    if path.resolve() != path:
        raise ValueError("redirected III namespace")
    return path


def storage(additional=0):
    """Read-only estimate using the whole project root, including archived lineages."""
    if type(additional) is not int or additional < 0:
        raise ValueError("invalid storage request")
    result = storage_plan(
        artifact_home(),
        Path(__file__).resolve().parents[3],
        PROJECT_BYTES,
        FLOOR,
        additional + RESERVE,
    )
    del result["home"]
    return result


def space(additional=0):
    result = storage(additional)
    if not result["fits"]:
        raise RuntimeError("insufficient storage including checkpoint reserve")
    return result


def sha(path, *, tick=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a regular artifact file")
    with path.open("rb") as handle:
        if tick is None:
            return hashlib.file_digest(handle, "sha256").hexdigest()
        digest = hashlib.sha256()
        while chunk := handle.read(4 * 1024**2):
            digest.update(chunk)
            tick()
        return digest.hexdigest()


def sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, data, *, replace=False):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_bytes(canonical(data) + b"\n")
        sync(temp)
        if replace:
            temp.replace(path)
        else:
            os.link(temp, path)
        sync(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def distinct_keys(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON field")
    return fields


def read_json(path):
    if path.is_symlink():
        raise ValueError("redirected receipt")
    return json.loads(path.read_bytes(), object_pairs_hook=distinct_keys)


def sign(body):
    if "identity" in body:
        raise ValueError("reserved identity field")
    return dict(body, identity=fingerprint(body))


def check(obj, expected=None):
    body = dict(obj)
    digest = body.pop("identity", None)
    if fingerprint(body) != digest or (expected is not None and digest != expected):
        raise ValueError("identity mismatch")
    return obj


@contextmanager
def publication(destination):
    """Only publish a complete new tree. Never repurpose a previous path."""
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination.name)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".building-") as tmp:
        stage = Path(tmp)
        yield stage
        for path in stage.iterdir():
            if path.is_symlink() or not path.is_file():
                raise ValueError("artifact must contain regular files only")
            sync(path)
        sync(stage)
        if destination.exists():
            raise FileExistsError(destination.name)
        stage.rename(destination)
        sync(destination.parent)


def seal(stage, kind, meta):
    members = {p.name: sha(p) for p in sorted(stage.iterdir())}
    if not members or "manifest.json" in members:
        raise ValueError("invalid artifact membership")
    receipt = sign(dict(kind=kind, files=members, meta=meta))
    write_json(stage / "manifest.json", receipt)
    return receipt


def verify(directory, kind, expected=None):
    if directory.is_symlink():
        raise ValueError("redirected directory")
    rec = check(read_json(directory / "manifest.json"), expected)
    members = {p.name: sha(p) for p in directory.iterdir() if p.name != "manifest.json"}
    if rec["kind"] != kind or not members or members != rec["files"]:
        raise ValueError("artifact kind or checksum mismatch")
    return rec
