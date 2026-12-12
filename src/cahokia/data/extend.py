"""Expand the broad corpus while preserving the original tokenizer and holdout."""

import json
import mmap
import os
import sqlite3
import struct
import sys
import tempfile
from array import array
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict
from pathlib import Path

from huggingface_hub import HfFileSystem

from cahokia.data.audit import audit_split
from cahokia.data.fineweb import sha256_file
from cahokia.data.mixture import INDEX, SEED, SOURCES, WEIGHTS, UniqueDocuments, eligible, signature, split_document
from cahokia.data.stream import PART_FILES, part_path, read_parts
from cahokia.data.tokenizer import encode_text, load_tokenizer

FINGERPRINT = struct.Struct("<32sB")


def prefix_staging_bytes(base):
    # The temporary B-trees (including the rollback journal) scale with prior
    # documents even when requesting a very small append.
    indexes = [base / "validation.index", base / "train.index",
               *base.parent.glob(f"{base.name}-[0-9][0-9][0-9][0-9][0-9][0-9]/train.index")]
    documents = 0
    for path in indexes:
        count, tail = divmod(path.stat().st_size, INDEX.size)
        if tail:
            raise ValueError("unaligned corpus index")
        documents += count
    return documents * 2048


def write_fingerprint(handle, fingerprint):
    digest, anchors = fingerprint
    handle.write(FINGERPRINT.pack(digest, len(anchors)))
    handle.write(b"".join(anchors))


def read_fingerprints(handle):
    while encoded := handle.read(FINGERPRINT.size):
        digest, count = FINGERPRINT.unpack(encoded)
        if count > 12:
            raise ValueError("invalid corpus fingerprint")
        packed = handle.read(count * 8)
        if len(packed) != count * 8:
            raise ValueError("truncated corpus fingerprint")
        yield digest, [packed[i:i + 8] for i in range(0, len(packed), 8)]


def load_previous_fingerprints(parts, tokenizer, seen, admit=None):
    base = parts[0].path
    for split in ("train", "validation"):
        with (base / f"{split}.uint16").open("rb") as handle, mmap.mmap(
            handle.fileno(), 0, access=mmap.ACCESS_READ,
        ) as payload:
            for start, length, _, _ in INDEX.iter_unpack((base / f"{split}.index").read_bytes()):
                ids = array("H", payload[2 * (start + 1):2 * (start + length - 1)])
                if sys.byteorder != "little":
                    ids.byteswap()
                seen.insert(*signature(tokenizer.decode(ids.tolist())))
    seen.database.commit()
    for part in parts[1:]:
        with (part.path / "fingerprints.bin").open("rb") as handle:
            count = 0
            for count, (digest, anchors) in enumerate(read_fingerprints(handle), 1):
                seen.insert(digest, anchors)
                if admit and count % 16384 == 0:
                    admit()
            if count != part.manifest["splits"]["train"]["documents"]:
                raise ValueError("fingerprint count differs from training document count")
        if admit:
            admit()
        seen.database.commit()


def extend_mixture(base, targets, *, admit=None):
    if not 1_000_000 <= targets <= 250_000_000:
        raise ValueError("extension size must be 1–250 million train IDs")
    parts = read_parts(base)
    last = parts[-1]
    source_plan = [{key: value for key, value in row.items() if key in asdict(SOURCES[0])}
                   for row in last.manifest["sources"]]
    if source_plan != json.loads(json.dumps([asdict(source) for source in SOURCES])):
        raise ValueError("pinned source plan changed")
    location = part_path(base, len(parts))
    tokenizer = load_tokenizer(base / "tokenizer.json")
    fs = HfFileSystem(skip_instance_cache=True)
    with tempfile.TemporaryDirectory(dir=base.parent, prefix=".extension-") as directory:
        scratch = Path(directory)
        staged = scratch / "part"
        staged.mkdir()
        with closing(sqlite3.connect(scratch / "dedup.sqlite3")) as db:
            seen = UniqueDocuments(db)
            load_previous_fingerprints(parts, tokenizer, seen, admit)
            manifest = stage_part(fs, staged, tokenizer, seen, last, targets, admit=admit)
        manifest.update(extension_format=1, number=len(parts), parent_sha256=last.digest,
                        tokenizer_sha256=parts[0].manifest["sha256"]["tokenizer.json"], order_seed=SEED)
        audit_split(staged, "train", manifest, set(), previous_sources=last.manifest["sources"])
        manifest["sha256"] = {name: sha256_file(staged / name) for name in sorted(PART_FILES)}
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for path in staged.iterdir():
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
        with directory_fd(staged) as fd:
            os.fsync(fd)
        if admit is not None:
            admit()
        staged.rename(location)
        with directory_fd(base.parent) as fd:
            os.fsync(fd)
    return manifest


@contextmanager
def directory_fd(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        yield fd
    finally:
        os.close(fd)


def stage_part(fs, output, tokenizer, seen, last, targets, *, admit):
    totals = {"documents": 0, "tokens": 0, "utf8_bytes": 0}
    domains = [dict(totals) for _ in SOURCES]
    metrics = [{"source_cursor": item["source_cursor"], "duplicates": 0,
                "exact_duplicates": 0, "near_duplicates": 0, "held_out": 0, "size_rejected": 0,
                "rows_scanned": 0, "metadata_rejected": 0}
               for item in last.manifest["sources"]]
    streams = [eligible(fs, source, metric, metric["source_cursor"])
               for source, metric in zip(SOURCES, metrics, strict=True)]
    goals = [targets * weight // 100 for weight in WEIGHTS]
    with ExitStack() as stack:
        payload, index, receipt = [stack.enter_context((output / name).open("wb"))
                                   for name in ("train.uint16", "train.index", "fingerprints.bin")]
        for stream in streams:
            stack.callback(stream.close)
        while remaining := [i for i, goal in enumerate(goals) if domains[i]["tokens"] < goal]:
            chosen = min(remaining, key=lambda i: domains[i]["tokens"] / WEIGHTS[i])
            try:
                cursor, uid, text, size = next(streams[chosen])
            except StopIteration as exc:
                raise ValueError(f"pinned source exhausted: {SOURCES[chosen].domain}") from exc
            if split_document(uid) != "train":
                metrics[chosen]["held_out"] += 1
                continue
            fingerprint = signature(text)
            if not seen.consider(fingerprint):
                exact = seen.database.execute("SELECT 1 FROM seen WHERE digest = ?", (fingerprint[0],)).fetchone()
                metrics[chosen]["exact_duplicates" if exact else "near_duplicates"] += 1
                metrics[chosen]["duplicates"] += 1
                continue
            ids = array("H", [0, *encode_text(tokenizer, text), 1])
            if sys.byteorder != "little":
                ids.byteswap()
            ids.tofile(payload)
            index.write(INDEX.pack(totals["tokens"], len(ids), ((chosen + 1) << 56) | cursor, size))
            write_fingerprint(receipt, fingerprint)
            for row in (totals, domains[chosen]):
                row["documents"] += 1
                row["tokens"] += len(ids)
                row["utf8_bytes"] += size
            if totals["documents"] % 1024 == 0:
                seen.database.commit()
                if admit is not None:
                    admit()
    return {"requested_train_ids": targets, "splits": {"train": totals}, "sources": [
        {**asdict(source), **metric, "weight": weight, "splits": {"train": domain}}
        for source, metric, domain, weight in zip(SOURCES, metrics, domains, WEIGHTS, strict=True)
    ]}
