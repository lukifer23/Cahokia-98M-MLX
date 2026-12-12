"""Append-only training corpus view with stable absolute token offsets."""

import json
import mmap
from bisect import bisect_right
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from cahokia.data.fineweb import sha256_file, verify_dataset

PART_FILES = {"train.uint16", "train.index", "fingerprints.bin"}


@dataclass(frozen=True)
class Part:
    path: Path
    manifest: dict
    digest: str


def part_path(base, number):
    return base.with_name(f"{base.name}-{number:06d}")


def read_parts(base):
    initial = verify_dataset(base)
    parts = [Part(base, initial, sha256_file(base / "manifest.json"))]
    if "sources" not in initial:
        return parts
    tokenizer = initial["sha256"]["tokenizer.json"]
    number = 1
    while (path := part_path(base, number)).is_dir():
        manifest_path = path / "manifest.json"
        with manifest_path.open() as handle:
            manifest = json.load(handle)
        expected = (1, number, parts[-1].digest, tokenizer, initial["order_seed"])
        actual = tuple(manifest[key] for key in (
            "extension_format", "number", "parent_sha256", "tokenizer_sha256", "order_seed",
        ))
        if actual != expected or set(manifest["sha256"]) != PART_FILES:
            raise ValueError(f"invalid corpus extension manifest: {path.name}")
        if manifest["splits"]["train"]["tokens"] * 2 != (path / "train.uint16").stat().st_size:
            raise ValueError(f"extension token count differs from file size: {path.name}")
        for name, digest in manifest["sha256"].items():
            if sha256_file(path / name) != digest:
                raise ValueError(f"extension checksum mismatch: {path.name}/{name}")
        parts.append(Part(path, manifest, sha256_file(manifest_path)))
        number += 1

    pending = sorted(base.parent.glob(f"{base.name}-[0-9][0-9][0-9][0-9][0-9][0-9]"))
    if len(pending) != len(parts) - 1:
        raise ValueError("corpus extension numbering has a gap")
    return parts


class TokenStream:
    def __init__(self, chunks):
        self.chunks = tuple(chunks)
        self.offsets = [0]
        for chunk in self.chunks:
            if len(chunk) % 2:
                raise ValueError("unaligned uint16 shard")
            self.offsets.append(self.offsets[-1] + len(chunk) // 2)

    def take(self, start, count):
        if start < 0 or count < 1 or start + count > self.offsets[-1]:
            raise ValueError("token range exceeds the published corpus")
        index = bisect_right(self.offsets, start) - 1
        end = start + count
        if end <= self.offsets[index + 1]:
            offset = self.offsets[index]
            return self.chunks[index][2 * (start - offset):2 * (end - offset)]
        result = bytearray()
        while start < end:
            offset = self.offsets[index]
            part_end = min(end, self.offsets[index + 1])
            result.extend(self.chunks[index][2 * (start - offset):2 * (part_end - offset)])
            start = part_end
            index += 1
        return result


@contextmanager
def open_tokens(parts):
    with ExitStack() as stack:
        chunks = []
        for part in parts:
            handle = stack.enter_context((part.path / "train.uint16").open("rb"))
            chunks.append(stack.enter_context(mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)))
        yield TokenStream(chunks)


def validate_checkpoint_prefix(state, parts, targets_per_update):
    recorded = state.get("dataset_prefix_sha256", [parts[0].digest])
    if not isinstance(recorded, list) or not 1 <= len(recorded) <= len(parts):
        raise ValueError("checkpoint corpus prefix length is invalid")
    if recorded != [part.digest for part in parts[:len(recorded)]]:
        raise ValueError("checkpoint corpus prefix changed")
    committed_ids = sum(part.manifest["splits"]["train"]["tokens"] for part in parts[:len(recorded)])
    expected_offset = state["update"] * targets_per_update
    if expected_offset >= committed_ids or state["next_source_cursor"] != expected_offset:
        raise ValueError("checkpoint cursor is not an update boundary in its recorded corpus")


def ii_registration(state, parts):
    """Check a II broad checkpoint against read_parts(). Only natural updates advance this cursor."""
    if (state["phase"], state["run"]) != ("ii-broad", "cahokia-ii"):
        raise ValueError("unexpected corpus owner")
    old = state["dataset_prefix_sha256"]
    if (not isinstance(old, list) or not 1 <= len(old) <= len(parts)
            or old != [p.digest for p in parts[:len(old)]]
            or old[0] != state["dataset_sha256"]
            or parts[0].manifest["sha256"]["tokenizer.json"] != state["tokenizer_sha256"]):
        raise ValueError("removed or changed Cahokia II corpus prefix")
    committed = sum(p.manifest["splits"]["train"]["tokens"] for p in parts[:len(old)])
    cursor = state["next_source_cursor"]
    if type(cursor) is not int or cursor % 4096 or not 0 <= cursor < committed:
        raise ValueError("text cursor outside original registration")
    return {"previous_parts": len(old), "previous_tip": old[-1], "previous_ids": committed,
            "parts": len(parts), "tip": parts[-1].digest, "cursor": cursor}


def verify_ii_append(state, expected, parts):
    """The sole admissible identity difference is a strictly longer authenticated chain."""
    differences = {k for k, v in expected.items() if k not in state or state[k] != v}
    receipt = ii_registration(state, parts)
    if (differences != {"dataset_prefix_sha256"} or receipt["previous_parts"] >= receipt["parts"]
            or expected["dataset_prefix_sha256"] != [p.digest for p in parts]):
        raise ValueError("expected a pure II corpus append")
    return receipt
