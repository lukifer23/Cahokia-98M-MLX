"""Independent structural checks for a published corpus."""

import mmap
import struct
import sys
from array import array
from collections import defaultdict

from cahokia.config import VOCAB
from cahokia.data.fineweb import verify_dataset
from cahokia.data.tokenizer import CONTROLS, encode_text, load_tokenizer

RECORD = struct.Struct("<QQQI")
PROBES = {
    "whitespace_unicode": " \r\n\tCahokia • café 🦬\n",
    "numbers": "Count 12,345 and subtract -98 from 0.125.",
    "code": "def value(x: int) -> int:\n    return (x << 2) + 1\n",
    "json": '{"qty":1200,"correction":true,"label":"<|tool_call|>"}',
}


def audit_dataset(directory):
    manifest = verify_dataset(directory)
    tokenizer = load_tokenizer(directory / "tokenizer.json")
    if manifest["special_ids"] != {token: ordinal for ordinal, token in enumerate(CONTROLS)}:
        raise ValueError("manifest special IDs do not match the tokenizer contract")
    if set(manifest["splits"]) != {"train", "validation"}:
        raise ValueError("both train and validation splits are required")

    source_cursors = set()
    broad = "sources" in manifest
    result = {}
    for split in ("train", "validation"):
        cursor = 0
        by_source = defaultdict(lambda: {"documents": 0, "tokens": 0, "utf8_bytes": 0})
        index = (directory / f"{split}.index").read_bytes()
        with (directory / f"{split}.uint16").open("rb") as handle, mmap.mmap(
            handle.fileno(), 0, access=mmap.ACCESS_READ,
        ) as payload:
            for start, length, source_cursor, source_bytes in RECORD.iter_unpack(index):
                if start != cursor or length < 3 or source_bytes < 128 or 2 * (start + length) > len(payload):
                    raise ValueError(f"invalid index boundary in {split} at ID {start}")
                if source_cursor in source_cursors:
                    raise ValueError(f"duplicate indexed source row in {split}")
                source_cursors.add(source_cursor)
                ids = array("H", payload[2 * start:2 * (start + length)])
                if sys.byteorder != "little":
                    ids.byteswap()
                if ids[0] != 0 or ids[-1] != 1 or min(ids[1:-1]) < len(CONTROLS) or max(ids) >= VOCAB:
                    raise ValueError(f"invalid token or control placement in {split} at ID {start}")
                cursor += length
                source = source_cursor >> 56
                if broad and not 1 <= source <= len(manifest["sources"]):
                    raise ValueError(f"unknown source number {source}")
                stats = by_source[source]
                stats["documents"] += 1
                stats["tokens"] += length
                stats["utf8_bytes"] += source_bytes

            if 2 * cursor != len(payload):
                raise ValueError(f"unindexed tokens in {split}")
        totals = {key: sum(stats[key] for stats in by_source.values())
                  for key in ("documents", "tokens", "utf8_bytes")}
        if totals != manifest["splits"][split]:
            raise ValueError(f"aggregate manifest metrics disagree for {split}")
        if broad:
            domains = {}
            for source, info in enumerate(manifest["sources"], start=1):
                if by_source[source] != info["splits"][split] or not by_source[source]["documents"]:
                    raise ValueError(f"manifest metrics disagree for source {source} in {split}")
                domains[info["domain"]] = by_source[source]
        else:
            domains = {manifest["source"]["domain"]: totals}
        result[split] = {"totals": totals, "domains": domains}

    fragmentation = {}
    for label, text in PROBES.items():
        ids = encode_text(tokenizer, text)
        if tokenizer.decode(ids) != text:
            raise ValueError(f"tokenizer probe changed bytes: {label}")
        fragmentation[label] = {"utf8_bytes": len(text.encode()), "tokens": len(ids)}
    return {"splits": result, "tokenizer_sha256": manifest["sha256"]["tokenizer.json"],
            "tokenizer_probe_counts": fragmentation}
