"""Deterministic single-document windows for long-context continuation."""

import hashlib
from bisect import bisect_right
from dataclasses import dataclass

from cahokia.data.audit import RECORD

SIZES = (1024, 2048, 4096, 8192)
TARGETS_PER_UPDATE = 8192
SEED = "cahokia-context-v1"
CYCLES = (
    (1024, 2048, 2048, 2048),
    (1024, 2048, 4096, 4096),
    (1024, 8192, 4096, 8192, 2048, 8192, 1024, 8192),
)
STAGE_UPDATES = 16


def planned_context(index, maximum):
    stage = min(index // STAGE_UPDATES, SIZES.index(maximum) - 1)
    if stage < 0:
        return SIZES[0]
    cycle = CYCLES[stage]
    return cycle[(index - stage * STAGE_UPDATES) % len(cycle)]


@dataclass(frozen=True)
class Document:
    start: int
    length: int
    source_cursor: int


class Windows:
    def __init__(self, context, documents):
        self.context = context
        self.documents = sorted(documents, key=lambda item: stable_key(item.source_cursor))
        self.ends = [0]
        for doc in self.documents:
            self.ends.append(self.ends[-1] + (doc.length - 1) // context)

    def __len__(self):
        return self.ends[-1]

    def at(self, index):
        if not 0 <= index < len(self):
            raise ValueError("context inventory does not wrap")
        location = bisect_right(self.ends, index) - 1
        doc = self.documents[location]
        return doc.start + (index - self.ends[location]) * self.context


def stable_key(cursor):
    return hashlib.blake2b(f"{SEED}/{cursor}".encode(), digest_size=8).digest()


def context_windows(parts):
    buckets = {size: [] for size in SIZES}
    prior = 0
    for part in parts:
        offset = 0
        for start, length, cursor, _ in RECORD.iter_unpack((part.path / "train.index").read_bytes()):
            if start != offset or length < 3:
                raise ValueError("invalid indexed training document")
            widths = [size for size in SIZES if length > size]
            if widths:
                # Retain most eligible long documents for the widest bucket.
                draw = int.from_bytes(stable_key(cursor)[:2], "little") % 100
                chosen = widths[-1] if draw < 80 or len(widths) == 1 else widths[draw % (len(widths) - 1)]
                buckets[chosen].append(Document(prior + start, length, cursor))
            offset += length
        if offset != part.manifest["splits"]["train"]["tokens"]:
            raise ValueError("training document boundaries differ from the manifest")
        prior += offset
    return {width: Windows(width, docs) for width, docs in buckets.items()}


def context_plan(windows, updates, maximum):
    available = {width: len(pool) for width, pool in windows.items()}
    used = dict.fromkeys(windows, 0)
    plan = []
    for index in range(updates):
        context = planned_context(index, maximum)
        count = TARGETS_PER_UPDATE // context
        start = used[context]
        if start + count > available[context]:
            raise ValueError(f"insufficient {context}-token document windows at update {index + 1}")
        plan.append((context, start, count))
        used[context] += count
    return plan, used
