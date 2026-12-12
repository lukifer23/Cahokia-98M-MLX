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


def context_windows(parts, sizes=SIZES):
    buckets = {size: [] for size in sizes}
    prior = 0
    for part in parts:
        offset = 0
        for start, length, cursor, _ in RECORD.iter_unpack((part.path / "train.index").read_bytes()):
            if start != offset or length < 3:
                raise ValueError("invalid indexed training document")
            widths = [size for size in sizes if length > size]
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


def context_plan(windows, updates, maximum, *, successor=False):
    available = {width: len(pool) for width, pool in windows.items()}
    used = dict.fromkeys(windows, 0)
    plan = []
    for index in range(updates):
        context = ii_length(index, maximum) if successor else planned_context(index, maximum)
        count = max(1, TARGETS_PER_UPDATE // context)
        start = used[context]
        if start + count > available[context]:
            raise ValueError(f"insufficient {context}-token document windows at update {index + 1}")
        plan.append((context, start, count))
        used[context] += count
    return plan, used


II_SIZES = (*SIZES, 12288, 16384)
II_POLICY = "cahokia-ii-context-v1"


def ii_length(index, maximum):
    if index < 0 or maximum not in II_SIZES:
        raise ValueError("unsupported Cahokia II context schedule")
    # Continue the historical length ladder while retaining rehearsal of shorter windows.
    if maximum <= 8192 or index < 3 * STAGE_UPDATES:
        return planned_context(index, min(8192, maximum))
    if maximum == 12288 or index < 4 * STAGE_UPDATES:
        return (1024, 12288, 8192, 12288, 4096, 12288, 2048, 12288)[index % 8]
    return (1024, 16384, 8192, 16384, 4096, 12288, 2048, 16384)[index % 8]


def ii_windows(parts, maximum):
    if maximum not in II_SIZES:
        raise ValueError("unsupported length")
    return context_windows(parts, tuple(width for width in II_SIZES if width <= maximum))


def ii_depth(cursor, count):
    if count < 1 or cursor < 0 or cursor % count:
        raise ValueError("invalid length-bucket cursor")
    return (2, 1, 2, 3)[(cursor // count) % 4]
