"""One mixed supervised pass. An ordinary response is never a fabricated computation."""

from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
import struct
import zlib

import numpy as np

from cahokia.iii.config import TURN, ASSISTANT, USER, fingerprint

from .batch import assistant
from .campaign import file_hash, put, read
from .corpus import directory, commit
from .features import request
from .material import restore
from .schedule import phases, event_depth, bucket, Work
from .worlds import rng

FORMAT = "assembly-instruction-1"
SIZES = {128: 16, 256: 8, 512: 4, 1024: 2}
STEPS = 8


def pairs(corpus, split="train"):
    page = corpus.page("instruction", split)
    index = corpus.entries("instruction", split)
    for entry in index:
        start, length, boundary = map(int, (entry["start"], entry["length"], entry["boundary"]))
        ids = tuple(map(int, page[start : start + length]))
        if (
            ids[0] != USER
            or ids[boundary - 1 : boundary + 1] != (TURN, ASSISTANT)
            or ids[-1] != TURN
            or len(ids) != length
        ):
            raise ValueError("wrong instruction wire")
        yield ids[: boundary + 1], ids[boundary + 1 :]


def plan(corpus, tick):
    """Use each accepted training answer once, even in a partially filled final bucket."""
    path = directory() / "instruction.pack"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        return verify(corpus, tick)
    tmp = path.with_suffix(".stage")
    if tmp.resolve() != tmp:
        raise ValueError("unsafe SFT stage")
    buckets = defaultdict(list)
    units = []
    totals = Counter()

    def write(f, context, rows):
        data = zlib.compress(
            json.dumps([r.record() for r in rows], separators=(",", ":")).encode(), 1
        )
        if restore(data) != tuple(rows):
            raise ValueError("unrecoverable instruction batch")
        units.append([f.tell(), context, len(rows)])
        f.write(struct.pack("<I", len(data)))
        f.write(data)
        totals["targets"] += sum(len(r.answer) for r in rows)
        totals["pairs"] += len(rows)
        totals[str(context)] += len(rows)
        rows.clear()

    with tmp.open("wb") as f:
        for i, (prompt, reply) in enumerate(pairs(corpus)):
            if i % 256 == 0:
                tick()
            text = corpus.tokenizer.decode(prompt[1:-2], skip_special_tokens=False)
            q = request(corpus.tokenizer, text)
            if q.tokens != prompt:
                raise ValueError("SFT prompt or occurrence mismatch")
            row = assistant(q, reply)
            size = next(k for k in SIZES if row.length <= k)
            rows = buckets[size]
            rows.append(row)
            totals[q.extraction.status] += 1
            if len(rows) == SIZES[size]:
                write(f, size, rows)
        for size, rows in buckets.items():
            if rows:
                write(f, size, rows)
    rng("sft-order").shuffle(units)
    commit(tmp, path)
    body = dict(
        version=FORMAT,
        corpus=corpus.receipt["identity"],
        files={path.name: file_hash(path, tick)},
        totals=totals,
        units=units,
    )
    put(receipt, dict(body, identity=fingerprint(body)))
    return verify(corpus, tick)


def verify(corpus, tick):
    path = directory() / "instruction.pack"
    meta = read(path.with_suffix(".json"))
    sig = meta.pop("identity")
    expected = corpus.receipt["corpora"]["instruction"]["train"]
    if (
        sig != fingerprint(meta)
        or meta["version"] != FORMAT
        or meta["corpus"] != corpus.receipt["identity"]
        or path.resolve() != path
        or file_hash(path, tick) != meta["files"][path.name]
        or meta["totals"]["targets"] != expected["targets"]
        or meta["totals"]["pairs"] != expected["documents"]
        or sum(r[2] for r in meta["units"]) != expected["documents"]
    ):
        raise ValueError("instruction identity or counts")
    return dict(meta, identity=sig)


def batch(schedule, index):
    offset, context, n = schedule["units"][index]
    with (directory() / "instruction.pack").open("rb") as f:
        f.seek(offset)
        size = struct.unpack("<I", f.read(4))[0]
        rows = restore(f.read(size))
    if len(rows) != n or max(r.length for r in rows) > context:
        raise ValueError("wrong SFT row count or shape")
    return rows


@lru_cache(2)
def rehearsals(target, number):
    # Sample without replacement from already used natural and structured work.
    # Replay has its own explicit counters, including any repeated targets.
    groups = math.ceil(number / STEPS)
    if target < groups or sum(phases(target)) < groups:
        raise ValueError("insufficient rehearsal material")
    indices = rng("sft-replay", target).sample(range(target), groups)
    ends = np.cumsum(phases(target)).tolist()
    events = []
    for n in rng("sft-events", target).sample(range(ends[-1]), groups):
        phase = next(i for i, end in enumerate(ends) if n < end)
        events.append((phase, n - (ends[phase - 1] if phase else 0)))
    return indices, events


def next_post(cursor, target, schedule):
    from .corpus import work

    total = len(schedule["units"])
    used = cursor.instruction
    rounds = used // STEPS if used < total else math.ceil(total / STEPS)
    count = cursor.events - sum(phases(target))
    if (
        cursor.text != target
        or used > total
        or cursor.replay < 0
        or count < 0
        or not rounds - 1 <= cursor.replay <= count <= rounds
        or (used % STEPS and used < total and cursor.replay != rounds)
    ):
        raise ValueError("invalid supervised cursor")
    texts, events = rehearsals(target, total)
    if count < rounds:
        phase, index = events[count]
        return Work("event", phase, index, event_depth(phase, index), bucket(phase, index))
    if cursor.replay < rounds:
        index = texts[cursor.replay]
        return Work("replay", 5, index, work(index)[2], 1024)
    if used == total:
        return None
    return Work("instruction", 5, used, event_depth(5, used), schedule["units"][used][1])
