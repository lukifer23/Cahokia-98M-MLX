"""Whole-world reservation, checking, grouped shortcut measurement and compact event files."""

from collections import Counter, defaultdict
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import json
import re
import secrets
import struct
import zlib

from cahokia.compute.decimal import DecimalEngine
from cahokia.compute.program import INITIAL
from cahokia.iii.config import fingerprint
from cahokia.iii.events import decomposition, withheld

from .batch import Example, encode, supervision
from .campaign import home, session, read, put, file_hash, GIB
from .corpus import verify_corpus, directory, private_folder, commit
from .curate import verify
from .schedule import MAX_TEXT, phases, bucket, event_depth, families
from .tokenizer import load
from .worlds import Case, Clock, FAMILIES, Retry, draw_world, rng


VERSION = "iv-linked-1"
PANELS = {"calibrate": 128, "dev": 320, "blind": 400}
PACK = 256
KEYWORD = re.compile(
    r"\b(?:add|sum|plus|minus|difference|multiply|times|product|total|subtract|maximum|minimum|compare|calculate)\b",
    re.I,
)
FOLDS = 5


def location():
    return home() / "events"


def prompt_hash(text):
    return sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def restricted(case):
    vals = case.supplied or case.values
    if any(withheld(x) for x in vals):
        return True
    if case.answer != "unknown" and withheld(int(case.answer)):
        return True
    if not case.tape:
        return False
    bank = list(vals) + [None] * (32 - len(vals)) + list(INITIAL)
    for j, (o, lhs, rhs) in enumerate(case.tape):
        a, b = bank[lhs], bank[rhs]
        if o != 1 and a != b and max(abs(a), abs(b)) <= 83 and decomposition(a, b) != "train":
            return True
        bank[32 + j] = (0, a, a + b, a - b, a * b, int(a > b) - int(a < b), min(a, b), max(a, b))[o]
    return False


def build_world(tokenizer, engine, split, root, family, phase, context, seen, metrics, *, long=0):
    for trial in range(160):
        try:
            cases = draw_world(split, root, family, phase, trial, long=long)
            if any(prompt_hash(c.text) in seen for c in cases):
                raise Retry("reserved")
            if split == "train" and any(restricted(c) for c in cases):
                raise Retry("historical")
            identities = {}
            for c in cases:
                key = (c.text, c.clock, c.supplied)
                if key in identities:
                    if identities[key] != c.answer:
                        raise ValueError("contradictory example")
                    raise Retry("duplicate_request")
                identities[key] = c.answer
            rows = [encode(c, tokenizer, engine, context) for c in cases]
            if len({c.opening for c in cases}) != 1:
                raise ValueError("unmatched opening")
            return cases, rows
        except Retry as exc:
            metrics[str(exc)] += 1
    raise RuntimeError(f"exhausted group replacement for {family} at {context}")


def unpack_case(obj):
    return Case(
        **dict(
            obj,
            values=tuple(obj["values"]),
            entities=tuple(obj["entities"]),
            clock=Clock(**obj["clock"]),
            tape=tuple(map(tuple, obj["tape"])),
            relation=tuple(obj["relation"]),
            supplied=tuple(obj["supplied"]),
        )
    )


def reserve(tokenizer, engine, tick):
    root = private_folder(location())
    seed = root / "salt.json"
    if not seed.exists():
        if any((root / f"{name}.json").exists() for name in PANELS):
            raise ValueError("missing panel seed")
        put(seed, dict(value=secrets.token_hex(24)))
    key = read(seed)["value"]
    from .practical import verify as validate_practical

    practical = read(home() / "practical.json")
    reserved = {prompt_hash(t) for t, _ in validate_practical(practical, tokenizer)}
    panels = {}
    for name, size in PANELS.items():
        path = root / (name + ".json")
        metrics = Counter()
        groups = []
        for i in range(size):
            tick()
            family = FAMILIES[i % len(FAMILIES)]
            cases, _ = build_world(
                tokenizer, engine, name, (key, i), family, 3, 512, reserved, metrics
            )
            groups.append([asdict(c) for c in cases])
            reserved.update(prompt_hash(c.text) for c in cases)
        data = dict(split=name, groups=groups, exclusions=metrics)
        if path.exists():
            if fingerprint(read(path)) != fingerprint(data):
                raise ValueError("panel definition changed")
        else:
            put(path, data)
        panels[name] = dict(roots=size, requests=4 * size, sha256=file_hash(path))
    return panels, reserved


class Audit:
    """Majority classifiers fit on four entire-world folds, scored on the fifth."""

    def __init__(self):
        self.features = defaultdict(Counter)
        self.tables = defaultdict(Counter)
        self.exposure = Counter()
        self.rejections = Counter()

    def accept(self, cases, rows, phase, index, j, depth):
        fold = int(fingerprint([phase, index, j])[:8], 16) % FOLDS
        for c, r in zip(cases, rows, strict=True):
            t = self.tables
            t["families"][c.family] += 1
            t["context"][bucket(phase, index)] += 1
            t["depth"][depth] += 1
            t["availability"][c.clock.availability] += 1
            t["prompt_bins"][str(r.request.decision // 32)] += 1
            count = len(c.values)
            route = int(c.required)
            if not r.supplied:
                keyword = int(bool(KEYWORD.search(c.text)))
                length = r.request.decision // 8
                availability = c.clock.availability
                last = "empty" if not count else str((c.values[-1] > 0) - (c.values[-1] < 0))
                meta = (c.opening, count, availability)
                for name, key in (
                    ("intercept", ""),
                    ("keyword", keyword),
                    ("literal_count", count),
                    ("length", length),
                    ("opening", c.opening),
                    ("availability", availability),
                    ("last_sign", last),
                    ("interactions", (*meta, length, last)),
                ):
                    self.features[name][(str(key), fold, route)] += 1
                t["calls_by_count"][f"{count}:{route}"] += 1
                t["calls_by_family"][f"{c.family}:{route}"] += 1
                t["calls_by_availability"][f"{availability}:{route}"] += 1
                t["keyword"][f"{keyword}:{route}"] += 1
                t["calls_by_directive"][c.opening.split("|")[1] + str(route)] += 1
            if c.required:
                n = len(c.tape)
                t["length"][n] += 1
                t["length_phase"][f"{n}:{phase}"] += 1
                t["length_depth"][f"{n}:{depth}"] += 1
                op, x, y = c.tape[0]
                t["initial_op"][op] += 1
                t["op_count"][f"{op}:{count}"] += 1
                if c.family == "temporal":
                    t["time_op"][op] += 1
                if n == 8:
                    t["eighth_op"][c.tape[7][0]] += 1
                if c.family == "reduction":
                    for name, key in (
                        ("opening", c.opening),
                        ("phase", phase),
                        ("depth", depth),
                        ("count", count),
                        ("intercept", ""),
                    ):
                        self.features["length_" + name][(str(key), fold, n)] += 1
                if c.changed:
                    t["updated_last_operand"][str(int(count - 1 in (x, y)))] += 1
                    t["updated_side"][str(int(x == y))] += 1
            if c.wording in ("original", "current"):
                t["retrieval"][c.wording] += 1

    def merge(self, report):
        self.exposure.update(report["exposure"])
        self.rejections.update(report["rejections"])
        for name, t in report["tables"].items():
            self.tables[name].update(t)
        for name, rows in report["features"].items():
            for k, f, v, n in rows:
                self.features[name][(k, f, v)] += n

    def report(self):
        return dict(
            exposure=self.exposure,
            rejections=self.rejections,
            tables={
                name: {str(k): v for k, v in counts.items()} for name, counts in self.tables.items()
            },
            features={
                name: [[k, f, v, n] for (k, f, v), n in t.items()]
                for name, t in self.features.items()
            },
        )

    def summary(self):
        out = self.report()
        del out["features"]
        out["cross_validation"] = {}
        for name, t in self.features.items():
            total = Counter()
            bykey = defaultdict(Counter)
            byfold = defaultdict(Counter)
            for (k, f, v), n in t.items():
                total[v] += n
                bykey[k][v] += n
                byfold[f][v] += n
            labels = sorted(total)
            correct = 0
            for (k, f, v), n in t.items():

                def key(label):
                    return (
                        bykey[k][label] - t[k, f, label],
                        total[label] - byfold[f][label],
                        -label,
                    )

                if v == max(labels, key=key):
                    correct += n
            out["cross_validation"][name] = dict(correct=correct, denominator=sum(total.values()))
        return out


def make_batch(t, engine, phase, index, deny, audit):
    depth = event_depth(phase, index)
    limit = bucket(phase, index)
    batch = []
    for j, family in enumerate(families(phase, index)):
        key = (phase, index, j)
        extra = {128: 0, 256: 4, 512: 13, 1024: 24}[limit]
        if extra and j != index % 4:
            extra = rng("extra", key).randrange(extra + 1)
        cases, rows = build_world(
            t, engine, "train", key, family, phase, limit, deny, audit.rejections, long=extra
        )
        audit.accept(cases, rows, phase, index, j, depth)
        batch.extend(rows)
    # Audit the realized mask and all denominators, not a count inferred from generator intent.
    data, counts = supervision(batch, limit, depth=depth)
    if (
        int((data["positions"] > 0).sum()) != counts["answer"]
        or int((data["halt"] == 1).sum()) + counts["eighth"] != counts["calls"]
    ):
        raise ValueError("mask exposure mismatch")
    audit.exposure.update(counts)
    return batch


def write_pack(path, t, engine, phase, start, stop, reserved, tick, *, make=make_batch):
    tmp = path.with_suffix(".tmp")
    if tmp.is_symlink():
        raise ValueError("redirected pack")
    audit = Audit()
    offsets = []
    with tmp.open("wb") as f:
        f.write(bytes(8 * (stop - start + 1)))
        for i in range(start, stop):
            tick()
            rows = make(t, engine, phase, i, reserved, audit)
            body = json.dumps([r.record() for r in rows], separators=(",", ":")).encode()
            compressed = zlib.compress(body, 1)
            if tuple(rows) != restore(compressed):
                raise ValueError("event serialization drift")
            offsets.append(f.tell())
            f.write(compressed)
        offsets.append(f.tell())
        f.seek(0)
        f.write(struct.pack("<" + "Q" * len(offsets), *offsets))
    commit(tmp, path)
    return audit


def restore(compressed):
    return tuple(Example.restore(r) for r in json.loads(zlib.decompress(compressed)))


def stage(s):
    def tick():
        if s.tick():
            raise InterruptedError(s.pause)

    s.tick(growth=2 * GIB)
    corpus = verify_corpus(tick)
    t = load(directory() / "tokenizer.json")
    engine = DecimalEngine()
    root = private_folder(location())
    panels, deny = reserve(t, engine, tick)
    plan = dict(
        version=VERSION,
        corpus=corpus["identity"],
        panels=panels,
        practical=file_hash(home() / "practical.json"),
        limit=MAX_TEXT,
        events=list(phases(MAX_TEXT)),
    )
    identity = fingerprint(plan)
    audit = Audit()
    files = {}
    for phase, n in enumerate(plan["events"]):
        for start in range(0, n, PACK):
            path = root / f"phase-{phase}-{start // PACK:04}.pack"
            receipt = path.with_suffix(".json")
            if receipt.exists():
                d = read(receipt)
                if d["plan"] != identity:
                    raise ValueError("material plan changed")
                verify(path, d["sha"], tick)
            else:
                block = write_pack(path, t, engine, phase, start, min(start + PACK, n), deny, tick)
                d = dict(plan=identity, sha=file_hash(path), audit=block.report())
                put(receipt, d)
            files[path.name] = d["sha"]
            audit.merge(d["audit"])
            s.show(
                state="preparing linked worlds",
                stage=phase,
                through=min(start + PACK, n),
                exposure=audit.exposure,
            )
            print(
                round(s.elapsed, 2),
                phase,
                min(start + PACK, n),
                audit.exposure["presentations"],
                flush=True,
            )
    report = audit.summary()
    if (
        set(report["tables"]["length"]) != set("12345678")
        or set(report["tables"]["initial_op"]) != set("1234567")
        or set(report["tables"]["time_op"]) != {"2", "3", "4", "6", "7"}
        or audit.exposure["presentations"] != sum(plan["events"]) * 16
    ):
        raise ValueError("incomplete event coverage")
    body = dict(plan, coverage=report, files=files)
    put(root / "manifest.json", dict(body, identity=fingerprint(body)))
    return verify_material(tick, corpus["identity"])


def verify_material(tick, corpus):
    root = location()
    meta = read(root / "manifest.json")
    identity = meta.pop("identity")
    if (
        meta["corpus"] != corpus
        or meta["practical"] != file_hash(home() / "practical.json")
        or meta["version"] != VERSION
        or fingerprint(meta) != identity
        or meta["events"] != list(phases(MAX_TEXT))
    ):
        raise ValueError("event identity")
    for n, digest in meta["files"].items():
        verify(root / n, digest, tick)
    for split, d in meta["panels"].items():
        verify(root / (split + ".json"), d["sha256"], tick)
    return dict(meta, identity=identity)


@lru_cache(4)
def page(path):
    return path.read_bytes()


def event_batch(phase, index):
    if not 0 <= phase < 5 or not 0 <= index < phases(MAX_TEXT)[phase]:
        raise ValueError("unprepared event index")
    return packed_batch(location() / f"phase-{phase}-{index // PACK:04}.pack", index % PACK)


def packed_batch(path, slot):
    raw = page(path)
    lo, hi = struct.unpack_from("<QQ", raw, slot * 8)
    if not 0 < lo < hi <= len(raw):
        raise ValueError("bad event offset")
    batch = restore(raw[lo:hi])
    if len(batch) != 16:
        raise ValueError("broken world group")
    return batch


if __name__ == "__main__":
    with session("material", reserve=26 * 3600, seconds=12 * 3600) as owner:
        stage(owner)
