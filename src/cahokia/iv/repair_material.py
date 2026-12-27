"""One prospective replacement of unconsumed event packs. Original packs stay immutable."""

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.config import CALL, TURN, fingerprint
from .batch import supervision
from .campaign import GIB, file_hash, home, put, read, session
from .corpus import private_folder, verify_corpus, directory
from .curate import verify
from .grounding import CONTRASTS, grounded
from .material import (
    Audit,
    PACK,
    event_batch,
    packed_batch,
    prompt_hash,
    verify_material,
    write_pack,
)
from .reframe import failures, transform
from .schedule import Cursor, MAX_TEXT, phases, families, bucket, event_depth
from .tokenizer import load
from .worlds import NAMES

VERSION = "iv-grounded-1"
BOUNDARY = Cursor(text=85165, events=15191)
REQUEST = "11fec25b49420fa0cc0f8f595675a13087658a3500e6c396817b8282eba7f6f3"
ORIGINAL = "bee756a7a5fc53f9b666aa1c6a77c976f89f77a9"
EVENTS = phases(MAX_TEXT)


def root():
    return home() / "grounded"


def seal(path, expected=None):
    obj = read(path)
    sig = obj.pop("identity")
    if fingerprint(obj) != sig or (expected is not None and sig != expected):
        raise ValueError("changed amendment input")
    return dict(obj, identity=sig)


def start(phase):
    if phase not in range(len(EVENTS)):
        raise ValueError("unexpected event phase")
    return max(0, min(EVENTS[phase], BOUNDARY.events - sum(EVENTS[:phase])))


def file(phase, index):
    return f"phase-{phase}-{index // PACK:04}.pack"


def event_rows(phase, index):
    if not 0 <= index < EVENTS[phase]:
        raise ValueError("invalid event index")
    if index < start(phase):
        # Supervised rehearsals of pre-boundary work must use the original records.
        return event_batch(phase, index)
    offset = max(start(phase), index // PACK * PACK)
    return packed_batch(root() / file(phase, index), index - offset)


def blocks():
    for phase, n in enumerate(EVENTS):
        for pack in range(start(phase) // PACK * PACK, n, PACK):
            first = max(start(phase), pack)
            stop = min(n, pack + PACK)
            if first < stop:
                yield phase, first, stop, file(phase, first)


def make(t, engine, phase, index, deny, audit):
    depth = event_depth(phase, index)
    limit = bucket(phase, index)
    before = event_batch(phase, index)
    groups = []
    for j, family in enumerate(families(phase, index)):
        quartet = before[4 * j : 4 * j + 4]
        if not all(r.family == family for r in quartet):
            raise ValueError("event family changed")
        groups.append(transform(t, engine, quartet, phase, index, j, limit, deny, audit))
    failures(t, engine, groups, phase, index, limit, audit)
    rows = []
    seen = {}
    for j, (cases, items) in enumerate(groups):
        audit.accept(cases, items, phase, index, j, depth)
        for c, row in zip(cases, items, strict=True):
            key = (row.request.tokens, row.request.clock, row.result if row.supplied else None)
            if seen.setdefault(key, (row.answer, row.program)) != (row.answer, row.program):
                raise ValueError("ambiguous training target")
            if row.program:
                op = row.program[0][0]
                if "the result " in c.text.casefold():
                    audit.tables["result_first"][op] += 1
                if c.wording == "shared-frame":
                    audit.tables["new_first"][op] += 1
        rows.extend(items)
    data, counts = grounded(rows, limit, depth=depth)
    previous, prior = supervision(before, limit, depth=depth)
    for key in ("route", "writes", "halt"):
        if not (data[key] == previous[key]).all():
            raise ValueError("changed routing or program length")
    if any(
        counts[k] != prior[k] for k in ("calls", "supplied", "action", "eighth", "presentations")
    ):
        raise ValueError("changed exposure")
    for i, r in enumerate(rows):
        end = r.request.decision
        labels = data["answer"][i]
        positions = data["positions"][i, : len(r.answer)]
        if (
            labels[len(r.answer) - 1] != TURN
            or positions[-1] + 1 != r.length
            or positions[0] != end + int(r.result is not None)
            or (data["x"][i] == CALL).sum() != int(r.result is not None)
            or not (data["x"][i, positions[1:]] == labels[: len(positions) - 1]).all()
            or (
                r.result is not None
                and r.result.status != "ok"
                and (
                    data["route"][i] != -1
                    or data["writes"][i].any()
                    or (data["place"][i] >= 0).any()
                )
            )
        ):
            raise ValueError("unshifted answer or masked return mismatch")
    audit.tables["original_labels"].update(prior)
    audit.exposure.update(counts)
    return rows


def spec(base):
    request = seal(home() / "repair-authority.json", REQUEST)
    if request["revision"] != ORIGINAL or Cursor(**request["cursor"]) != BOUNDARY:
        raise ValueError("wrong repair boundary")
    return dict(
        version=VERSION,
        request=REQUEST,
        base=base["identity"],
        corpus=base["corpus"],
        extra=file_hash(home() / "additional-practical.json"),
        first=BOUNDARY.events,
        events=sum(EVENTS) - BOUNDARY.events,
    )


def coverage(report):
    t = report["tables"]
    x = report["exposure"]
    baseline = t["original_labels"]
    if (
        set(t["length"]) != set("12345678")
        or set(t["time_op"]) != {"2", "3", "4", "6", "7"}
        or set(t["result_first"]) != set("1234567")
        or set(t["new_first"]) != set("1234567")
        or set(t["temporal_pairs"]) != {"irrelevant", "original"}
        or x["presentations"] != (sum(EVENTS) - BOUNDARY.events) * 16
        or x["invalid"] + x["unavailable"] != t["families"]["reading"] // 4
        or x["read_ok"] != x["calls"] + x["supplied"] - x["invalid"] - x["unavailable"]
        or any(x[k] <= 0 for k in ("named", "linked", "unchanged", "invalid", "unavailable"))
        or any(x.get("contrast_" + key, 0) <= 0 for key in CONTRASTS if key != "operands")
        or any(
            x[k] != baseline[k] for k in ("route", "supplied", "calls", "action", "halt", "eighth")
        )
    ):
        raise ValueError("incomplete grounded coverage")


def verified(base, tick):
    result = seal(root() / "manifest.json")
    expected = spec(base)
    if any(result[k] != v for k, v in expected.items()) or set(result["files"]) != {
        name for *_, name in blocks()
    }:
        raise ValueError("changed grounded course")
    coverage(result["coverage"])
    for n, h in result["files"].items():
        verify(root() / n, h, tick)
    return result


def stage(s):
    def tick():
        if s.tick():
            raise InterruptedError(s.pause)

    if s.dirty:
        raise ValueError("use a clean checkout for the replacement event material")
    s.tick(growth=2 * GIB)
    corpus = verify_corpus(tick)
    base = verify_material(tick, corpus["identity"])
    dest = private_folder(root())
    if (dest / "manifest.json").exists():
        return verified(base, tick)
    # Modified questions retain named training facts. Held splits use disjoint names.
    # Old unnamed questions are unchanged. No blind questions are opened here.
    if any(set(NAMES["train"]) & set(NAMES[k]) for k in ("dev", "calibrate", "blind")):
        raise ValueError("shared training and reserved identifiers")
    deny = {
        prompt_hash(c["text"])
        for path, key in (("practical", "examples"), ("additional-practical", "cases"))
        for c in read(home() / (path + ".json"))[key]
    }
    t = load(directory() / "tokenizer.json")
    engine = DecimalEngine()
    plan = dict(spec(base), builder=s.rev)
    identity = fingerprint(plan)
    audit = Audit()
    files = {}
    for phase, first, stop, name in blocks():
        path = dest / name
        receipt = path.with_suffix(".json")
        if receipt.exists():
            d = seal(receipt)
            if d["plan"] != identity:
                raise ValueError("unmatched material source")
            verify(path, d["sha"], tick)
        else:
            block = write_pack(path, t, engine, phase, first, stop, deny, tick, make=make)
            d = dict(plan=identity, sha=file_hash(path), audit=block.report())
            put(receipt, dict(d, identity=fingerprint(d)))
        files[name] = d["sha"]
        audit.merge(d["audit"])
        s.show(
            state="preparing grounded events",
            through=stop,
            stage=phase,
            applied=BOUNDARY.update,
            durable=BOUNDARY.update,
            exposure=audit.exposure,
        )
        print(s.id, round(s.elapsed, 1), phase, stop, audit.exposure["presentations"], flush=True)
    report = audit.summary()
    coverage(report)
    body = dict(plan, files=files, coverage=report)
    put(dest / "manifest.json", dict(body, identity=fingerprint(body)))
    return verified(base, tick)


if __name__ == "__main__":
    with session("grounded-material", reserve=34 * 3600, seconds=7200) as owner:
        manifest = stage(owner)
        owner.show(
            state="material verified",
            applied=BOUNDARY.update,
            durable=BOUNDARY.update,
            material=manifest["identity"],
        )
        print(manifest["identity"], manifest["coverage"]["exposure"])
