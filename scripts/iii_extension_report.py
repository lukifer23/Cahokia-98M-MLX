"""Report a checked, durable prefix of the elementary extension without loading a model."""

import argparse
from collections import Counter
from datetime import datetime
from itertools import islice
import json
from math import isclose, isfinite
from statistics import fmean, median

from cahokia.iii.accounting import budget, entries
from cahokia.iii.artifacts import SHA, check, read_json, sign
from cahokia.iii.config import fingerprint
from cahokia.iii.manager import receipts
from cahokia.iii.protocol import verify_scope, validate
from cahokia.iii.schedule import Cursor, depth as scheduled_depth, rate_fraction
from cahokia.iii.snapshots import GENERATION
from scripts.confluence_analysis import concentration, interruption
from scripts.confluence_next import elementary, recipe
from scripts.iii_confluence_report import health_sample
from scripts.retention import (
    book,
    curriculum,
    custody as c,
    development as dev,
    extension as ext,
    progress,
    report,
    result,
)
from scripts.retention.extension import START, END, TAIL

NAME = "iii-extension-training"
WINDOW = "9b8c33af3b0fe1be6763bd97978c8e36fb9afd68ab79aef68972d3df67973cc5"
REVISION = "add5cad92ab26a605c548daa92d916fbb2bb8220"
UTC_START = 1797469936
FIGURES = report.FIGURES
STRIDE = elementary.BLOCK
# Only protocol member names on the fixed health subset may leave the private record.
DIRECT_MEMBERS = frozenset(
    "copy/0 binding/0 binding/1 binding/2 binding/revision action/get0 action/get1 "
    "conditional/0 conditional/1 conditional/2 conditional/3 records/base records/edit "
    "time/before time/equal time/after time/missing integrated/missing".split()
)


def select(row, *keys):
    return {k: row[k] for k in keys}


def reference():
    h = ext.handoff()
    prior = check(dev.publication(result.NAME), h["decision_record"])
    s = prior["future"]["summary"]
    if (
        s["source"]["checkpoint"] != h["endpoint"]
        or fingerprint(s) != h["prepared"]["identity"]
        or s["update"] != END
        or s["first"] != h["next"]
    ):
        raise ValueError("different preparation record")
    return h, s


def publications(folder, through, parent):
    """Read only small immutable publication records. No access to the live rotating tensors."""
    prev = START
    out = []
    for path in sorted((folder / "publications").glob("*.json")):
        if not GENERATION.fullmatch(path.stem):
            raise ValueError("invalid generation name")
        update = int(path.stem[1:13])
        if update > through:
            break
        r = check(read_json(path))
        if r["generation"] != path.stem or not prev < update <= END or r["parent"] != parent:
            raise ValueError("broken extension publication chain")
        out.append(
            dict(
                update=update,
                **select(r, "identity", "parent", "state", "chain", "ledger", "seconds"),
            )
        )
        prev, parent = update, r["state"]
    if prev != through or not out:
        raise ValueError("select a verified checkpoint boundary")
    return out


def jobs(folder, ledger, last, through, h, s, prepared):
    window = check(read_json(folder / "window.json"), WINDOW)
    if (
        folder.resolve() != folder
        or any((folder / d).is_symlink() for d in ("steps", "periodic", "publications"))
        or window != ext.authority(UTC_START, REVISION, c.sources())
        or budget([r for r in ledger if r["id"] <= TAIL])["digest"] != h["ledger"]
    ):
        raise ValueError("different admission or historical ledger")
    plans = {}
    attempts = []
    prior = {}
    for row in ledger:
        i = row["id"]
        if not TAIL < i <= last:
            continue
        p = ext.ticket(i)
        b = p["boundary"]
        if (
            p["window"] != WINDOW
            or p["revision"] != REVISION
            or p["deadline"] != window["deadline"]
            or p["run"] != h["lineage"]
            or p["origin"] != h["endpoint"]
            or p["job"] != "train"
            or p["phase"] != row["phase"]
            or p["phase"] != "iii-train"
            or p["prior"] != prior
            or p["budget"] != budget(interruption.before(ledger, row, p["recovery"]))
            or p["material"] != h["prepared"]["identity"]
            or p["start"] != b["applied"]
            or p["end"] != ext.horizon("train", b, s["slices"])
            or p["schedule"] != fingerprint(prepared["work"][p["start"] - START : p["end"] - START])
        ):
            raise ValueError("different admission, ledger or work slice")
        ext.account(
            [v for v in interruption.before(ledger, row, p["recovery"]) if v["id"] > TAIL],
            window,
            datetime.fromisoformat(row["start_utc"]).timestamp(),
            p["seconds"],
            p["reserve"],
        )
        plans[i] = p
        a = dict(
            ledger=i,
            decision=p["identity"],
            source=b["checkpoint"],
            durable=b["durable"],
            replay=len(b["tail"]),
            schedule=p["schedule"],
            start_utc=row["start_utc"],
            **select(p, "start", "end", "seconds", "reserve", "storage"),
        )
        restored = folder / "restored" / f"{i}.json"
        if restored.exists():
            proof = check(read_json(restored))
            if (
                proof["ledger"] != i
                or proof["decision"] != p["identity"]
                or proof["run"] != p["run"]
                or proof["checkpoint"] != b["checkpoint"]
                or proof["tensors"] != b["tensors"]
                or proof["proof"] != b["next"]
            ):
                raise ValueError("missing matching next-work proof")
            a.update(restored=proof["identity"], next=proof["proof"])
        if row["outcome"] == "completed":
            obj = ext.evidence(i, p)
            r = obj["data"]
            if r["applied"] <= through:
                a.update(
                    closure=dict(
                        outcome=row["outcome"],
                        charged=row["seconds"],
                        finished=row["finish_utc"],
                        receipt=obj["identity"],
                        device=r["device"],
                        peak=r["memory"]["peak"],
                        last=select(
                            obj["resources"],
                            "thermal_warning",
                            "swap_used_mib",
                            "memory_free_percent",
                            "on_ac",
                            "free_disk_gib",
                        ),
                        **select(
                            r, "applied", "chain", "checkpoint", "reason", "saves", "replayed"
                        ),
                    )
                )
        elif row["outcome"] == "failed":
            obj = check(read_json(folder / "failed" / f"{i}.json"))
            if obj["ledger"] != i or obj["decision"] != p["identity"]:
                raise ValueError("unmatched failure")
        elif row["outcome"] == "interrupted":
            obj = ext.ticket(i + 1)["recovery"]
            if obj != interruption.witness(folder, obj["open_row"], p):
                raise ValueError("unmatched recovery")
        elif i != last or row["finish_utc"]:
            raise ValueError("missing predecessor charge")
        if row["outcome"]:
            prior[str(i)] = obj["identity"]
            if row["outcome"] != "completed":
                a.update(
                    closure=dict(
                        outcome=row["outcome"],
                        charged=row["seconds"],
                        finished=row["finish_utc"],
                        receipt=obj["identity"],
                    )
                )
        attempts.append(a)
    if not attempts or attempts[-1]["ledger"] != last:
        raise ValueError("missing training ticket")
    return plans, attempts


def routing(roots):
    """Summarize the unrestricted first-token decision, excluding supplied markers."""
    groups = {"binding": [], "other_direct": [], "required": []}
    for g in roots:
        for r in g["rows"]:
            if r["condition"] == "autonomous":
                direct = "binding" if g["family"] == "binding" else "other_direct"
                groups["required" if r["required"] else direct].append(r)
    return {
        key: dict(
            n=len(rows),
            calls=sum(int(r["called"]) for r in rows),
            probability=fmean(r["marker"] for r in rows),
            margin=fmean(r["margin"] for r in rows),
        )
        for key, rows in groups.items()
    }


def check_routing(groups, sizes, calls):
    names = ("binding", "other_direct", "required")
    if set(groups) != set(names):
        raise ValueError("incomplete routing groups")
    for key, n, count in zip(names, sizes, calls, strict=True):
        v = groups[key]
        if (
            v["n"] != n
            or v["calls"] != count
            or not 0 <= count <= n
            or not 0 <= v["probability"] <= 1
            or not isfinite(v["margin"])
            or count == 0
            and v["margin"] > 0
            or count == n
            and v["margin"] < 0
        ):
            raise ValueError("inconsistent first-token decision")


def sample(r):
    v = health_sample(r, r)
    direct = [
        (root["family"] + "/" + row["member"], row["called"])
        for root in r["roots"]
        for row in root["rows"]
        if row["condition"] == "autonomous" and not row["required"]
    ]
    if len(direct) != 18 or {name for name, _ in direct} != DIRECT_MEMBERS:
        raise ValueError("different health controls")
    return dict(
        update=v["update"],
        clean=v["counts"]["clean"],
        false=v["counts"]["false"],
        false_cases=sorted(name for name, called in direct if called),
        routing=routing(r["roots"]),
        calls=v["counts"]["called"],
        supported=v["counts"]["supported"],
        joint=v["counts"]["joint"],
        exact=v["verified"]["exact"],
        pooled=v["language"]["pooled"]["bpb"],
        python=v["language"]["python"]["bpb"],
        clock=progress.temporal(r["roots"]),
        records=select(
            progress.record_activity(r["roots"]), "both", "changed", "other", "newest_twice"
        ),
    )


def check_step(cfg, row, cursor, offset, job, s, prepared, folder, elapsed):
    stream, index, depth = cursor.next(cfg)
    if (
        row["update"] != START + offset + 1
        or row["update"] > job["end"]
        or row["decision"] != job["identity"]
        or row["stream"] != stream
        or row["depth"] != depth
        or row["lr_fraction"] != rate_fraction(cfg, cursor, s["targets"], opening=16)
        or row["work"] != prepared["work"][offset]
        or not isfinite(row["loss"])
        or not 0 < row["gradient_norm"] < float("inf")
        or row["clip_multiplier"] != min(1.0, cfg.training.clip_norm / row["gradient_norm"])
        or ("movement" in row) != (stream == "event" and cursor.event_steps % 32 == 0)
        or bool(row["health"]) != (elapsed >= cfg.training.validation_seconds)
        or not 0 < row["synchronized_seconds"] <= row["active_seconds"] < float("inf")
    ):
        raise ValueError("wrong applied application or validation clock")
    if stream == "event":
        j = index - (s["start"]["event_steps"] - s["start"]["start_event"])
        if j < 0 or fingerprint(row["exposure"]) != prepared["events"][j]:
            raise ValueError("changed event labels")
    elif row["exposure"] != dict(natural=4096):
        raise ValueError("different natural target count")
    timed = None
    if row["health"]:
        u, i = row["update"] - 1, row["ledger"]
        obj = check(read_json(folder / "periodic" / f"{i}-{u}.json"), row["health"])
        v = obj["review"]
        ctx = dict(ledger=i, update=u, decision=row["decision"], chain=row["previous"])
        if any(obj[k] != z for k, z in ctx.items()) or v["binding"] != dict(ctx, run=job["run"]):
            raise ValueError("out-of-place health assessment")
        validate(v)
        verify_scope(v, job["evaluation"]["health"])
        timed = dict(receipt=obj["identity"], review=v["identity"], **sample(v))
        elapsed = 0
    return cursor.applied(cfg), elapsed + row["active_seconds"], timed


def collect(through):
    h, s = reference()
    folder = ext.folder()
    if not START + STRIDE <= through <= END:
        raise ValueError("choose a durable prefix with at least 400 applications")
    prepared = book.evidence(444)
    if (
        prepared["identity"] != h["prepared"]["evidence"]
        or prepared["data"]["summary"] != s
        or h["opening"] != 16
        or any(fingerprint(prepared["data"][k]) != s[k] for k in ("events", "work"))
    ):
        raise ValueError("changed prepared material")
    material = prepared["data"]
    pubs = publications(folder, through, h["endpoint"])
    plans, attempts = jobs(folder, entries(), pubs[-1]["ledger"], through, h, s, material)
    cfg = recipe.config()
    cursor = Cursor(**s["start"]).validate(cfg)
    chain = h["chain"]
    elapsed = s["validation_seconds"]
    rows, health = [], []
    for a in attempts:
        i = a["ledger"]
        p = plans[i]
        before = p["boundary"]
        earlier = [pub for pub in pubs if pub["ledger"] < i]
        prior = earlier[-1] if earlier else dict(update=START, state=h["endpoint"])
        if (
            a["start"] != START + len(rows)
            or before["continuity"] != chain
            or a["source"] != prior["state"]
            or a["durable"] != prior["update"]
            or [r["identity"] for r in rows[a["durable"] - START :]] != before["tail"]
        ):
            raise ValueError("wrong restoration or journal tail")
        path = folder / "steps" / f"{i}.jsonl"
        if path.is_symlink():
            raise ValueError("redirected steps")
        if (
            not path.exists()
            and "restored" not in a
            and "closure" in a
            and a["closure"]["outcome"] != "completed"
        ):
            continue
        for r in islice(receipts(path, incomplete=True), through - START - len(rows)):
            if "restored" not in a or r["ledger"] != i or r["previous"] != chain:
                raise ValueError("different journal predecessor")
            cursor, elapsed, review = check_step(
                cfg, r, cursor, len(rows), p, s, material, folder, elapsed
            )
            if review:
                health.append(review)
            chain = r["identity"]
            rows.append(r)
        if a.get("closure", {}).get("outcome") == "completed":
            closed = a["closure"]
            if (
                closed["applied"] != START + len(rows)
                or closed["chain"] != chain
                or closed["replayed"] != len(before["tail"])
                or closed["checkpoint"]
                != next(pub["state"] for pub in pubs if pub["update"] == closed["applied"])
            ):
                raise ValueError("unaccounted application")
    if len(rows) != through - START or any(
        rows[r["update"] - START - 1]["identity"] != r["chain"] for r in pubs
    ):
        raise ValueError("incomplete durable prefix")
    return summarize(
        h,
        s,
        attempts,
        pubs,
        rows,
        cursor,
        elapsed,
        health,
        plans[pubs[-1]["ledger"]]["control_rate"],
    )


def breakdown(rows):
    work = {}
    for stream in ("text", "event"):
        for depth in (1, 2, 3):
            batch = [r for r in rows if r["stream"] == stream and r["depth"] == depth]
            warm = [r["synchronized_seconds"] for r in batch if not r["cold"]]
            work[f"{stream}/{depth}"] = dict(
                n=len(batch),
                warm=len(warm),
                ms=1000 * median(warm) if warm else None,
                cold_seconds=sum(r["synchronized_seconds"] for r in batch if r["cold"]),
                loss=fmean(r["loss"] for r in batch),
                clipped=sum(r["clip_multiplier"] < 1 for r in batch),
                median_norm=median(r["gradient_norm"] for r in batch),
            )
    return work


def blocks(rows, control):
    """The first guard block includes 136 prior updates. Report its timing separately."""
    carry = (START - elementary.BASE) % STRIDE
    previous = book.evidence(436)["data"]
    n = previous["applied"] - book.ticket(436)["start"]
    initial = list(islice(receipts(c.folder() / "steps" / "436.jsonl"), n - carry, n))
    if len(initial) != carry or initial[-1]["identity"] != rows[0]["previous"]:
        raise ValueError("changed inherited speed reference")
    records = initial + rows
    out = []
    for j in range(0, len(records) - STRIDE + 1, STRIDE):
        group = records[j : j + STRIDE]
        b = elementary.block(group, control)
        fresh = group[carry:] if not j else group
        fields = {}
        for stream in ("text", "event"):
            batch = [r for r in fresh if r["stream"] == stream]
            fields[stream] = dict(
                n=len(batch),
                loss=fmean(r["loss"] for r in batch),
                norm=median(r["gradient_norm"] for r in batch),
                clipped=sum(r["clip_multiplier"] < 1 for r in batch),
            )
        out.append(
            dict(
                **select(b, "start", "end", "rate", "slow", "diagnostic", "synchronized_seconds"),
                **fields,
            )
        )
    return out


def summarize(h, s, attempts, pubs, rows, cursor, elapsed, health, control):
    counts = Counter()
    movement = []
    event_ids = []
    natural = []
    for row in rows:
        counts.update(row["exposure"])
        if row["stream"] == "text":
            natural.append(row["work"])
        else:
            event_ids.append(fingerprint(row["exposure"]))
        if "movement" in row:
            movement.append(row["movement"])
    ratios = {}
    for key in movement[0]:
        values = [m[key][0] / m[key][1] for m in movement]
        if any(not isfinite(v) or v < 0 for v in values):
            raise ValueError("invalid parameter change")
        ratios[key] = dict(
            median=median(values), nonzero=sum(v > 0 for v in values), maximum=max(values)
        )
    sample_stats = progress.streams(rows)
    sync = sum(v["times"]["synchronized_seconds"] for v in sample_stats.values())
    charged = (
        sum(v["closure"]["charged"] for v in attempts)
        if all("closure" in v for v in attempts)
        else None
    )
    last = pubs[-1]
    return sign(
        c.wire(
            dict(
                version=NAME,
                window=WINDOW,
                revision=REVISION,
                handoff=h["identity"],
                start=UTC_START,
                deadline=UTC_START + ext.ELAPSED,
                active_limit=ext.ACTIVE,
                lineage=h["lineage"],
                origin=h["endpoint"],
                material=h["prepared"]["identity"],
                update=last["update"],
                checkpoint=last["state"],
                chain=last["chain"],
                work=fingerprint([r["work"] for r in rows]),
                natural=fingerprint(natural),
                events=fingerprint(event_ids),
                counts=dict(counts),
                cursor=vars(cursor),
                targets=cursor.text_steps * 4096,
                validation_seconds=elapsed,
                attempts=attempts,
                publications=pubs,
                health=health,
                streams=sample_stats,
                rank=concentration.summarize({"extension": rows})["extension"],
                depths=breakdown(rows),
                movement=dict(samples=len(movement), relative=ratios),
                synchronized_seconds=sync,
                synchronized_rate=counts["natural"] / sync,
                charged=charged,
                charged_rate=counts["natural"] / charged if charged else None,
                control_rate=control,
                blocks=blocks(rows, control),
            )
        )
    )


def check_history(x, h, s):
    seq = x["publications"]
    prior, prev = START, h["endpoint"]
    anchors = {START: prev}
    for p in seq:
        if (
            p["parent"] != prev
            or not prior < p["update"] <= x["update"]
            or not 0 < p["seconds"] < float("inf")
            or not all(SHA.fullmatch(p[k]) for k in ("identity", "state", "chain"))
        ):
            raise ValueError("inconsistent publication")
        prior, prev = p["update"], p["state"]
        anchors[prior] = prev
    if (
        not seq
        or seq[0]["update"] != START + 1
        or prior != x["update"]
        or prev != x["checkpoint"]
        or seq[-1]["chain"] != x["chain"]
    ):
        raise ValueError("uncovered report")
    attempts = x["attempts"]
    through = x["update"]
    if not attempts or attempts[0]["start"] != START or attempts[0]["source"] != h["endpoint"]:
        raise ValueError("different initial state")
    charge = 0
    last = TAIL + len(attempts)
    spec = ext.JOBS["train"]
    for i, a in enumerate(attempts, TAIL + 1):
        start = a["start"]
        segment = next((b for b in s["slices"] if b["start"] <= start < b["end"]), None)
        policy = a["storage"]
        bound = datetime.fromisoformat(a["start_utc"]).timestamp()
        if (
            a["ledger"] != i
            or not SHA.fullmatch(a["decision"])
            or a["durable"] + a["replay"] != start
            or a["source"] != anchors.get(a["durable"])
            or not START <= start <= through
            or not 120 <= a["seconds"] <= spec.cap
            or a["reserve"] != spec.reserve
            or (segment is None and start != END)
            or (
                segment
                and (
                    a["end"] != segment["end"]
                    or (start == segment["start"] and a["schedule"] != segment["work"])
                )
            )
            or not policy["base"] == 41843545600 <= policy["reserved_ceiling"] <= ext.disk.MAXIMUM
            or policy["temporary"] != 2**31
            or policy["physical_floor"] != 15 * 2**30
            or not UTC_START <= bound < x["deadline"] - a["seconds"] - a["reserve"] - 60
            or charge + a["seconds"] + a["reserve"] > ext.ACTIVE
        ):
            raise ValueError("inconsistent training authority")
        after = attempts[i - TAIL]["start"] if i < last else through
        if (
            not start <= after <= a["end"]
            or (after > start and ("restored" not in a or not SHA.fullmatch(a["restored"])))
            or (a["durable"] == START and "next" in a and a["next"] != h["next"])
        ):
            raise ValueError("inconsistent application boundary")
        end = a.get("closure")
        if end is None:
            if i != last or through == END:
                raise ValueError("missing closed training charge")
            charge = None
            continue
        if (
            end["outcome"] not in ("completed", "failed", "interrupted")
            or not SHA.fullmatch(end["receipt"])
            or not 0 <= end["charged"] < float("inf")
            or not bound <= datetime.fromisoformat(end["finished"]).timestamp() <= x["deadline"]
        ):
            raise ValueError("inconsistent ledger settlement")
        if end["outcome"] == "completed" and (
            end["charged"] > a["seconds"]
            or end["applied"] != after
            or end["checkpoint"] != anchors.get(after)
            or end["replayed"] != a["replay"]
            or end["peak"] > 11 * 2**30
            or end["chain"] != next(p["chain"] for p in seq if p["update"] == after)
        ):
            raise ValueError("inconsistent closure")
        charge += end["charged"]
    if (
        seq[-1]["ledger"] != last
        or any(not TAIL < p["ledger"] <= last for p in seq)
        or x["charged"] != charge
        or x["charged_rate"] != (x["counts"]["natural"] / charge if charge else None)
    ):
        raise ValueError("different charged performance")


def check_delivery(x, h, s):
    cfg = recipe.config()
    n = x["update"] - START
    src = Cursor(**h["cursor"]).validate(cfg)
    v = x["counts"]
    events = (n + src.local) // 10 - src.local // 10
    text = n - events
    cursor = Cursor(
        **dict(h["cursor"], text_steps=src.text_steps + text, event_steps=src.event_steps + events)
    )
    if (
        vars(cursor) != x["cursor"]
        or x["targets"] != 4096 * cursor.text_steps
        or v["natural"] != 4096 * text
        or v["rows"] != 16 * events
        or v["routing"] + v["returns"] - v["calls"] != v["rows"]
        or sum(v.get(f"length/{k}", 0) for k in range(1, 7)) != v["returns"]
        or any(
            type(q) is not int or not 0 <= q <= s["counts"].get(k, 0)
            for k, q in v.items()
            if k != "natural"
        )
    ):
        raise ValueError("different supervision or update count")
    streams = Counter()
    families = Counter()
    for st, offset, length in (
        ("text", src.text_steps - src.start_text, text),
        ("event", src.event_steps - src.start_event, events),
    ):
        for i in range(offset, offset + length):
            d = scheduled_depth(cfg, 1, st, i)
            streams[f"{st}/{d}"] += 1
            if st == "event":
                for family, _ in curriculum.placements(i):
                    families[f"depth/{d}/{family}"] += 4
        item = x["streams"][st]
        concentration.verify_stream(st, x["rank"][st], item, loss=item["mean_loss"])
        sub = [x["depths"][f"{st}/{d}"] for d in (1, 2, 3)]
        fields = ("natural",) if st == "text" else ("assistant", "routing", "places", "fields")
        if (
            item["n"] != length
            or any(item["labels"][k] != v[k] for k in fields)
            or any(
                a["n"] != streams[f"{st}/{d}"]
                or a["n"] != item["depths"][str(d)]
                or not 0 <= a["clipped"] <= a["n"]
                or not 0 <= a["warm"] <= a["n"]
                for d, a in enumerate(sub, 1)
            )
            or item["clipped"] != sum(a["clipped"] for a in sub)
            or not isclose(sum(a["loss"] * a["n"] for a in sub), item["mean_loss"] * length)
            or not isclose(sum(item["objective"].values()), item["mean_loss"], rel_tol=2e-6)
            or not isclose(
                sum(r["mean_squared_share"] for r in item["components"].values()), 1, rel_tol=2e-5
            )
            or not 0 < item["times"]["synchronized_seconds"] <= item["times"]["active_seconds"]
        ):
            raise ValueError("different optimization evidence")
    if Counter({k: q for k, q in v.items() if k.startswith("depth/")}) != families or x["movement"][
        "samples"
    ] != sum(j % 32 == 0 for j in range(src.event_steps, cursor.event_steps)):
        raise ValueError("different rehearsal or movement schedule")
    if x["update"] == END and (
        x["cursor"] != s["end"]
        or streams != s["streams"]
        or v != dict(s["counts"], natural=s["added_targets"])
        or select(x, "natural", "work", "events") != select(s, "natural", "work", "events")
        or not cursor.in_band(cfg, s["targets"])
    ):
        raise ValueError("different executed extension")


def verify(record):
    x = check(record)
    h, s = reference()
    n = x["update"] - START
    if (
        x["version"] != NAME
        or x["window"] != WINDOW
        or x["revision"] != REVISION
        or x["handoff"] != h["identity"]
        or x["lineage"] != h["lineage"]
        or x["origin"] != h["endpoint"]
        or x["material"] != h["prepared"]["identity"]
        or x["start"] != UTC_START
        or x["deadline"] != UTC_START + ext.ELAPSED
        or x["active_limit"] != ext.ACTIVE
        or not STRIDE <= n <= s["steps"]
        or not all(SHA.fullmatch(x[k]) for k in ("work", "events", "natural"))
    ):
        raise ValueError("wrong release or material")
    check_history(x, h, s)
    check_delivery(x, h, s)
    sync = sum(q["times"]["synchronized_seconds"] for q in x["streams"].values())
    carry = (START - elementary.BASE) % STRIDE
    if (
        x["synchronized_seconds"] != sync
        or x["synchronized_rate"] != x["counts"]["natural"] / sync
        or len(x["blocks"]) != (n + carry) // STRIDE
        or x["control_rate"] != 3330.123321855781
    ):
        raise ValueError("unmatched timing")
    for j, r in enumerate(x["blocks"]):
        first = START - carry + STRIDE * j
        if (
            r["start"] != first + 1
            or r["end"] != first + STRIDE
            or r["text"]["n"] + r["event"]["n"] != STRIDE - (carry if j == 0 else 0)
            or r["event"]["n"] != (STRIDE // 10 if j else (STRIDE - carry + 9) // 10)
            or not isclose(r["rate"], 360 * 4096 / r["synchronized_seconds"])
            or r["diagnostic"] != (r["rate"] <= 0.95 * x["control_rate"])
            or r["slow"] != (r["rate"] <= 0.90 * x["control_rate"])
        ):
            raise ValueError("inconsistent guard block")
    previous = START - 1
    for item in x["health"]:
        cases = item["false_cases"]
        if (
            cases != sorted(set(cases))
            or not DIRECT_MEMBERS.issuperset(cases)
            or len(cases) != item["false"]
            or ("integrated/missing" in cases) != bool(item["clock"]["integrated_missing_calls"])
            or ("time/missing" in cases and item["clock"]["missing"])
            or not previous < item["update"] < x["update"]
            or not 0 <= item["joint"] <= item["supported"] <= item["calls"] <= 23
            or not 0 <= item["clean"] <= 18 - item["false"] <= 18
            or not 0 <= item["exact"] <= 24
            or item["clock"]["n"] != 1
            or any(v not in (0, 1) for v in item["clock"].values())
            or item["clock"]["constant"] + item["clock"]["boundary"] > 1
            or item["clock"]["transition"] > item["clock"]["boundary"]
            or not SHA.fullmatch(item["review"])
        ):
            raise ValueError("invalid periodic sample")
        binding = sum(k.startswith("binding/") for k in cases)
        check_routing(item["routing"], (4, 14, 23), (binding, len(cases) - binding, item["calls"]))
        previous = item["update"]
    return x


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--through", type=int, help="read private published prefix through this checkpoint"
    )
    args = cli.parse_args()
    data = (
        collect(args.through) if args.through is not None else read_json(FIGURES / (NAME + ".json"))
    )
    print(json.dumps(verify(data), sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
