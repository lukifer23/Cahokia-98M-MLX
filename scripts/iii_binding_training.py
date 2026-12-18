"""Replay the operator-closed Binding prefix from its receipts, journal and verified successor."""

import argparse
from collections import Counter
from datetime import datetime
import json
from math import isclose, isfinite
from statistics import median

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import budget, entries, exclusive
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import SHA, check, read_json, sign
from cahokia.iii.config import fingerprint
from cahokia.iii.schedule import Cursor
from scripts import (
    iii_binding_qualification as qual,
    iii_binding_report as pause,
    iii_binding_status as snapshot,
)
from scripts import iii_extension_report as base
from scripts.binding import custody as c, release, storage
from scripts.binding.material import START, END
from scripts.confluence_analysis import concentration
from scripts.confluence_next import elementary, recipe
from scripts.retention import development, progress

NAME = "iii-binding-training"
BOUNDARIES = (49161,)
CHECKPOINT = "65e14774a1ab1053bb1b5f008d6b0cf15d283a39007796e0b8843d077535943f"
PREFIX = "047c36fda1107b3b9a4e3431dfab94d53641309f9856bb5f83967c1e4782ca96"
CLOSING_ROW = 453
TIMES = (
    "preparation_seconds",
    "forward_backward_seconds",
    "reduction_seconds",
    "optimizer_seconds",
    "synchronized_seconds",
    "active_seconds",
)


def idle_context():
    """Caller holds both locks. Reconcile the whole live head before cutting a prefix."""
    rows = entries()
    if any(a["finish_utc"] is None for a in rows):
        raise PermissionError("closed ledger required")
    w = release.read_window(pinned=False)
    if w["identity"] != pause.WINDOW or w["revision"] != pause.SOURCE:
        raise ValueError("wrong Binding authority")
    prefix = [r for r in rows if r["id"] <= CLOSING_ROW]
    if not prefix or prefix[-1]["id"] != CLOSING_ROW:
        raise ValueError("missing closed transition ticket")
    x = release.context(prefix, w)
    if (
        x.intent
        or x.trail.partial
        or x.trail.state["update"] != BOUNDARIES[0]
        or x.trail.state["ledger"] != CLOSING_ROW
        or x.trail.pending
        or x.parent.state["identity"] != pause.FORK
        or x.parent.run["identity"] != pause.LINEAGE
        or fingerprint(x.prepared["summary"]) != pause.MATERIAL
    ):
        raise ValueError("incomplete publication or altered fork")
    return rows, x


def attempt(row, plan, measured):
    i = row["id"]
    a = pause.attempt(plan, row)
    b = plan["boundary"]
    a.update(
        source_checkpoint=b["checkpoint"],
        tensors=b["tensors"],
        next=b["next"],
        continuity=b["continuity"],
        durable=b["durable"],
        schedule=plan["schedule"],
        reserve=plan["reserve"],
        storage=plan["storage"],
        start_utc=row["start_utc"],
        finish_utc=row["finish_utc"],
        after=measured["chain"],
    )
    if read_json(c.folder() / "tickets" / f"{i}.json")["decision"] != a["approval"]:
        raise ValueError("unbound decision")
    return a


def timing(rows):
    """Account for cold calls inside synchronization and preserve every end-to-end clock."""

    def summarize(group):
        return dict(n=len(group), **{k: sum(r[k] for r in group) for k in TIMES})

    out = {}
    for stream in ("text", "event"):
        for d in (1, 2, 3):
            sub = [r for r in rows if r["stream"] == stream and r["depth"] == d]
            out[f"{stream}/{d}"] = {
                name: summarize([r for r in sub if r["cold"] == cold])
                for name, cold in (("cold", True), ("warm", False))
            }
    return out


def movement(rows):
    samples = [r["movement"] for r in rows if "movement" in r]
    ratios = {}
    for k in samples[0]:
        values = [v[k][0] / v[k][1] for v in samples]
        if not all(isfinite(v) and v >= 0 for v in values):
            raise ValueError("nonfinite sampled displacement")
        ratios[k] = dict(
            median=median(values), maximum=max(values), nonzero=sum(v > 0 for v in values)
        )
    return dict(samples=len(samples), relative=ratios)


def compare_timing(rows, control):
    """Keep cold calls in the measured rate. Partition elapsed differences by paired work."""
    out = {}
    for left, right in zip(control, rows, strict=True):
        if any(left[k] != right[k] for k in ("stream", "depth", "update")):
            raise ValueError("unmatched speed sample")
        if right["stream"] == "text" and right["work"] != left["work"]:
            raise ValueError("different text inputs")
        group = "cold_either" if left["cold"] or right["cold"] else "warm_both"
        key = f"{right['stream']}/{group}"
        if key not in out:
            out[key] = {"n": 0, "control": Counter(), "candidate": Counter()}
        out[key]["n"] += 1
        for arm, record in (("control", left), ("candidate", right)):
            out[key][arm].update({k: record[k] for k in TIMES})
            out[key][arm]["cold"] += int(record["cold"])
    return out


def matched_warm(rows, control):
    """Estimate persistent differences using the same warm positions in each stream and depth."""
    out = {}
    for stream in ("text", "event"):
        for depth in (1, 2, 3):
            pairs = [
                (a, b)
                for a, b in zip(control, rows, strict=True)
                if b["stream"] == stream and b["depth"] == depth and not (a["cold"] or b["cold"])
            ]
            out[f"{stream}/{depth}"] = dict(
                n=len(pairs),
                times={
                    k: dict(
                        control=sum(a[k] for a, _ in pairs),
                        candidate=sum(b[k] for _, b in pairs),
                        median_delta=median(b[k] - a[k] for a, b in pairs),
                        slower=sum(b[k] > a[k] for a, b in pairs),
                    )
                    for k in TIMES
                },
            )
    return out


def health_clocks(folder, rows):
    """These clocks cover generation and language scoring inside the health checks."""
    observations = []
    for row in rows:
        if not row["health"]:
            continue
        i, u = row["ledger"], row["update"] - 1
        item = check(read_json(folder / "periodic" / f"{i}-{u}.json"), row["health"])
        v = check(item["review"])
        if (
            (item["ledger"], item["update"], item["chain"], item["decision"])
            != (i, u, row["previous"], row["decision"])
            or len(v["documents"]) != 14
            or len(v["roots"]) != 12
        ):
            raise ValueError("unmatched periodic observation")
        observations.append(
            dict(
                receipt=item["identity"],
                update=u,
                documents=sum(d["seconds"] for d in v["documents"]),
                decoding=sum(r["seconds"] for g in v["roots"] for r in g["rows"]),
            )
        )
    return observations


def boundary_kind(start, attempts):
    """Classify by the boundary inside a block, even if its final row belongs to a new job."""
    previous = start - 1
    end = previous + elementary.BLOCK
    ledgers = [a["ledger"] for a in attempts if a["start"] < end and a["applied"] > previous]
    if not ledgers:
        raise ValueError("missing contributing ticket")
    kind = "inherited" if previous < START else "crossing" if len(ledgers) > 1 else "within"
    return dict(kind=kind, ledgers=ledgers)


def performance_blocks(x, rows, control_rate, attempts):
    """Cross-check complete speed windows against both the journal and the last receipt."""
    blocks = base.blocks(list(rows), control_rate)
    size = elementary.BLOCK
    carry = (START - elementary.BASE) % size
    original = x.matched.trail.rows[-carry:]
    observed = original + rows
    receipt = release.evidence(attempts[-1]["ledger"])["data"]
    if len(original) != carry or original[-1]["identity"] != rows[0]["previous"]:
        raise ValueError("unmatched inherited interval")
    for j, b in enumerate(blocks):
        group = observed[j * size : (j + 1) * size]
        check_block = elementary.block(group, control_rate)
        if check_block != receipt["blocks"][j - len(blocks)] or any(
            b[k] != check_block[k] for k in ("start", "end", "rate", "diagnostic", "slow")
        ):
            raise ValueError("registered speed observation differs")
        b.update(
            **boundary_kind(b["start"], attempts),
            inherited=sum(r["update"] <= START for r in group),
            cold_text=sum(r["cold"] and r["stream"] == "text" for r in group),
            cold_event=sum(r["cold"] and r["stream"] == "event" for r in group),
            cold_seconds=check_block["cold_seconds"],
            warm_medians=check_block["warm_medians"],
        )

    def partial(batch):
        return dict(
            n=len(batch),
            synchronized_seconds=sum(r["synchronized_seconds"] for r in batch),
            cold_seconds=sum(r["synchronized_seconds"] for r in batch if r["cold"]),
            cold_text=sum(r["cold"] and r["stream"] == "text" for r in batch),
            cold_event=sum(r["cold"] and r["stream"] == "event" for r in batch),
        )

    return blocks, dict(
        carried=partial(original), remainder=partial(observed[len(blocks) * size :])
    )


def speed_diagnostics(rows, control, blocks):
    result = []
    for block in blocks:
        if not block["diagnostic"]:
            continue
        start = max(0, block["start"] - START - 1)
        stop = block["end"] - START
        result.append(
            dict(end=block["end"], strata=compare_timing(rows[start:stop], control[start:stop]))
        )
    return result


def collect_through(ledger, x, through):
    if through not in BOUNDARIES or x.trail.state["update"] < through:
        raise ValueError("select the operator-closed prefix")
    origin = qual.verify(development.publication(qual.NAME))
    cfg = recipe.config()
    s = x.prepared["summary"]
    cursor = Cursor(**s["start"])
    elapsed = s["validation_seconds"]
    rows = x.trail.rows[: through - START]
    pubs = base.publications(x.folder, through, pause.FORK)
    last = pubs[-1]
    prefix = [r for r in ledger if r["id"] <= last["ledger"]]
    by_id = {r["id"]: r for r in prefix}
    result = []
    for i, plan in sorted(x.history.attempts.items()):
        if i > last["ledger"]:
            break
        d = release.evidence(i, plan)["data"]
        result.append(attempt(by_id[i], plan, d))
    final = x.trail.state
    if final["identity"] != last["state"] or final["update"] != through:
        raise ValueError("changed closing checkpoint")
    chain, tensors, proof = final["chain"], final["tensors"], final["next"]
    if chain != last["chain"] or chain != rows[-1]["identity"] or result[-1]["applied"] != through:
        raise ValueError("incomplete closing proof")
    health = []
    counts = Counter()
    for j, r in enumerate(rows):
        cursor, elapsed, observation = base.check_step(
            cfg, r, cursor, j, x.history.attempts[r["ledger"]], s, x.prepared, x.folder, elapsed
        )
        if observation:
            health.append(observation)
        counts.update(r["exposure"])
    if proof["schedule"] != list(cursor.next(cfg)) or (
        through < END and proof["work"] != x.prepared["work"][len(rows)]
    ):
        raise ValueError("unverified next work")
    streams = progress.streams(rows)
    sync = sum(a["times"]["synchronized_seconds"] for a in streams.values())
    charged = sum(a["charged"] for a in result)
    control_rate = release.rate(x)
    blocks, edges = performance_blocks(x, rows, control_rate, result)
    observed = snapshot.verify(development.publication(snapshot.NAME))
    sampled = rows[observed["applied"] - START - 1]
    if (
        sampled["identity"] != observed["journal"]
        or sampled["ledger"] != observed["ledger"]
        or sampled["decision"] != observed["decision"]
        or max(v["update"] for v in pubs if v["update"] <= sampled["update"]) != observed["durable"]
    ):
        raise ValueError("in-flight observation disagrees with closed journal")
    ref = x.control.trail.rows[: len(rows)]
    actual = [r["work"] for r in rows]
    slices = [
        dict(
            start=v["start"],
            end=v["end"],
            work=fingerprint(actual[v["start"] - START : v["end"] - START]),
        )
        for v in s["slices"]
        if v["end"] <= through
    ]
    changed = [u for u in s["changed"] if u <= through]
    return sign(
        c.prior.wire(
            dict(
                version=NAME,
                window=pause.WINDOW,
                revision=pause.SOURCE,
                origin=pause.FORK,
                parent=c.PARENT,
                control=c.CONTROL,
                lineage=pause.LINEAGE,
                qualification=origin["identity"],
                observation=observed["identity"],
                material=pause.MATERIAL,
                protocol=c.protocol(),
                start=release.RECEIVED,
                deadline=release.DEADLINE,
                active_limit=release.ACTIVE,
                budget=budget(prefix),
                attempts=result,
                publications=pubs,
                update=through,
                disposition="operator-transition",
                fixed_endpoint_reached=False,
                checkpoint=last["state"],
                chain=chain,
                tensors=tensors,
                next=proof,
                cursor=vars(cursor),
                validation_seconds=elapsed,
                health=health,
                targets=cursor.text_steps * 4096,
                counts=dict(counts),
                slices=slices,
                changed=len(changed),
                changed_set=fingerprint(changed),
                work=fingerprint(actual),
                natural=fingerprint([r["work"] for r in rows if r["stream"] == "text"]),
                events=fingerprint(
                    [fingerprint(r["exposure"]) for r in rows if r["stream"] == "event"]
                ),
                streams=streams,
                depths=base.breakdown(rows),
                timing=timing(rows),
                rank=concentration.summarize({"binding": rows})["binding"],
                movement=movement(rows),
                charged=charged,
                charged_rate=counts["natural"] / charged,
                synchronized_seconds=sync,
                synchronized_rate=counts["natural"] / sync,
                control_rate=control_rate,
                blocks=blocks,
                edges=edges,
                diagnostics=speed_diagnostics(rows, ref, blocks),
                paired_timing=compare_timing(rows, ref),
                warm_pairs=matched_warm(rows, ref),
                health_clocks=dict(
                    control=health_clocks(x.control.folder, ref),
                    candidate=health_clocks(x.folder, rows),
                ),
            )
        )
    )


def collect(through):
    with exclusive(run_path() / "run.lock"), exclusive(artifact_home() / "compute.lock"):
        ledger, context = idle_context()
        report = collect_through(ledger, context, through)
        if entries() != ledger:
            raise RuntimeError("ledger changed")
        return report


def check_timing(x):
    for stream in ("text", "event"):
        s = x["streams"][stream]
        strata = []
        cold_time = 0.0
        for d in (1, 2, 3):
            k = f"{stream}/{d}"
            pair, depth = x["timing"][k], x["depths"][k]
            cold, warm = pair["cold"], pair["warm"]
            if (
                cold["n"] + warm["n"] != depth["n"]
                or warm["n"] != depth["warm"]
                or cold["synchronized_seconds"] != depth["cold_seconds"]
            ):
                raise ValueError("wrong depth timing")
            cold_time += cold["synchronized_seconds"]
            for v in (cold, warm):
                if (
                    not 0 <= v["synchronized_seconds"] <= v["active_seconds"]
                    or any(not isfinite(v[t]) or v[t] < 0 for t in TIMES)
                    or (v["n"] > 0) != (v["synchronized_seconds"] > 0)
                ):
                    raise ValueError("invalid stratum duration")
                strata.append(v)
        if (
            not isclose(cold_time, s["cold_seconds"])
            or sum(group["n"] for group in strata[::2]) != s["cold"]
            or any(not isclose(sum(v[k] for v in strata), s["times"][k]) for k in TIMES)
        ):
            raise ValueError("wrong stream duration")
    sync = sum(s["times"]["synchronized_seconds"] for s in x["streams"].values())
    if (
        x["synchronized_seconds"] != sync
        or x["synchronized_rate"] != x["counts"]["natural"] / sync
        or x["charged_rate"] != x["counts"]["natural"] / x["charged"]
    ):
        raise ValueError("wrong throughput")
    active = sum(s["times"]["active_seconds"] for s in x["streams"].values())
    saved = sum(v for a in x["attempts"] for _, v in a["saves"])
    if not 0 < sync <= active < active + saved <= x["charged"]:
        raise ValueError("invalid closing cost")


def check_tickets(x, prior, q, h):
    served = START
    previous = pause.FORK
    chain = h["chain"]
    seq = x["publications"]
    if seq[: len(q["publications"])] != q["publications"]:
        raise ValueError("changed qualification saves")
    costs = prior["attempts"][0]["charged"]
    finished = release.RECEIVED
    decisions = {prior["attempts"][0]["approval"]}
    for i, a in enumerate(x["attempts"], pause.PAUSE):
        job = "qualify" if served < release.COVER else "train"
        spec = release.JOBS[job]
        end = release.COVER if job == "qualify" else prior["material"]["slices"][0]["end"]
        begin = datetime.fromisoformat(a["start_utc"]).timestamp()
        finish = datetime.fromisoformat(a["finish_utc"]).timestamp()
        space = a["storage"]
        covered = [p for p in seq if p["ledger"] == i]
        anchors = {451: prior["attempts"][-1], 452: q["attempt"]}
        if i in anchors and any(a[k] != v for k, v in anchors[i].items()):
            raise ValueError("changed qualification charges")
        if (i == 451 and (a["tensors"] != h["tensors"] or a["next"] != h["next"])) or (
            i == 453
            and (
                a["tensors"] != q["tensors"]
                or a["next"] != q["next"]
                or a["budget"] != q["budget"]["digest"]
            )
        ):
            raise ValueError("changed first restore")
        if (
            a["ledger"] != i
            or a["job"] != job
            or a["source"] != pause.SOURCE
            or a["window"] != pause.WINDOW
            or a["approval"] in decisions
            or a["source_checkpoint"] != previous
            or a["continuity"] != chain
            or a["start"] != served
            or a["durable"] + a["rebuilt"] != served
            or a["end"] != end
            or not served < a["applied"] <= end
            or (a["applied"] == end) != (a["reason"] == "slice")
            or a["reason"] not in ("operator-pause", "bounded-stop", "slice")
            or not finished <= begin <= finish <= x["deadline"]
            or not 120 <= a["seconds"] <= spec.cap
            or a["reserve"] != spec.reserve
            or begin + a["seconds"] + a["reserve"] + 90 >= x["deadline"]
            or costs + a["seconds"] + a["reserve"] > release.ACTIVE
            or not 0 < a["charged"] <= a["seconds"]
            or not 0 < a["memory"]["peak"] <= 11 * 2**30
            or not a["resources"]["on_ac"]
            or a["resources"]["free_disk_gib"] < 17
            or not space["base"] == 41843545600 <= a["ceiling"] <= storage.MAXIMUM
            or space["reserved_ceiling"] != a["ceiling"]
            or space["temporary"] != 2**31
            or space["physical_floor"] != 15 * 2**30
            or min(space["production"], space["serialization"]) <= 0
            or any(
                not SHA.fullmatch(a[k])
                for k in ("receipt", "approval", "budget", "restore", "result", "schedule")
            )
            or not covered
            or covered[0]["update"] != served + 1
            or [u for u, _ in a["saves"]] != [v["update"] for v in covered]
        ):
            raise ValueError("invalid ticket, resources or charge")
        for p, (_, seconds) in zip(covered, a["saves"], strict=True):
            if (
                not served < p["update"] <= a["applied"]
                or p["parent"] != previous
                or not 0 < p["seconds"] <= seconds
                or any(not SHA.fullmatch(p[k]) for k in ("identity", "state", "chain"))
            ):
                raise ValueError("unverified save or chain")
            served, previous, chain = p["update"], p["state"], p["chain"]
        if (served, previous, chain) != (a["applied"], a["checkpoint"], a["after"]):
            raise ValueError("wrong closed boundary")
        costs += a["charged"]
        finished = finish
        decisions.add(a["approval"])
    if (
        len(x["attempts"]) < 3
        or x["attempts"][-1]["ledger"] != x["budget"]["tail"]
        or sum(len(a["saves"]) for a in x["attempts"]) != len(seq)
        or [v["update"] for v in seq] != sorted(set(v["update"] for v in seq))
        or (served, previous, chain) != (x["update"], x["checkpoint"], x["chain"])
        or x["charged"] != sum(a["charged"] for a in x["attempts"])
        or not isclose(
            x["budget"]["ledger_seconds"] - q["budget"]["ledger_seconds"],
            sum(a["charged"] for a in x["attempts"][2:]),
            abs_tol=1e-7,
            rel_tol=0,
        )
    ):
        raise ValueError("wrong total charge or checkpoint")


def check_monitoring(x):
    previous = START - 1
    for r in x["health"]:
        cases = r["false_cases"]
        if (
            not previous < r["update"] < x["update"]
            or cases != sorted(set(cases))
            or not base.DIRECT_MEMBERS.issuperset(cases)
            or r["false"] != len(cases)
            or not 0 <= r["clean"] <= 18 - len(cases) <= 18
            or not 0 <= r["joint"] <= r["supported"] <= r["calls"] <= 23
            or not 0 <= r["exact"] <= 24
            or r["clock"]["n"] != 1
            or any(v not in (0, 1) for v in r["clock"].values())
            or r["clock"]["transition"] > r["clock"]["boundary"]
            or any(not SHA.fullmatch(r[k]) for k in ("review", "receipt"))
            or any(not isfinite(r[k]) or r[k] <= 0 for k in ("pooled", "python"))
        ):
            raise ValueError("invalid health measurement")
        n = sum(k.startswith("binding/") for k in cases)
        base.check_routing(r["routing"], (4, 14, 23), (n, len(cases) - n, r["calls"]))
        previous = r["update"]
    carry = (START - elementary.BASE) % elementary.BLOCK
    size = elementary.BLOCK
    blocks = x["blocks"]
    if (
        not x["health"]
        or len(blocks) != (x["update"] - START + carry) // size
        or x["control_rate"] != 3330.123321855781
    ):
        raise ValueError("missing observations or changed reference")
    left, right = (x["edges"][k] for k in ("carried", "remainder"))
    if left["n"] != carry or blocks[-1]["end"] + right["n"] != x["update"]:
        raise ValueError("unmatched partial block")
    totals = dict(
        synchronized_seconds=x["synchronized_seconds"],
        cold_seconds=sum(v["cold_seconds"] for v in x["streams"].values()),
        cold_event=x["streams"]["event"]["cold"],
        cold_text=x["streams"]["text"]["cold"],
    )
    for k, value in totals.items():
        if not isclose(sum(b[k] for b in blocks) + right[k] - left[k], value):
            raise ValueError("unreconciled speed totals")
    for piece in (left, right, *blocks):
        n = piece.get("n", size)
        cold = piece["cold_event"] + piece["cold_text"]
        if (
            any(
                type(piece[k]) is not int or not 0 <= piece[k] <= n
                for k in ("cold_text", "cold_event")
            )
            or not 0 <= cold <= n
            or not 0 <= piece["cold_seconds"] <= piece["synchronized_seconds"]
            or (cold > 0) != (piece["cold_seconds"] > 0)
        ):
            raise ValueError("incorrect cold calls")
    for j, b in enumerate(blocks):
        start = START - carry + j * size
        if (
            b["start"] != start + 1
            or b["inherited"] != (0 if j else carry)
            or any(b[k] != v for k, v in boundary_kind(start + 1, x["attempts"]).items())
            or set(b["warm_medians"]) != set(x["timing"])
            or any(not 0 < v < float("inf") for v in b["warm_medians"].values())
            or b["end"] != start + size
            or b["event"]["n"] != (40 if j else 27)
            or b["text"]["n"] != (360 if j else 237)
            or not isclose(b["rate"], 360 * 4096 / b["synchronized_seconds"])
            or b["diagnostic"] != (b["rate"] <= 0.95 * x["control_rate"])
            or b["slow"] != (b["rate"] <= 0.9 * x["control_rate"])
            or (j and b["slow"] and blocks[j - 1]["slow"])
        ):
            raise ValueError("invalid speed block or mandatory stop")


def check_pairs(x, control):
    aligned = x["paired_timing"]
    for stream, v in x["streams"].items():
        pairs = [cell for name, cell in aligned.items() if name.startswith(stream + "/")]
        if sum(vv["n"] for vv in pairs) != v["n"] or any(
            not isclose(sum(vv["candidate"][k] for vv in pairs), v["times"][k]) for k in TIMES
        ):
            raise ValueError("wrong paired timing coverage")
        if x["update"] == END and any(
            not isclose(
                sum(vv["control"][k] for vv in pairs), control["streams"][stream]["times"][k]
            )
            for k in TIMES
        ):
            raise ValueError("different historical timing")
    for arm, h in x["health_clocks"].items():
        expected = [
            v for v in (control if arm == "control" else x)["health"] if v["update"] < x["update"]
        ]
        if (
            [v["receipt"] for v in h] != [v["receipt"] for v in expected]
            or [v["update"] for v in h] != [v["update"] for v in expected]
            or any(not 0 < v[k] < float("inf") for v in h for k in ("decoding", "documents"))
        ):
            raise ValueError("different periodic clocks")
    if set(x["health_clocks"]) != {"control", "candidate"} or set(x["warm_pairs"]) != set(
        x["timing"]
    ):
        raise ValueError("incomplete warm comparison")
    for stream in ("event", "text"):
        cells = [x["warm_pairs"][f"{stream}/{d}"] for d in (1, 2, 3)]
        base_cell = aligned[stream + "/warm_both"]
        if (
            sum(c["n"] for c in cells) != base_cell["n"]
            or any(
                not isclose(sum(c["times"][k][arm] for c in cells), base_cell[arm][k])
                for arm in ("control", "candidate")
                for k in TIMES
            )
            or any(
                not isfinite(t["median_delta"])
                or not 0 <= t["slower"] <= c["n"]
                or any(not 0 <= t[k] < float("inf") for k in ("candidate", "control"))
                for c in cells
                for t in c["times"].values()
            )
        ):
            raise ValueError("different warm comparison")
    diagnostics = x["diagnostics"]
    flagged = [b for b in x["blocks"] if b["diagnostic"]]
    if [v["end"] for v in diagnostics] != [b["end"] for b in flagged]:
        raise ValueError("uninvestigated speed interval")
    ref = {b["end"]: b for b in control["blocks"]}
    for d, b in zip(diagnostics, flagged, strict=True):
        cells = d["strata"]
        baseline = ref[b["end"]]
        delta = sum(
            v["candidate"]["synchronized_seconds"] - v["control"]["synchronized_seconds"]
            for v in cells.values()
        )
        if sum(v["n"] for v in cells.values()) != b["text"]["n"] + b["event"]["n"] or not isclose(
            delta,
            b["synchronized_seconds"] - baseline["synchronized_seconds"],
            rel_tol=0,
            abs_tol=1e-8,
        ):
            raise ValueError("unreconciled block difference")


def verify(record):
    x = check(record)
    prior = pause.verify(development.publication(pause.NAME))
    q = qual.verify(development.publication(qual.NAME))
    h, original = base.reference()
    # The natural stream and family slots are identical. Use only the new event labels.
    s = dict(
        prior["material"], targets=original["targets"], added_targets=original["added_targets"]
    )
    if (
        x["version"] != NAME
        or x["window"] != pause.WINDOW
        or x["revision"] != pause.SOURCE
        or x["origin"] != pause.FORK
        or x["lineage"] != pause.LINEAGE
        or x["parent"] != c.PARENT
        or x["control"] != c.CONTROL
        or x["material"] != pause.MATERIAL
        or x["protocol"] != c.protocol()
        or x["start"] != release.RECEIVED
        or x["deadline"] != release.DEADLINE
        or x["active_limit"] != release.ACTIVE
        or x["budget"]["tail"] != CLOSING_ROW
        or x["disposition"] != "operator-transition"
        or x["fixed_endpoint_reached"] is not False
        or x["update"] not in BOUNDARIES
        or x["qualification"] != q["identity"]
        or x["slices"]
        != [base.select(v, "start", "end", "work") for v in s["slices"] if v["end"] <= x["update"]]
        or x["cursor"] != vars(Cursor(1, 44702, 4443, 25879, 2352))
        or x["work"] != "01d2f2e5ba19bdf99472c429c1f731d350a8e65ebd7bc814b6ab0455dba393c4"
        or x["natural"] != "b2549e907ac50f99a7671343616213467f3b1bd70944d2fdcaf262c32ae71664"
        or x["events"] != "ac0b77cce615d7ef1a8cd8c4bc22f4e3a91d53f22a9fdd180c50072d63e305b5"
        or x["changed_set"] != "e44516228b4c2b17a86bd9931b09c7cc00db01b89a5c45d42240a50bbeb472e7"
        or x["changed"] != 763
        or x["checkpoint"] != CHECKPOINT
        or x["budget"]["digest"] != PREFIX
        or x["attempts"][-1]["reason"] != "operator-pause"
        or x["attempts"][-1]["end"] != 52783
        or x["attempts"][-1]["receipt"]
        != "805324b2d81a1eeaa74c0b3fd8f20edd071b4677bba99f8c7ee36f54c83a2e45"
        or x["next"]["schedule"] != list(Cursor(**x["cursor"]).next(recipe.config()))
        or x["next"]["fraction"] != 1
        or not isfinite(x["next"]["loss"])
        or any(
            not SHA.fullmatch(v)
            for v in (
                *x["tensors"].values(),
                x["next"]["work"],
                x["work"],
                x["events"],
                x["natural"],
            )
        )
        or not 7 <= x["changed"] <= min(s["changed"], x["counts"]["rows"] // 16)
    ):
        raise ValueError("wrong Binding release or delivery")
    if (
        x["targets"] != 183099392
        or x["counts"]["natural"] != 30883840
        or x["counts"]["rows"] != 13408
        or x["next"]["schedule"] != ["text", 18823, 1]
    ):
        raise ValueError("wrong transition boundary")
    check_tickets(x, prior, q, h)
    observed = snapshot.verify(development.publication(snapshot.NAME))
    if (
        x["observation"] != observed["identity"]
        or x["attempts"][2]["approval"] != observed["decision"]
        or [b["rate"] for b in x["blocks"] if b["end"] == observed["block_end"]]
        != [observed["rate"]]
        or [p["state"] for p in x["publications"] if p["update"] == observed["durable"]]
        != [observed["checkpoint"]]
    ):
        raise ValueError("different status observation")
    base.check_delivery(x, h, s)
    check_timing(x)
    check_monitoring(x)
    check_pairs(x, base.verify(development.publication(base.NAME)))
    return x


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--private", action="store_true")
    cli.add_argument("--through", type=int, choices=BOUNDARIES)
    args = cli.parse_args()
    if args.through and not args.private:
        cli.error("--through requires private evidence")
    if args.private:
        through = args.through or development.publication(NAME)["update"]
        record = collect(through)
    else:
        record = development.publication(NAME)
    print(json.dumps(verify(record), sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
