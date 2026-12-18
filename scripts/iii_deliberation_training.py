"""Reconcile the real trajectory at a previously published, completely covered boundary."""

from collections import Counter
from math import isclose, isfinite

from cahokia.iii.artifacts import check, read_json, sign
from cahokia.iii.config import fingerprint
from cahokia.iii.protocol import validate, verify_scope
from cahokia.iii.schedule import rate_fraction
from scripts import iii_binding_training as timing, iii_extension_report as base
from scripts.deliberation import release, runtime, spec
from scripts.retention import progress


def boundary(x, through):
    if through == x.trail.state["update"]:
        return x.trail.describe()
    for p in x.history.attempts.values():
        if p["start"] == through and p["boundary"]["durable"] == through:
            return p["boundary"]
    raise ValueError("no successor proof for this training prefix")


def ticket(rows, i):
    from scripts import iii_deliberation_report as core

    p = release.ticket(i)
    data = release.evidence(i, p)["data"]
    d = core.closed(rows, i)
    restore = check(read_json(release.c.folder() / "restored" / f"{i}.json"), d["restore"])
    return dict(
        d,
        restore_seconds=restore["seconds"],
        **core.fields(data, "replayed saves reason natural streams"),
    )


def qualification(x):
    i = x.history.done["qualify"]
    p = release.ticket(i)
    data = release.evidence(i, p)["data"]
    measured = data["qualification"]
    r = measured["health"]
    validate(r)
    verify_scope(r, p["evaluation"]["health"])
    if r["binding"] != dict(
        run=p["run"], ledger=i, decision=p["identity"], checkpoint=data["checkpoint"]
    ):
        raise ValueError("different health screen")
    cases = [v for root in r["roots"] for v in root["rows"]]
    auto = [v for v in cases if v["condition"] == "autonomous"]
    known = [v for v in cases if v["condition"] == "verified"]
    if measured["verified"] != len(known) or measured["read"] != sum(v["exact"] for v in known):
        raise ValueError("wrong supplied payload result")
    return dict(
        review=r["identity"],
        documents=len(r["documents"]),
        roots=len(r["roots"]),
        cases=len(cases),
        autonomous=len(auto),
        terminated=sum(v["stopped"] for v in auto),
        checked=measured["checks"],
        passed=measured["passed"],
        read=measured["read"],
        verified=len(known),
        events=measured["events"],
        updates=measured["updates"],
        mean_event_loss=measured["mean_event_loss"],
    )


def training(rows, w, x, through):
    cfg = spec.config()
    source = x.parent.state
    if through > x.trail.state["update"] or not release.COVER <= through <= spec.END:
        raise ValueError("unpublished boundary")
    journal = x.trail.rows[: through - spec.BASE]
    proof = boundary(x, through)
    publications = base.publications(x.folder, through, source["identity"])
    final = publications[-1]
    granted = x.history.attempts
    attempts = [ticket(rows, i) for i in sorted(granted) if i <= final["ledger"]]
    cursor = spec.START
    previous = source["chain"]
    counts = Counter()
    elapsed = x.prepared["summary"]["validation_seconds"]
    for k, r in enumerate(journal):
        s, index, depth = cursor.next(cfg)
        p = granted[r["ledger"]]
        if (
            r["update"] != spec.BASE + k + 1
            or r["previous"] != previous
            or p["identity"] != r["decision"]
            or not p["start"] < r["update"] <= p["end"]
            or r["stream"] != s
            or r["depth"] != depth
            or r["work"] != x.prepared["work"][k]
            or r["lr_fraction"] != rate_fraction(cfg, cursor, spec.TARGETS, opening=16)
            or not isfinite(r["loss"])
            or r["loss"] < 0
            or not 0 < r["synchronized_seconds"] <= r["active_seconds"] < float("inf")
            or bool(r["health"]) != (elapsed >= cfg.training.validation_seconds)
        ):
            raise ValueError("unaccounted application")
        if s == "event" and fingerprint(r["exposure"]) != x.prepared["events"][index - 2091]:
            raise ValueError("changed supervision")
        counts.update(r["exposure"])
        cursor = cursor.applied(cfg)
        previous = r["identity"]
        elapsed = (0 if r["health"] else elapsed) + r["active_seconds"]
    if (
        final["state"] != proof["checkpoint"]
        or final["chain"] != previous
        or previous != proof["continuity"]
        or proof["next"]["schedule"] != list(cursor.next(cfg))
        or proof["tail"]
        or proof["incomplete"]
        or through < spec.END
        and proof["next"]["work"] != x.prepared["work"][len(journal)]
    ):
        raise ValueError("different checkpoint or proof")
    streams = progress.streams(journal)
    sync = sum(a["times"]["synchronized_seconds"] for a in streams.values())
    charged = sum(a["charged"] for a in attempts)
    n = counts["natural"]
    control = x.control.trail.rows[spec.BASE - 40783 : through - 40783]
    clocks = timing.health_clocks(x.folder, journal)
    blocks = runtime.blocks(journal, x.origin["rate"]["rate"])
    for k, b in enumerate(blocks):
        subset = journal[k * runtime.BLOCK : (k + 1) * runtime.BLOCK]
        b["tickets"] = sorted({r["ledger"] for r in subset})
    return sign(
        dict(
            version="deliberation-training-v1",
            window=w["identity"],
            run=x.parent.run["identity"],
            origin=source["identity"],
            material=fingerprint(x.prepared),
            work=fingerprint([r["work"] for r in journal]),
            through=through,
            proof=proof,
            publications=publications,
            attempts=attempts,
            counts=dict(counts),
            cursor=vars(cursor),
            targets=4096 * cursor.text_steps,
            added=n,
            validation_seconds=elapsed,
            qualification=qualification(x),
            synchronized_seconds=sync,
            synchronized_rate=n / sync,
            charged=charged,
            charged_rate=n / charged,
            streams=streams,
            depths=base.breakdown(journal),
            timing=timing.timing(journal),
            movement=timing.movement(journal),
            paired=timing.compare_timing(journal, control),
            warm=timing.matched_warm(journal, control),
            health=clocks,
            blocks=blocks,
            reference=x.origin["rate"]["rate"],
        )
    )


def verify_training(record):
    from scripts import iii_deliberation_report as core

    z = check(record)
    m = core.public("migration")
    a = core.public("preparation")
    stop = z["through"]
    n = stop - spec.BASE
    text = z["cursor"]["text_steps"] - spec.START.text_steps
    event = z["cursor"]["event_steps"] - spec.START.event_steps
    streams = z["streams"]
    if (
        z["version"] != "deliberation-training-v1"
        or z["window"] != core.WINDOW
        or z["material"] != core.MATERIAL
        or z["reference"] != a["rate"]["rate"]
        or z["origin"] != m["checkpoint"]
        or z["run"] != m["lineage"]
        or not release.COVER <= stop <= spec.END
        or text + event != n
        or event != len(range(49167, stop + 1, 10))
        or streams["text"]["n"] != text
        or streams["event"]["n"] != event
        or z["counts"]["rows"] != event * 16
        or z["counts"]["natural"] != text * 4096
        or z["added"] != text * 4096
        or z["targets"] != 183099392 + z["added"]
        or not all(
            z["cursor"][k] == vars(spec.START)[k] for k in ("stage", "start_event", "start_text")
        )
        or stop == spec.END
        and (
            z["work"] != a["work"]["work"]
            or z["targets"] != 283398144
            or z["cursor"] != a["work"]["end"]
        )
    ):
        raise ValueError("inconsistent trajectory")
    last = m["attempt"]
    first = spec.BASE
    parent = z["origin"]
    pubs = {v["update"]: v for v in z["publications"]}
    published = []
    for ticket in z["attempts"]:
        job = "qualify" if first < release.COVER else "train"
        core.verify_attempt(ticket, job, ticket["ledger"])
        if ticket["ledger"] != last["ledger"] + 1 or ticket["before"] != last["after"]:
            raise ValueError("an intervening charge needs reconciliation")
        last = ticket
        end = ticket["applied"]
        if (
            ticket["from_update"] != first
            or ticket["run"] != z["run"]
            or ticket["incoming"] != parent
            or ticket["origin"] != z["origin"]
            or not first < end
            or ticket["saves"][0][0] != first + 1
            or ticket["saves"][-1][0] != end
            or pubs[end]["state"] != ticket["checkpoint"]
            or pubs[end]["chain"] != ticket["chain"]
        ):
            raise ValueError("broken training chain")
        for idx, seconds in ticket["saves"]:
            pub = pubs[idx]
            if (
                pub["ledger"] != ticket["ledger"]
                or pub["parent"] != parent
                or not 0 < pub["seconds"] <= seconds
            ):
                raise ValueError("publication differs")
            parent = pub["state"]
            published.append(idx)
        first = end
    proof = z["proof"]
    if (
        not first == stop == proof["durable"] == proof["applied"]
        or parent != proof["checkpoint"]
        or pubs[stop]["chain"] != proof["continuity"]
        or proof["tail"]
        or proof["incomplete"]
        or published != sorted(pubs)
        or len(published) != len(z["publications"])
        or proof["next"]["schedule"] != list(spec.Cursor(**z["cursor"]).next(spec.config()))
        or not isfinite(proof["next"]["loss"])
    ):
        raise ValueError("incomplete recovery")
    qual = z["qualification"]
    if (
        not qual["passed"]
        or not all(qual["checked"].values())
        or qual["updates"] != 128
        or qual["events"] != 13
        or qual["documents"] != 14
        or qual["roots"] != 12
        or qual["cases"] != 91
        or not 0 < 0.75 * qual["verified"] <= qual["read"] <= qual["verified"]
        or not 0 < 0.60 * qual["autonomous"] <= qual["terminated"] <= qual["autonomous"]
    ):
        raise ValueError("invalid qualification")
    ledger = sum(t["charged"] for t in z["attempts"])
    sync = sum(v["times"]["synchronized_seconds"] for v in streams.values())
    if (
        not 0 < sync <= ledger
        or z["charged"] != ledger
        or z["synchronized_seconds"] != sync
        or z["charged_rate"] != z["added"] / ledger
        or z["synchronized_rate"] != z["added"] / sync
        or len(z["blocks"]) != n // 400
    ):
        raise ValueError("inconsistent performance")
    prior = False
    for i, b in enumerate(z["blocks"]):
        rate = 1474560 / b["seconds"]
        ref = z["reference"]
        start = spec.BASE + 1 + 400 * i
        ledgers = [
            a["ledger"]
            for a in z["attempts"]
            if a["applied"] >= start and a["from_update"] < start + 399
        ]
        if (
            b["start"] != start
            or b["end"] != start + 399
            or b["rate"] != rate
            or b["tickets"] != ledgers
            or b["ratio"] != rate / ref
            or b["diagnostic"] != (rate <= 0.95 * ref)
            or b["slow"] != (rate <= 0.90 * ref)
            or prior
            and b["slow"]
        ):
            raise ValueError("wrong performance block")
        prior = b["slow"]
    for key, v in streams.items():
        totals = [h for k, t in z["timing"].items() if k.startswith(key + "/") for h in t.values()]
        if sum(h["n"] for h in totals) != v["n"] or any(
            not isclose(sum(h[k] for h in totals), t, rel_tol=1e-9) for k, t in v["times"].items()
        ):
            raise ValueError("unmatched component timings")
    if stop == release.COVER:
        return check(z, "e43a83d2eaf33f72cfbf0568f4006d5c65970047b7d8414f70520b5281ba8c55")
    return z
