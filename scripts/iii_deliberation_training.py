"""Reconcile the real trajectory at a previously published, completely covered boundary."""

from collections import Counter
from datetime import datetime
from math import isclose, isfinite

from cahokia.iii.artifacts import SHA, check, read_json, sign
from cahokia.iii.config import PLACES, fingerprint
from cahokia.iii.protocol import validate, verify_scope
from cahokia.iii.schedule import rate_fraction
from scripts import iii_binding_training as timing, iii_extension_report as base
from scripts.confluence_analysis import concentration
from scripts.deliberation import curriculum, release, runtime, spec
from cahokia.iii.schedule import depth as scheduled_depth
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
        **({"restored": p["boundary"]} if p["job"] == "train" else {}),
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


def practice_strata(journal):
    """Separate practice batches containing a chain or integrated task. All are mixed batches."""
    groups = {}
    for i, row in enumerate((v for v in journal if v["stream"] == "event"), curriculum.FIRST):
        groups.setdefault(practice_label(i), []).append(row)
    return {
        k: concentration.stratum(sorted(v, key=lambda r: (-r["gradient_norm"], r["update"])))
        for k, v in groups.items()
    }


def practice_label(i):
    names = [s.family for s in curriculum.plan()[i] if s.family in ("integrated", "reduction")]
    return names[0] if names else "other"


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
    screens = []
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
            or not 0 < r["gradient_norm"] < float("inf")
            or r["clip_multiplier"] != min(1.0, cfg.training.clip_norm / r["gradient_norm"])
            or ("movement" in r) != (s == "event" and cursor.event_steps % 32 == 0)
            or not 0 < r["synchronized_seconds"] <= r["active_seconds"] < float("inf")
            or bool(r["health"]) != (elapsed >= cfg.training.validation_seconds)
        ):
            raise ValueError("unaccounted application")
        if s == "event" and fingerprint(r["exposure"]) != x.prepared["events"][index - 2091]:
            raise ValueError("changed supervision")
        if s == "text" and r["exposure"] != {"natural": 4096}:
            raise ValueError("unmatched natural exposure")
        if r["health"]:
            u, i = r["update"] - 1, r["ledger"]
            item = check(read_json(x.folder / "periodic" / f"{i}-{u}.json"), r["health"])
            v = check(item["review"])
            if v["binding"] != dict(
                ledger=i, update=u, chain=previous, decision=p["identity"], run=p["run"]
            ):
                raise ValueError("wrong periodic assessment")
            validate(v)
            verify_scope(v, p["evaluation"]["health"])
            screens.append(dict(review=v["identity"], **base.sample(v)))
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
    for clock, screen in zip(clocks, screens, strict=True):
        if clock["update"] != screen["update"]:
            raise ValueError("unmatched health clock")
        clock.update(screen)
    for sample in observations(through):
        item = journal[sample["applied"] - spec.BASE - 1]
        if (
            item["identity"] != sample["journal"]
            or item["decision"] != sample["decision"]
            or item["ledger"] != sample["ledger"]
        ):
            raise ValueError("the live observation did not survive in the signed journal")
    blocks = runtime.blocks(journal, x.origin["rate"]["rate"])
    for a in attempts:
        i = a["ledger"]
        data = release.evidence(i, granted[i])["data"]
        complete = (a["applied"] - spec.BASE) // runtime.BLOCK
        if data["blocks"] != blocks[:complete] or a["schedule"] != fingerprint(
            x.prepared["work"][a["from_update"] - spec.BASE : a["to_update"] - spec.BASE]
        ):
            raise ValueError("signed speed or work schedule differs from replay")
    for k, b in enumerate(blocks):
        window = slice(k * runtime.BLOCK, (k + 1) * runtime.BLOCK)
        subset = journal[window]
        b["cold_text"] = sum(r["cold"] for r in subset if r["stream"] == "text")
        b["cold_event"] = b["cold"] - b["cold_text"]
        if b["diagnostic"]:
            b["strata"] = timing.compare_timing(subset, control[window])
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
            **(
                dict(
                    rank=concentration.summarize({"successor": journal})["successor"],
                    practice=practice_strata(journal),
                )
                if through > release.COVER
                else {}
            ),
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


def verify_health(z, incoming):
    previous = spec.BASE
    for v in z["health"]:
        names = v["false_cases"]
        if (
            not previous < v["update"] < z["through"]
            or names != sorted(set(names))
            or not base.DIRECT_MEMBERS.issuperset(names)
            or not all(SHA.fullmatch(v[k]) for k in ("receipt", "review"))
            or not all(
                0 < v[k] < float("inf") for k in ("pooled", "python", "documents", "decoding")
            )
            or not 0 <= v["false"] == len(names) <= 18
            or not 0 <= v["clean"] <= 18 - v["false"]
            or not 0 <= v["joint"] <= v["supported"] <= v["calls"] <= 23
            or not 0 <= v["exact"] <= 24
            or v["clock"]["n"] != 1
            or any(t not in (0, 1) for t in v["clock"].values())
            or v["clock"]["transition"] > v["clock"]["boundary"]
        ):
            raise ValueError("inconsistent development sample")
        n = sum(name.startswith("binding/") for name in names)
        base.check_routing(v["routing"], (4, 14, 23), (n, len(names) - n, v["calls"]))
        previous = v["update"]
    elapsed = sum(v["times"]["active_seconds"] for v in z["streams"].values())
    period = spec.config().training.validation_seconds
    carried = z["validation_seconds"]
    charged = incoming + elapsed - carried
    if (
        not 0 <= carried <= incoming + elapsed + 1e-7
        or (not z["health"] and (abs(charged) > 1e-7 or incoming + elapsed > period))
        or charged + 1e-7 < period * len(z["health"])
    ):
        raise ValueError("unreconciled validation schedule")


def verify_strata(cells, stream, n, times):
    values = [v for k, v in cells.items() if k.startswith(stream + "/")]
    if (
        sum(v["n"] for v in values) != n
        or any(
            not isclose(sum(v["candidate"][k] for v in values), amount)
            for k, amount in times.items()
        )
        or any(
            not 0 <= v[arm]["cold"] <= v["n"]
            or any(not 0 <= v[arm][k] < float("inf") for k in timing.TIMES)
            for arm in ("candidate", "control")
            for v in values
        )
    ):
        raise ValueError("unmatched timing comparison")


def verify_performance(z):
    timing.check_timing(z)
    if set(z["warm"]) != set(z["timing"]):
        raise ValueError("incomplete warm comparison")
    for stream, data in z["streams"].items():
        verify_strata(z["paired"], stream, data["n"], data["times"])
        warm = z["paired"][stream + "/warm_both"]
        depth = [z["warm"][f"{stream}/{i}"] for i in range(1, 4)]
        if (
            sum(t["n"] for t in depth) != warm["n"]
            or any(
                not isclose(sum(t["times"][k][arm] for t in depth), warm[arm][k])
                for k in timing.TIMES
                for arm in ("candidate", "control")
            )
            or any(
                not isfinite(t["median_delta"]) or not 0 <= t["slower"] <= v["n"]
                for v in depth
                for t in v["times"].values()
            )
        ):
            raise ValueError("unmatched warm timings")
    if not z["blocks"]:
        return
    updates = z["through"] - spec.BASE
    for b in z["blocks"]:
        if (
            not 0 <= b["cold_text"] <= 360
            or not 0 <= b["cold_event"] <= 40
            or b["cold_text"] + b["cold_event"] != b["cold"]
            or ("strata" in b) != b["diagnostic"]
        ):
            raise ValueError("incomplete block investigation")
        if b["diagnostic"]:
            for stream, n in (("text", 360), ("event", 40)):
                verify_strata(b["strata"], stream, n, {"cold": b["cold_" + stream]})
            if not isclose(
                sum(v["candidate"]["synchronized_seconds"] for v in b["strata"].values()),
                b["seconds"],
            ):
                raise ValueError("diagnostic interval time mismatch")
    unblocked = updates % runtime.BLOCK
    gap = z["synchronized_seconds"] - sum(v["seconds"] for v in z["blocks"])
    if (
        unblocked == 0
        and (
            abs(gap) > 1e-7
            or any(
                sum(b["cold_" + s] for b in z["blocks"]) != z["streams"][s]["cold"]
                for s in ("text", "event")
            )
        )
    ) or (unblocked and not 0 < gap < z["synchronized_seconds"]):
        raise ValueError("uncovered synchronized time")


def verify_exposure(z):
    """Recreate stream, depth and linked-family positions without private objects."""
    cfg = spec.config()
    q = spec.START
    c = z["counts"]
    count = Counter()
    batch = Counter()
    for s in ("text", "event"):
        v = z["streams"][s]
        offset = q.text_steps - q.start_text if s == "text" else q.event_steps - q.start_event
        for j in range(offset, offset + v["n"]):
            d = scheduled_depth(cfg, 1, s, j)
            count[s, str(d)] += 1
            if s == "event":
                batch[practice_label(j)] += 1
                for slot in curriculum.plan()[j]:
                    count[f"depth/{d}/{slot.family}"] += 4
        labels = ("natural",) if s == "text" else ("assistant", "routing", "places", "fields")
        if (
            any(v["labels"][k] != c[k] for k in labels)
            or any(
                count[s, str(d)] != v["depths"][str(d)]
                or count[s, str(d)] != z["depths"][f"{s}/{d}"]["n"]
                for d in (1, 2, 3)
            )
            or sum(z["depths"][f"{s}/{d}"]["clipped"] for d in (1, 2, 3)) != v["clipped"]
        ):
            raise ValueError("unmatched label or depth schedule")
        if z["through"] > release.COVER:
            concentration.verify_stream(s, z["rank"][s], v, loss=v["mean_loss"])
    widths = [c.get(f"length/{k}", 0) for k in range(1, PLACES + 1)]
    allowed = {f"length/{j + 1}" for j in range(PLACES)} | {
        f"digit/{j}/{d}" for j in range(PLACES) for d in range(10)
    }
    if (
        any(type(v) is not int or v < 0 for v in c.values())
        or c["returns"] + c["routing"] - c["calls"] != c["rows"]
        or any(k not in allowed for k in c if k.startswith(("length/", "digit/")))
        or sum(widths) != c["returns"]
        or any(
            sum(c.get(f"digit/{j}/{d}", 0) for d in range(10)) != sum(widths[j:])
            for j in range(PLACES)
        )
        or sum(c.get("sign/" + s, 0) for s in ("negative", "positive", "zero")) != c["returns"]
        or {k: v for k, v in count.items() if isinstance(k, str)}
        != {k: v for k, v in c.items() if k.startswith("depth/")}
    ):
        raise ValueError("incorrect practice coverage")
    if z["through"] == release.COVER:
        return
    v = z["practice"]
    ranked = z["rank"]["event"]
    if (
        set(v) != set(batch)
        or any(v[k]["n"] != n for k, n in batch.items())
        or sum(g["clipped"] for g in v.values()) != z["streams"]["event"]["clipped"]
        or any(
            not isclose(
                sum(g[field][k] for g in v.values()),
                sum(g[field][k] for g in ranked.values()),
                rel_tol=1e-8,
            )
            for field in ("pre", "post")
            for k in z["streams"]["event"]["components"]
        )
        or not isclose(
            sum(g["n"] * g["loss"] for g in v.values()) / sum(batch.values()),
            z["streams"]["event"]["mean_loss"],
        )
    ):
        raise ValueError("unmatched practice gradient groups")


def observations(through):
    from scripts import iii_deliberation_observation as snapshot

    if through > release.COVER:
        yield snapshot.verify(read_json(snapshot.core.FIGURES / f"{snapshot.NAME}.json"))
    if through == spec.END:
        yield snapshot.verify(
            read_json(snapshot.core.FIGURES / f"{snapshot.QUARTER}.json"), quarter=True
        )


def verify_observation(z, sample):
    jobs = [v for v in z["attempts"] if v["ledger"] == sample["ledger"]]
    if len(jobs) != 1:
        raise ValueError("observation has no unique matching ticket")
    job = jobs[0]
    pub = max(
        (p for p in z["publications"] if p["update"] <= sample["applied"]),
        key=lambda p: p["update"],
    )
    if (
        job["ledger"] != sample["ledger"]
        or job["approval"] != sample["decision"]
        or not job["from_update"] < sample["applied"] <= job["applied"]
        or pub["state"] != sample["checkpoint"]
        or pub["update"] != sample["durable"]
        or not datetime.fromisoformat(job["start"])
        <= datetime.fromisoformat(sample["sampled"])
        <= datetime.fromisoformat(job["finish"])
        or job["charged"] < sample["elapsed"]
        or job["memory"]["peak"] < sample["memory"]["peak"]
        or [b["rate"] for b in z["blocks"][: sample["blocks"]]] != sample["rates"]
    ):
        raise ValueError("published status differs from the closed ticket")


def verify_prefix(z, previous):
    """Later tickets must reproduce the exact evidence at a closed milestone."""
    n = len(previous["attempts"])
    if (
        z["qualification"] != previous["qualification"]
        or z["attempts"][:n] != previous["attempts"]
        or len(z["attempts"]) <= n
        or z["attempts"][n]["restored"] != previous["proof"]
        or any(
            z[k][: len(previous[k])] != previous[k] for k in ("health", "blocks", "publications")
        )
    ):
        raise ValueError("earlier milestone differs from the restored history")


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
    decisions = set()
    for ticket in z["attempts"]:
        job = "qualify" if first < release.COVER else "train"
        core.verify_attempt(ticket, job, ticket["ledger"])
        state = m if job == "qualify" else ticket["restored"]
        core.verify_restore(ticket, state)
        if job == "train" and (
            state["continuity"] != last["chain"]
            or state["tail"]
            or state["incomplete"]
            or not first == state["applied"] == state["durable"]
            or not all(SHA.fullmatch(state["tensors"][k]) for k in ("model", "optimizer"))
            or not isfinite(state["next"]["loss"])
        ):
            raise ValueError("partial or changed checkpoint at ticket boundary")
        if (
            ticket["ledger"] != last["ledger"] + 1
            or ticket["before"] != last["after"]
            or datetime.fromisoformat(ticket["start"]) < datetime.fromisoformat(last["finish"])
            or ticket["approval"] in decisions
        ):
            raise ValueError("an intervening charge needs reconciliation")
        last = ticket
        end = ticket["applied"]
        decisions.add(ticket["approval"])
        bound = next(u for u in (release.COVER, spec.BASE + 13600, spec.END) if first < u)
        events = len(range(49167, end + 1, 10))
        texts = end - spec.BASE - events
        if (
            ticket["to_update"] != bound
            or ticket["streams"] != {"text": texts, "event": events}
            or ticket["natural"] != 183099392 + 4096 * texts
            or ticket["replayed"] != 0
            or (end == bound and ticket["reason"] != "slice")
            or (end < bound and ticket["reason"] not in ("bounded-stop", "operator-pause"))
            or ticket["from_update"] != first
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
                or any(not SHA.fullmatch(pub[k]) for k in ("identity", "state", "chain"))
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
        or not all(SHA.fullmatch(proof["tensors"][k]) for k in ("model", "optimizer"))
        or not SHA.fullmatch(proof["next"]["work"])
        or proof["next"]["fraction"]
        != rate_fraction(spec.config(), spec.Cursor(**z["cursor"]), spec.TARGETS, opening=16)
        or not 0 <= proof["next"]["loss"] < float("inf")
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
    verify_health(z, a["work"]["validation_seconds"])
    verify_performance(z)
    verify_exposure(z)
    if stop > release.COVER:
        verify_prefix(z, core.public("qualification"))
        for sample in observations(stop):
            verify_observation(z, sample)
    if stop == spec.END:
        verify_prefix(z, core.public("segment"))
        return check(z, "8e05fecb96dbf39194da2ce69ca296fcad8f747e15796d18743662718791bc7a")
    if stop == release.COVER:
        return check(z, "e43a83d2eaf33f72cfbf0568f4006d5c65970047b7d8414f70520b5281ba8c55")
    if stop == spec.BASE + 13600:
        return check(z, "73d96063bfbb9594a9889b8da3f4eb7fcb000320468871ba0ca41b0819ae74f4")
    return z
