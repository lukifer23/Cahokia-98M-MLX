"""Advance the authenticated, reviewed correction without changing its lineage or clocks."""

from pathlib import Path
from cahokia.iii.accounting import entries
from cahokia.iii.artifacts import check, read_json, sha
from cahokia.iii.config import fingerprint
from cahokia.iii.protocol import Review, gates, scope
from cahokia.iii.snapshots import head, inspect
from cahokia.iii.state import verify_boundary
from scripts.confluence import spec
from scripts.confluence_analysis import audit, managed, transfer
from . import admit, recovery, stage_storage


VERSION = "elementary-v1"
BASE = spec.END
STEPS = 16000
END = BASE + STEPS
RESERVE = {
    "promote-elementary": 1620,
    "train-elementary": 1140,
    "review-elementary": 40,
}


def folder():
    path = managed.home() / VERSION
    if path.resolve() != path:
        raise ValueError("redirected elementary folder")
    return path


def policy():
    return sha(Path(__file__).resolve().parents[2] / "docs/iii/ELEMENTARY.md")


def eligible(source, official, result, confirmed):
    state = source.state
    run = source.run
    cfg = source.config
    p = verify_boundary(cfg, run, state)
    c = p.cursor
    if (
        not official["eligible"]
        or not official["passed"]
        or len(official["criteria"]) != 10
        or not all(official["criteria"].values())
        or not result["passed"]
        or not all(result["checks"].values())
        or len(result["checks"]) != 13
        or result["official"] != official
        or confirmed["official"] != official
        or confirmed["identity"] != source.review["identity"]
        or confirmed["checkpoint"] != state["identity"]
        or confirmed["counts"] != result["counts"]
        or not p.qualified
        or (p.update, c.stage, c.text_steps, c.event_steps, p.exposure["natural"])
        != (BASE, 0, 25879, 2352, 106000384)
        or run["targets"] != 944656384
        or not c.in_band(cfg, run["targets"])
        or cfg.training.event_intervals[1] != 10
    ):
        raise PermissionError("unqualified elementary transition")
    return p.advance(cfg, run["targets"], source.review["identity"])


def admission(refs, archive, done):
    source, material, focus = transfer.corrected(refs, archive, done)
    review = managed.evidence(done["review-repair"])
    verified = managed.evidence(done["verify-repair"])
    result = review["data"]["decision_result"]
    independent = audit.verify_decision(
        source.review, focus, result, refs["parent"].review, refs["control"].review
    )
    if fingerprint(independent) != fingerprint(verified["data"]["standard"]):
        raise ValueError("independent replay changed")
    progress = eligible(source, gates(source.review, 0), result, independent)
    acceptance = dict(
        source=source.describe(),
        review_ledger=review["ledger"],
        review=review["identity"],
        verified=verified["identity"],
        material=managed.evidence(done["seal-repair"])["identity"],
        protocol=admit.policy(),
        cursor=vars(progress.cursor),
        rates=[source.config.training.muon_lr, source.config.training.adam_lr],
        targets=source.run["targets"],
        control_rate=material["control_rate"],
    )
    return source, material, progress, acceptance


def attempts(promotion, through):
    plans = {}
    allowed = set()
    for r in entries():
        i = r["id"]
        if i <= promotion["ledger"] or (through and i > through):
            continue
        p = managed.ticket(i)
        if p["job"] != "train-elementary":
            continue
        w = promotion["data"]["material"]["work"]
        if (
            p["promotion"] != promotion["identity"]
            or p["protocol"] != policy()
            or p["end"] != END
            or p["schedule_digest"] != fingerprint(w[p["start"] - BASE :])
        ):
            raise ValueError("unmatched elementary attempt")
        plans[i] = p
        if r["outcome"] in (None, "failed", "interrupted"):
            allowed.add(i)
    return plans, allowed


def scientific(scripts):
    return {
        **admit.scientific_sources(scripts),
        **{
            k: scripts[k]
            for k in (
                "confluence_next/elementary.py",
                "confluence_next/stage_worker.py",
                "confluence_next/stage_material.py",
                "confluence_next/stage_storage.py",
                "confluence_next/recovery.py",
                "confluence_analysis/managed.py",
            )
        },
    }


def verify_attempts(trail, plans, partial, transition):
    """Verify proofs even for spent tickets, including pauses before a new application."""
    from cahokia.iii.protocol import validate, TIERS

    last = {}
    health = {}
    for row in trail.rows:
        i = row["ledger"]
        last[i] = row
        if row["health"]:
            step = row["update"] - 1
            record = check(
                read_json(folder() / "periodic" / f"{i}-{step}.json"), row["health"]
            )["review"]
            validate(record)
            if record["protocol"] != Review(roots=TIERS["health"]).identity or record[
                "binding"
            ] != dict(
                ledger=i,
                decision=plans[i]["identity"],
                update=step,
                chain=row["previous"],
                run=plans[i]["run"],
            ):
                raise ValueError("unbound health measurement")
            health.setdefault(i, []).append(step)
    for i, t in plans.items():
        path = managed.home() / "restored" / f"{i}.json"
        if i in partial and i not in last and not path.exists():
            continue
        b = t["boundary"]
        proof = check(read_json(path))
        if (
            proof["decision"] != t["identity"]
            or proof["ledger"] != i
            or proof["run"] != t["run"]
            or proof["proof"] != b["next"]
            or proof["tensors"] != b["tensors"]
            or proof["checkpoint"] != b["checkpoint"]
            or proof["advanced"] != (transition if b["durable"] == BASE else None)
        ):
            raise ValueError("unbound continuation restoration")
        if i in partial:
            continue
        closed = managed.evidence(i)["data"]
        r = last.get(i)
        if (
            closed["restoration"] != proof["identity"]
            or closed["applied"] != (r["update"] if r else t["start"])
            or closed["chain"] != (r["identity"] if r else b["continuity"])
            or closed["replayed"] != len(b["tail"])
            or [u for u, _ in closed["health"]] != health.get(i, [])
        ):
            raise ValueError("unmatched continuation closure")
        stop = closed["applied"] - BASE
        if closed["blocks"] != blocks(
            trail.rows[:stop], t["acceptance"]["control_rate"]
        ):
            raise ValueError("unreproducible performance blocks")


def load(source, initial, acceptance, done, *, through=None):
    i = done["promote-elementary"]
    t = managed.ticket(i)
    promotion = managed.evidence(i)
    data = promotion["data"]
    material = data["material"]
    if (
        t["job"] != "promote-elementary"
        or t["protocol"] != policy()
        or t["acceptance"] != acceptance
        or t["boundary"]["checkpoint"] != source.state["identity"]
        or t["run"] != source.run["identity"]
        or t["config"] != source.config.identity
        or scientific(t["scripts"]) != scientific(managed.sources())
        or data["cursor"] != vars(initial.cursor)
        or data["advanced"]["work"] != material["work"][0]
        or data["advanced"]["schedule"]
        != list(initial.scheduled(source.config, source.run["targets"]))
        or data["advanced"]["fraction"]
        != initial.fraction(source.config, source.run["targets"])
        or len(material["work"]) != STEPS
        or len(material["events"]) != STEPS // 10
        or material["exposure"]["natural"] != STEPS * 9 // 10 * 4096
    ):
        raise ValueError("changed promotion or native material")
    proof = check(
        read_json(managed.home() / "restored" / f"{i}.json"), data["restoration"]
    )
    if (
        proof["decision"] != t["identity"]
        or proof["ledger"] != i
        or proof["proof"] != source.state["next"]
        or proof["checkpoint"] != source.state["identity"]
        or proof["run"] != t["run"]
        or proof["tensors"] != source.state["tensors"]
        or proof["advanced"] != data["advanced"]
    ):
        raise ValueError("unverified stage transition")
    plans, allowed = attempts(promotion, through)
    for p in plans.values():
        if (
            scientific(p["scripts"]) != scientific(t["scripts"])
            or p["acceptance"] != acceptance
            or p["config"] != source.config.identity
        ):
            raise ValueError("different continuation sources or acceptance")
    trail = recovery.replay_window(
        folder(),
        source.config,
        source.run,
        source,
        material["work"],
        plans,
        initial,
        BASE,
        END,
        allow_partial=allowed,
    )
    for j, row in enumerate(trail.rows):
        if (j + 1) % 10 == 0 and fingerprint(row["exposure"]) != material["events"][
            j // 10
        ]:
            raise ValueError("different elementary label counts")
    if trail.state["update"] > BASE:
        n = trail.state["update"] - BASE
        expected = material["work"][n] if n < STEPS else material["next"]
        if trail.state["next"]["work"] != expected:
            raise ValueError("different next elementary batch")
    verify_attempts(trail, plans, allowed, data["advanced"])
    return trail, promotion, plans


def closed(trail, plans):
    """A timed stop is eligible for observation only after the last attempt closes cleanly."""
    if not plans or trail.pending or trail.progress.update < BASE + 10:
        raise PermissionError("need a complete, durable elementary continuation")
    last = managed.evidence(max(plans))["data"]
    if (
        last["applied"] != trail.progress.update
        or last["checkpoint"] != trail.state["identity"]
        or last["chain"] != trail.state["chain"]
    ):
        raise ValueError("uncovered training end")
    return last


def parameters(name, refs, corpus, archive, done):
    source, material, initial, acceptance = admission(refs, archive, done)
    cfg, run = source.config, source.run
    training = name == "train-elementary"
    allocation = stage_storage.allocation(cfg, folder(), training=training)
    common = dict(
        protocol=policy(),
        acceptance=acceptance,
        config=cfg.identity,
        run=run["identity"],
        stage=1,
        schedule_cap=END,
        review_reserve=RESERVE[name],
    )
    if name == "promote-elementary":
        if folder().exists():
            raise ValueError("unexpected preexisting stage")
        prior = verify_boundary(cfg, run, source.state)
        b = recovery.Trail(source.state, prior, (), (), BASE)
        return (
            dict(common, boundary=b.describe(), start=BASE, end=BASE, updates=0),
            allocation,
        )
    trail, promotion, plans = load(source, initial, acceptance, done)
    milestone = folder() / "pins" / "overnight"
    if milestone.exists():
        if training:
            raise PermissionError("reviewed elementary endpoint is frozen")
        inspect(milestone, cfg, run, expected=trail.state["identity"])
    start = trail.progress.update
    if training:
        for i in plans:
            if (
                managed.home() / "receipts" / f"{i}.json"
            ).exists() and managed.evidence(i)["data"]["reason"] == "throughput-stop":
                raise PermissionError("throughput stop requires investigation")
        end = END
    else:
        closed(trail, plans)
        end = start
    work = promotion["data"]["material"]["work"]
    return (
        dict(
            common,
            boundary=trail.describe(),
            promotion=promotion["identity"],
            start=start,
            end=end,
            updates=end - start,
            schedule_digest=fingerprint(work[start - BASE : end - BASE]),
            review=None if training else scope(cfg, corpus, Review()),
        ),
        allocation,
    )


def perform(plan, refs, corpus, archive, done, i, guard, limits):
    from . import stage_worker

    if plan["protocol"] != policy() or plan["scripts"] != managed.sources():
        raise ValueError("changed elementary implementation")
    source, material, initial, acceptance = admission(refs, archive, done)
    if plan["acceptance"] != acceptance or plan["run"] != source.run["identity"]:
        raise ValueError("changed parent or gates")
    if plan["job"] == "promote-elementary":
        return stage_worker.promote(
            plan, i, source, material, corpus, archive, initial, guard
        )
    trail, promotion, plans = load(source, initial, acceptance, done, through=i - 1)
    if (
        trail.describe() != plan["boundary"]
        or promotion["identity"] != plan["promotion"]
    ):
        raise ValueError("changed elementary state")
    if plan["job"] == "review-elementary":
        closed(trail, plans)
    return stage_worker.perform(
        plan,
        i,
        source,
        material,
        corpus,
        archive,
        initial,
        promotion["data"],
        trail,
        refs,
        guard,
        limits,
    )


def available(report):
    """Planning estimate only. The operator decision binds seconds before a second admission check."""
    if report["open_rows"] or report["worker_lock_held"] or report["compute_lock_held"]:
        return 0
    name = "train-elementary"
    room = min(
        report["remaining"] - RESERVE[name],
        report["elapsed_left"] - RESERVE[name] - 90,
        report["campaign"]["broad_remaining_seconds"],
        report["campaign"]["remaining_seconds"],
        managed.JOBS[name].limit,
    )
    return int(room) if room >= 180 else 0


def status():
    path = folder()
    pointer = head(path / "checkpoints")
    published = None
    if pointer:
        state = check(read_json(pointer / "state.json"))
        published = {
            k: state[k] for k in ("identity", "update", "ledger", "reason", "chain")
        }
        published["cursor"] = state["progress"]["cursor"]
    current = None
    if (path / "status.json").exists():
        current = check(read_json(path / "status.json"))
        t = managed.ticket(current["ledger"])
        if t["identity"] != current["decision"] or t["job"] != "train-elementary":
            raise ValueError("unmatched elementary progress")
    return dict(worker=current, published=published)


BLOCK = 400


def block(rows, control):
    """Keep the historical absolute reference with the elementary 9 to 1 geometry."""
    from statistics import median
    from math import isfinite
    from collections import defaultdict, Counter

    if (
        len(rows) != BLOCK
        or not 0 < control < float("inf")
        or (rows[0]["update"] - BASE - 1) % BLOCK
    ):
        raise ValueError("incomplete elementary block")
    warm = defaultdict(list)
    cold = []
    clips = Counter()
    streams = Counter()
    for j, r in enumerate(rows):
        stream, depth = r["stream"], r["depth"]
        seconds = r["synchronized_seconds"]
        if (
            r["update"] != rows[0]["update"] + j
            or depth not in (1, 2, 3)
            or stream != ("event" if (j + 1) % 10 == 0 else "text")
            or r["exposure"].get("natural", 0) != (4096 if stream == "text" else 0)
            or type(r["cold"]) is not bool
            or not 0 < seconds < float("inf")
            or not 0 < r["clip_multiplier"] <= 1
            or not all(isfinite(x) and x >= 0 for x in r["gradient_groups"].values())
        ):
            raise ValueError("invalid elementary timing or exposure")
        streams[stream] += 1
        clips[stream] += int(r["clip_multiplier"] < 1)
        if r["cold"]:
            cold.append(r)
        else:
            warm[f"{stream}/{depth}"].append(seconds)
    if len(warm) != 6 or streams != dict(text=360, event=40):
        raise ValueError("missing warm stratum or changed schedule")
    medians = {k: median(v) for k, v in warm.items()}
    elapsed = sum(r["synchronized_seconds"] for r in rows)
    rate = 360 * 4096 / elapsed
    return dict(
        start=rows[0]["update"],
        end=rows[-1]["update"],
        rate=rate,
        control=control,
        relative=rate / control,
        diagnostic=rate <= 0.95 * control,
        slow=rate <= 0.90 * control,
        synchronized_seconds=elapsed,
        warm_medians=medians,
        streams=dict(streams),
        clipped=dict(clips),
        cold=len(cold),
        cold_seconds=sum(r["synchronized_seconds"] for r in cold),
    )


def blocks(rows, control):
    return [
        block(rows[j : j + BLOCK], control)
        for j in range(0, len(rows) - BLOCK + 1, BLOCK)
    ]


def too_slow(rates):
    return len(rates) >= 2 and all(x["slow"] for x in rates[-2:])
