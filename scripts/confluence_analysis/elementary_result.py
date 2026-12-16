"""Reconcile the overnight pin, consumed schedule and native elementary review."""

import argparse
from collections import Counter
import json
from math import isclose, isfinite
from statistics import fmean

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import entries, exclusive, locked
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json, sign, SHA
from cahokia.iii.config import fingerprint
from cahokia.iii.protocol import Review, gates, minimums, validate, verify_scope
from cahokia.iii.provenance import binding
from cahokia.iii.schedule import Cursor
from cahokia.iii.snapshots import inspect
from scripts.confluence import release
from scripts.confluence_next import elementary as stage, recipe
from scripts.iii_confluence_report import health_sample, summarize
from scripts.iii_refine import study
from . import (
    audit,
    concentration,
    elementary_progress as progress,
    endpoint,
    managed,
    patterns,
    promotion,
    report,
    standard,
    supplement,
    training,
)
from .repair_result import aggregate, compare, check_pair

VERSION = "elementary-review-v1"


def job(i, plan):
    """Bind each successful charge to its private restore proof and explicit boundary."""
    meta = managed.evidence(i)
    d = meta["data"]
    b = plan["boundary"]
    rec = check(read_json(managed.home() / "receipts" / f"{i}.json"))
    proof = check(
        read_json(managed.home() / "restored" / f"{i}.json"), d["restoration"]
    )
    if (
        proof["ledger"] != i
        or proof["decision"] != plan["identity"]
        or proof["checkpoint"] != b["checkpoint"]
        or proof["tensors"] != b["tensors"]
        or proof["proof"] != b["next"]
        or proof["run"] != plan["run"]
        or (plan["job"] == "review-elementary" and proof["advanced"] is not None)
        or meta["identity"] != rec["result"]
    ):
        raise ValueError("unmatched elementary restore or charge")
    return dict(
        ledger=i,
        **report.select(plan, "job", "revision", "start", "storage"),
        decision=plan["identity"],
        receipt=rec["identity"],
        result=rec["result"],
        restore=proof["identity"],
        initial=proof["checkpoint"],
        seconds=rec["seconds"],
        peak=d["memory"]["peak"],
        final_reading=report.select(
            meta["resources"],
            "memory_free_percent",
            "swap_used_mib",
            "thermal_warning",
            "on_ac",
        ),
    )


def schedule(rows, data, reported, state):
    """The review separately regenerated the applied prefix and one following work item."""
    w = data["exposure"]
    events = [r for r in rows if r["stream"] == "event"]
    depths = Counter(f'{r["stream"]}/{r["depth"]}' for r in rows)
    if (
        w["applied"] != len(rows)
        or w["work_digest"] != fingerprint([r["work"] for r in rows])
        or w["event_digest"]
        != fingerprint([fingerprint(r["exposure"]) for r in events])
        or w["cursor"] != reported["cursor"]
        or w["next"] != state["next"]["work"]
        or w["depths"] != dict(depths)
        or w["exposure"] != reported["counts"]
        or w["remaining_period"] != state["progress"]["period_exposure"]
    ):
        raise ValueError("consumed material differs from confirmed exposure")
    return report.select(
        w, "work_digest", "event_digest", "depths", "signs", "reserved_replacements"
    )


def activity(rows):
    """Separate a missing label from zero reported signal on a supervised event."""
    sampled = []
    quiet = []
    calls = returns = 0
    for r in rows:
        if r.get("movement"):
            sampled.append(r["update"])
            if any(
                not (isfinite(delta) and delta >= 0 and isfinite(norm) and norm > 0)
                for delta, norm in r["movement"].values()
            ):
                raise ValueError("invalid event update or parameter norm")
        if r["stream"] != "event":
            continue
        g = r["gradient_groups"]
        count = r["exposure"].get("calls", 0)
        if r["exposure"].get("returns"):
            returns += 1
        elif g["reader"]:
            raise ValueError("reader activity without a return")
        if not count:
            if any(g[k] for k in ("blend", "selector", "writer")):
                raise ValueError("writer activity without a call")
            continue
        calls += 1
        if not g["selector"]:
            if any(r["losses"][k]["count"] != count for k in ("left", "right")):
                raise ValueError("incorrect address denominator")
            quiet.append(r)
    return dict(
        movement_schedule=fingerprint(sampled),
        writer_batches=calls,
        reader_batches=returns,
        zero_selector=dict(
            batches=len(quiet),
            zero_addresses=sum(
                all(r["losses"][k]["nll"] == 0 for k in ("left", "right"))
                for r in quiet
            ),
            max_blend=max((r["gradient_groups"]["blend"] for r in quiet), default=0),
            live_writer=sum(r["gradient_groups"]["writer"] > 0 for r in quiet),
        ),
    )


def applied(plans, trail, source, corpus, done, reported):
    rows = trail.rows
    state = trail.state
    end = stage.closed(trail, plans)
    if (
        state["identity"] != reported["publications"][-1]["state"]
        or end["chain"] != reported["chain"]
        or reported["cursor"] != state["progress"]["cursor"]
        or end["applied"] != reported["update"]
        or reported["run"] != source.run["identity"]
    ):
        raise ValueError("incomplete published training prefix")
    data = managed.evidence(done["review-elementary"])["data"]
    if data["gradients"] != training.gradients(rows):
        raise ValueError("different gradient accounting")
    charges = []
    for i, p in sorted(plans.items()):
        d = managed.evidence(i)["data"]
        charges.append(
            dict(
                job(i, p),
                **report.select(
                    d,
                    "applied",
                    "reason",
                    "paused",
                    "checkpoint",
                    "chain",
                    "replayed",
                    "saves",
                    "health",
                ),
            )
        )
    stats = summarize(rows, sum(r["seconds"] for r in charges))
    totals = state["progress"]["exposure"]
    start = source.state["progress"]["exposure"]["natural"]
    natural = audit.natural(corpus, start, totals["natural"], verify_idle)
    terms = [concentration.terms(r) for r in rows if r["stream"] == "event"]
    return dict(
        checkpoint=state["identity"],
        previous=state["parent"],
        next=state["next"],
        tensors=state["tensors"],
        applied=reported["identity"],
        lineage=reported["run"],
        update=state["update"],
        chain=state["chain"],
        material=schedule(rows, data, reported, state),
        attempts=charges,
        gradients=data["gradients"],
        concentration=concentration.summarize(dict(elementary=rows))["elementary"],
        **activity(rows),
        objective={k: fmean(v[k] for v in terms) for k in terms[0]},
        mean_event_loss=fmean(r["loss"] for r in rows if r["stream"] == "event"),
        total=totals["natural"],
        natural=natural,
        **stats,
    )


def retained_facts(before, after):
    """Match one-instruction program digests on the two signed development reviews."""
    # A record request displays two facts, then the new value at address 2.
    # Resolve only exact digests for the bounded one-instruction, literal-only cases.
    choices = {
        fingerprint([[op, a, b]]): (op, a, b)
        for op in range(2, 8)
        for a in range(3)
        for b in range(3)
    }
    if len(choices) != 54:
        raise ValueError("ambiguous address dictionary")

    def facts(g):
        items = {(r["member"], r["condition"]): r for r in g["rows"]}
        base = items["base", "autonomous"]
        edit = items["edit", "autonomous"]
        same = base["output"] == edit["output"]
        result = dict(
            repeated=same,
            latest_both=same and base["clean"],
            original_both=same and edit["clean"],
            both=base["clean"] and edit["clean"],
        )
        for member, expect in (("sum", 2), ("difference", 3)):
            first = items[member, "autonomous"]
            marked = items[member, "marker"]
            if not marked["valid"] or marked["tape"] not in choices:
                raise ValueError("unclassified record program")
            op, a, b = choices[marked["tape"]]
            tok, halt = marked["writer"]
            if (
                tok["chosen"] != op
                or tok["opcode"] != expect
                or halt["chosen"] != 0
                or tok["left" if expect == 2 else "right"]
                != ((a if expect == 2 else b) == 2)
                or (first["called"] and first["tape"] != marked["tape"])
            ):
                raise ValueError("program identity conflicts with recorded decisions")
            result.update(
                {
                    member + "_" + k: bool(v)
                    for k, v in dict(
                        called=first["called"],
                        joint=first["robust"] and first["exact"],
                        opcode=op == expect,
                        multiply=op == 4,
                        duplicate=a == b,
                        updated=2 in (a, b),
                        ordered=tok["left"] and tok["right"],
                        marked=marked["robust"] and marked["exact"],
                        verified=items[member, "verified"]["exact"],
                    ).items()
                }
            )
        return result

    # The endpoint comparison already validated both records. Require identical roots here too.
    cells = {}
    for u, v in zip(before["roots"], after["roots"], strict=True):
        if any(u[k] != v[k] for k in ("family", "index", "scenario", "requests")):
            raise ValueError("different repeated facts")
        if u["family"] != "records":
            continue
        left, right = facts(u), facts(v)
        for k, w in left.items():
            cells.setdefault(k, []).append((int(w), int(right[k])))
    out = {}
    for k, values in cells.items():
        if len(values) != 64:
            raise ValueError("incomplete record comparison")
        paired = standard.clustered(
            {"records": [(b - a, 1) for a, b in values]}, ["records-retention", k]
        )
        out[k] = dict(
            before=sum(a for a, b in values),
            after=sum(b for a, b in values),
            paired=paired,
        )
    return out


def verify_facts(data, before, after, patterns_before, patterns_after):
    for cell in data.values():
        a, b, p = cell["before"], cell["after"], cell["paired"]
        check_pair(p, (b - a) / 64, 64)
        if (
            not 0 <= a <= 64
            or not 0 <= b <= 64
            or p["presentations"] != 64
            or p["gains"] - p["losses"] != b - a
            or p["losses"] > a
            or p["gains"] > 64 - a
        ):
            raise ValueError("unreconciled record transitions")
    for key, stats, patterns_ in (
        ("before", before, patterns_before),
        ("after", after, patterns_after),
    ):
        c = {k: v[key] for k, v in data.items()}
        if (
            c["repeated"] != patterns_["records"]["identical"]
            or c["both"] != patterns_["records"]["correct"]
            or c["latest_both"] + c["original_both"] > c["repeated"]
        ):
            raise ValueError("record answer equality mismatch")
        for member in ("sum", "difference"):
            d = stats["temporal_and_state"]["records/" + member]
            if (
                c[member + "_called"] != d["called"]
                or c[member + "_joint"] != d["supported_exact"]
                or c[member + "_ordered"] > c[member + "_updated"]
                or c[member + "_opcode"] + c[member + "_multiply"] > 64
                or c[member + "_joint"] > c[member + "_marked"]
                or c[member + "_duplicate"] + c[member + "_ordered"] > 64
            ):
                raise ValueError("changed record result or literal role")


def evaluate(done, refs, source, trail, promoted):
    """Recompute both decisions and all paired comparisons on authenticated outcomes."""
    i = done["review-elementary"]
    p = managed.ticket(i)
    d = managed.evidence(i)["data"]
    state = trail.state
    ledger = dict(ledger=i, decision=p["identity"])
    path = stage.folder()
    if (
        p["job"] != "review-elementary"
        or p["promotion"] != promoted["identity"]
        or p["boundary"] != trail.describe()
        or p["start"] != p["end"]
        or p["updates"]
        or d["verified"] != state["identity"]
        or d["chain"] != state["chain"]
        or inspect(
            path / "pins" / "overnight",
            source.config,
            source.run,
            expected=state["identity"],
        )
        != state
    ):
        raise ValueError("review must bind the final verified training pin")
    record = check(read_json(path / "reviews" / (d["review"] + ".json")), d["review"])
    validate(record)
    verify_scope(record, p["review"])
    sample = check(read_json(path / "focused" / f"{i}.json"), d["focused_receipt"])
    saved = check(read_json(managed.home() / "progress" / f"{i}.json"))
    if (
        record["binding"] != dict(binding(source.run, state), **ledger)
        or sample["review"] != record["identity"]
        or sample["focus"] != d["focus"]
        or any(any(v[k] != val for k, val in ledger.items()) for v in (sample, saved))
        or saved["checkpoint"] != state["identity"]
        or saved["completed"] != d["costs"]
    ):
        raise ValueError("changed reviewed endpoint or focused panel")
    audit.validate_focus(d["focus"], study.prior())
    retained = d["foundation_retention"]
    trial = audit.verify_decision(
        record, d["focus"], retained, refs["parent"].review, refs["control"].review
    )
    old = managed.evidence(done["review-repair"])["data"]["focus"]
    if (
        trial != d["standard"]
        or gates(record, 1, source.review) != d["longitudinal"]
        or d["in_band"]
        != trail.progress.cursor.in_band(source.config, source.run["targets"])
        or d["focus_delta"] != supplement.focus_pairs(old, d["focus"])
    ):
        raise ValueError("changed longitudinal or foundation verdict")
    for name, other in dict(refs, corrected=source).items():
        if d["paired"][name] != standard.paired(other.review, record):
            raise ValueError("different matched groups or paired statistics")
    base = check(read_json(release.branch() / "periodic" / "407-25351.json"))["review"]
    validate(base)
    return dict(
        receipt=job(i, p),
        **report.select(record, "panel", "protocol", "documents_id"),
        **report.select(
            d,
            "longitudinal",
            "in_band",
            "paired",
            "focus_delta",
            "focused_receipt",
            "costs",
            "standard",
        ),
        decision=report.select(
            retained,
            "checks",
            "passed",
            "official",
            "verified_long",
            "joint_per_scenario",
        ),
        health=health_sample(record, base),
        focus=report.focus(d["focus"]),
        patterns=patterns.summarize(record),
        records=retained_facts(source.review, record),
        transitions={
            k: progress.transitions(other.review, record)
            for k, other in dict(refs, corrected=source).items()
        },
    )


def verify_idle():
    if locked(artifact_home() / "compute.lock"):
        raise RuntimeError("wait for compute release")


def collect(cert, reported):
    verify_idle()
    done = managed.history(entries())[2]
    if "review-elementary" not in done:
        raise ValueError("review must be closed")
    if cert != promotion.collect() or reported != progress.collect(cert):
        raise ValueError("stage aggregate differs from signed evidence")
    refs, corpus, archive = endpoint.matched()
    source, _, initial, acceptance = stage.admission(refs, archive, done)
    trail, promoted, plans = stage.load(source, initial, acceptance, done)
    result = sign(
        dict(
            version=VERSION,
            training=applied(plans, trail, source, corpus, done, reported),
            **evaluate(done, refs, source, trail, promoted),
        )
    )
    verify_idle()
    return result


def verify_cost(x, ledger, name):
    row = ledger.get(x["ledger"])
    if (
        not row
        or x["job"] != row["job"]
        or row["job"] != name
        or row["outcome"] != "completed"
        or any(row[k] != x[k] for k in ("revision", "decision", "result", "seconds"))
        or not all(SHA.fullmatch(x[k]) for k in ("receipt", "restore", "initial"))
        or not 0 < x["peak"] <= 11 * 2**30
        or not 0 < x["seconds"] <= row["cap"]
    ):
        raise ValueError("unmatched elementary cost")
    s = x["storage"]
    if (
        s["base"] != 41843545600
        or not s["base"] <= s["project_cap"] <= s["reserved_ceiling"]
        or s["reserved_ceiling"] != s["base"] + s["additional_forecast"]
        or s["additional_forecast"] > 4 * 2**30
        or s["physical_floor"] != 15 * 2**30
        or s["temporary"] != 2 * 2**30
    ):
        raise ValueError("changed stage storage allocation")


def verify_natural(train, old):
    a = train["natural"]
    length = train["counts"]["natural"]
    if (
        any(a[k] != old[k] for k in ("domains", "dev", "documents", "targets"))
        or a["remaining"] != old["remaining"] - length
        or a["remaining"] + train["total"] != a["targets"]
        or set(a["windows"]) != set(old["windows"])
    ):
        raise ValueError("changed packed corpus")
    for name, window in a["windows"].items():
        width = a["remaining"] if name == "remaining" else length
        if (
            set(window) != set(a["domains"])
            or sum(x["targets"] for x in window.values()) != width
        ):
            raise ValueError("incomplete text interval")
        for k, v in window.items():
            n = v["targets"]
            if (
                not 0 < v["groups"] <= v["documents"] <= n
                or not 1 <= v["effective_groups"] <= v["groups"]
                or not 0
                < v["max_document"]
                <= v["max_group"]
                <= v["top5"]
                <= min(n, 5 * v["max_group"])
                or not 0 <= v["end_gap"] <= v["longest_gap"] <= width - n
                or a["windows"]["matched"][k]["targets"]
                + a["windows"]["remaining"][k]["targets"]
                != old["windows"]["remaining"][k]["targets"]
            ):
                raise ValueError("unreconciled domain exposure")


def verify_training(train, reported, cert, base, ledger):
    k = train["counts"]
    cursor = Cursor(**reported["cursor"])
    cfg = recipe.config()
    n = train["updates"]
    m = train["material"]
    runs = train["attempts"]
    if (
        train["applied"] != reported["identity"]
        or train["chain"] != reported["chain"]
        or train["checkpoint"] != reported["publications"][-1]["state"]
        or train["previous"] != reported["publications"][-2]["state"]
        or train["update"] != reported["update"]
        or train["update"] != stage.BASE + n
        or train["lineage"] != cert["acceptance"]["source"]["lineage"]
        or train["total"] != cursor.text_steps * 4096
        or cursor.in_band(cfg, cert["acceptance"]["targets"])
        or set(train["tensors"]) != {"model", "optimizer"}
        or any(
            not SHA.fullmatch(v) or v == cert["acceptance"]["source"]["tensors"][key]
            for key, v in train["tensors"].items()
        )
        or train["next"]["schedule"] != list(cursor.next(cfg))
        or not isfinite(train["next"]["loss"])
        or train["next"]["fraction"] != 1.0
        or not all(
            SHA.fullmatch(v)
            for v in (train["next"]["work"], m["work_digest"], m["event_digest"])
        )
        or any(reported["counts"][key] != v for key, v in k.items())
        or any(
            v != reported["counts"].get("sign/" + s, 0)
            for s, v in train["signs"].items()
        )
        or train["widths"]
        != [reported["counts"].get(f"length/{w}", 0) for w in range(1, 7)]
        or sum(train["widths"]) != sum(train["signs"].values())
        or not 0
        <= m["reserved_replacements"]
        <= cert["planned"]["reserved_replacements"]
        or any(
            v > cert["planned"]["signs"].get(key, 0) for key, v in m["signs"].items()
        )
        or len(runs) != len(reported["owners"])
        or not runs
        or runs[-1]["checkpoint"] != train["checkpoint"]
        or runs[-1]["chain"] != train["chain"]
        or train["seconds"] != sum(j["seconds"] for j in runs)
        or not isclose(train["charged_rate"] * train["seconds"], k["natural"])
        or not isclose(
            train["synchronized_rate"] * train["synchronized_seconds"], k["natural"]
        )
        or not 0 < train["synchronized_seconds"] <= train["seconds"]
    ):
        raise ValueError("changed elementary training summary")
    for j, owner in zip(runs, reported["owners"], strict=True):
        verify_cost(j, ledger, "train-elementary")
        if any(
            j[key] != owner[key]
            for key in (
                "ledger",
                "revision",
                "initial",
                "decision",
                "restore",
                "start",
                "storage",
            )
        ) or j["paused"] != (j["applied"] != stage.END):
            raise ValueError("unpaired continuation cost")
    if [u for j in runs for u, _ in j["saves"]] != [
        v["update"] for v in reported["publications"]
    ] or [u for j in runs for u, _ in j["health"]] != [
        v["sample"]["update"] for v in reported["checks"]
    ]:
        raise ValueError("changed published or validated steps")
    promotion.verify_signs(m["signs"], reported["counts"])
    verify_natural(train, base["natural"])
    expected = Cursor(**cert["acceptance"]["cursor"])
    depths = Counter()
    for _ in range(n):
        stream, _, depth = expected.next(cfg)
        depths[f"{stream}/{depth}"] += 1
        expected = expected.applied(cfg)
    if m["depths"] != depths or expected != cursor:
        raise ValueError("changed native depth allocation")
    blocks = reported["blocks"]
    terms = train["objective"]
    if (
        set(terms) != {"routing", "reply", "fields", "places"}
        or not isclose(
            sum(terms.values()), train["mean_event_loss"], abs_tol=1e-6, rel_tol=2e-6
        )
        or not isclose(
            sum(v["times"]["synchronized_seconds"] for v in train["streams"].values()),
            train["synchronized_seconds"],
            rel_tol=1e-10,
        )
        or sum(x["synchronized_seconds"] for x in blocks)
        > train["synchronized_seconds"] + 1e-7
        or sum(x["nll"] * 360 * 4096 for x in blocks)
        > train["streams"]["text"]["losses"]["natural"]["nll"] * k["natural"] + 1e-5
    ):
        raise ValueError("changed training objective or timing")
    # Elementary calls have exactly one binary instruction and a supervised halt.
    # The call marker is supervised only when the writer must produce the program.
    calls = k["calls"]
    labels = {
        "text": dict(natural=k["natural"]),
        "event": dict(
            **report.select(k, "routing", "places", "fields", "assistant"),
            opcode=2 * calls,
            left=calls,
            right=calls,
            marker=calls,
            direct=k["assistant"] - calls - k["places"],
            returned=k["places"],
            termination=k["rows"],
        ),
    }
    for stream, steps in (("text", n - n // 10), ("event", n // 10)):
        g = train["gradients"][stream]
        s = train["streams"][stream]
        concentration.verify_stream(
            stream,
            train["concentration"][stream],
            g,
            (
                s["losses"]["natural"]["nll"]
                if stream == "text"
                else train["mean_event_loss"]
            ),
        )
        complete = sum(v["streams"][stream] for v in blocks)
        clips = sum(v["clipped"][stream] for v in blocks)
        if (
            s["steps"] != steps
            or g["n"] != steps
            or g["pre"] != s["global_norm"]
            or g["multiplier"] != s["multiplier"]
            or g["clipped"] != s["clipped"]
            or not clips <= g["clipped"] <= clips + steps - complete
            or g["post"]["p90"] > 1.000001
            or not isclose(
                sum(v["mean_squared_share"] for v in g["components"].values()),
                1,
                rel_tol=2e-5,
            )
            or g["labels"] != labels[stream]
            or {key: v["count"] for key, v in s["losses"].items()} != labels[stream]
        ):
            raise ValueError("inconsistent stream statistics")
    prior = aggregate("repair-training")
    movements = train["relative_event_movement"]
    recorded = [
        stage.BASE + (j + 1) * 10
        for j in range(n // 10)
        if (cursor.start_event + j) % 32 == 0
    ]
    silent = train["zero_selector"]
    components = train["gradients"]["event"]["components"]
    if (
        train["movement_schedule"] != fingerprint(recorded)
        or set(movements) != set(prior["relative_event_movement"])
        or any(
            s["n"] != len(recorded) or not 0 <= s["median"] < float("inf")
            for s in movements.values()
        )
        or not components["reader"]["nonzero"] <= train["reader_batches"] <= n // 10
        or not train["writer_batches"] <= train["reader_batches"]
        or not sum(b["writer_batches"] for b in blocks)
        <= train["writer_batches"]
        <= sum(b["writer_batches"] for b in blocks) + reported["tail"] // 10
        or components["selector"]["nonzero"] + silent["batches"]
        != train["writer_batches"]
        or not 0 <= silent["zero_addresses"] <= silent["batches"]
        or not 0
        <= silent["live_writer"]
        <= min(silent["batches"], components["writer"]["nonzero"])
        or not 0 <= silent["max_blend"] < float("inf")
        or (not silent["batches"] and silent["max_blend"])
    ):
        raise ValueError("changed gradient supervision or observation schedule")
    for key, v in train["gradients"]["event"]["components"].items():
        observed = sum(b["event_nonzero"][key] for b in blocks)
        if not observed <= v["nonzero"] <= observed + reported["tail"] // 10 or (
            key in ("selector", "blend", "writer")
            and v["nonzero"] > train["writer_batches"]
        ):
            raise ValueError("event gradient activity changed")


def elementary_gates(trial, paired):
    """Check the native elementary thresholds separately from stage zero and exposure."""
    minimum = minimums(1)
    flags = trial["official"]["criteria"].copy()
    flags.update(
        {k: trial["primary"][k]["hits"] >= limit for k, limit in minimum.items()}
    )
    flags["substitution_lengths"] = (
        trial["competency"]["substitution"]["lengths_solved"] >= 3
    )
    for domain in ("pooled", "python"):
        flags[domain + "_retention"] = (
            paired["language"][domain]["pooled_relative"] <= 0.02
        )
    passed = all(flags.values())
    return dict(criteria=flags, minimum=minimum, passed=passed, eligible=passed)


def verify(x, cert, reported):
    check(x)
    promotion.verify(cert)
    progress.verify(reported, cert)
    costs = check(aggregate("accounting"))
    ledger = {r["id"]: r for r in costs["charges"]}
    base = aggregate("matched")
    correction = aggregate("repair-result")
    train = x["training"]
    review = x["receipt"]
    trial = x["standard"]
    verify_training(train, reported, cert, base, ledger)
    verify_cost(review, ledger, "review-elementary")
    refs = dict(base["standard"], corrected=correction["standard"])
    if (
        x["version"] != VERSION
        or x["protocol"] != Review().identity
        or x["panel"] != correction["panel"]
        or x["documents_id"] != correction["documents"]
        or review["ledger"] <= train["attempts"][-1]["ledger"]
        or review["start"] != train["update"]
        or review["initial"] != train["checkpoint"]
        or trial["checkpoint"] != train["checkpoint"]
        or trial["update"] != train["update"]
        or not SHA.fullmatch(x["focused_receipt"])
        or x["in_band"] is not False
        or x["health"]["update"] != train["update"]
        or set(x["costs"])
        != {"pinned", "material", "standard", "focused", "decision", "paired"}
        or not 0 < max(x["costs"].values()) < review["seconds"]
        or set(x["paired"]) != set(refs)
        or set(x["transitions"]) != set(refs)
        or set(x["focus"]) != set(x["focus_delta"])
        or set(x["focus"]) != set(correction["focus"])
    ):
        raise ValueError("changed reviewed boundary or reference panel")
    report.verify_standard(trial)
    report.verify_companion(trial, dict(x, native_focus=base["native_focus"]))
    patterns.verify(x["patterns"], trial)
    verify_facts(
        x["records"],
        correction["standard"],
        trial,
        correction["patterns"]["corrected"],
        x["patterns"],
    )
    for name, before in refs.items():
        compare(before, trial, x["paired"][name])
        progress.verify_transitions(
            x["transitions"][name], before["counts"]["total"], trial["counts"]["total"]
        )
        if name in ("parent", "control"):
            delta = (
                trial["counts"]["total"]["joint"] - before["counts"]["total"]["joint"]
            )
            check_pair(
                x["decision"]["joint_per_scenario"][name],
                delta / 768,
                768,
                scenario=True,
            )
    for task, v in x["focus"].items():
        c = v["counts"]
        old = correction["focus"][task]["counts"]
        if not (
            0 <= c["pairs"] <= min(c["clean"], c["joint"])
            and c["joint"]
            <= c["supported"]
            <= c["valid"]
            <= c["required_call"]
            <= old["n"]
        ):
            raise ValueError("inconsistent focus outcomes")
        check_pair(
            x["focus_delta"][task], (c["pairs"] - old["pairs"]) / old["n"], v["groups"]
        )
    if x["longitudinal"] != elementary_gates(trial, x["paired"]["corrected"]):
        raise ValueError("changed longitudinal predicates")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--private", action="store_true")
    args = cli.parse_args()
    cert = aggregate("promotion")
    reported = aggregate("elementary-progress")
    if args.private:
        with exclusive(run_path() / "run.lock"):
            x = collect(cert, reported)
    else:
        x = aggregate("elementary-result")
    verify(x, cert, reported)
    print(
        json.dumps(
            (
                x
                if args.private
                else report.select(x, "identity", "in_band", "longitudinal")
            ),
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
