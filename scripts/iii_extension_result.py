"""Reconcile the completed elementary extension and export allowlisted aggregates only."""

import argparse
from datetime import datetime
import json
from math import isclose

from cahokia.campaign import artifact_home, iii_budget
from cahokia.iii.accounting import budget, entries, exclusive
from cahokia.iii.admission import item, run_path
from cahokia.iii.artifacts import SHA, check, read_json, sign
from cahokia.iii.protocol import DRAWS, gates
from scripts.confluence_analysis import (
    elementary_progress,
    patterns,
    report as native,
    standard,
    supplement,
)
from scripts.confluence_analysis.repair_result import check_pair, compare
from scripts.retention import (
    book,
    contrast,
    custody as c,
    development as dev,
    diagnostics,
    extension as ext,
    judgment,
    panels,
    result,
)
from scripts import iii_extension_analysis as analysis, iii_extension_report as training
from scripts.iii_extension_report import select

NAME = "iii-extension-result"
FIGURES = training.FIGURES


def prior():
    """Root references for all three incoming panels in the signed decision through 445."""
    h = ext.handoff()
    previous = check(dev.publication(result.NAME), h["decision_record"])
    refs = previous["panels"]

    def load(panel):
        return check(dev.publication(panels.name(panel, "candidate")), refs[panel + "-candidate"])

    return (
        previous,
        check(dev.publication(dev.NAME), refs["review"]),
        load("probe"),
        load("transfer"),
    )


def collect():
    ledger = entries()
    # The authenticated extension closed at 449. Later experiments own their own rows.
    rows = [r for r in ledger if r["id"] <= 449]
    window = check(read_json(ext.folder() / "window.json"), training.WINDOW)
    if any(v["finish_utc"] is None for v in ledger) or window != ext.authority(
        training.UTC_START, training.REVISION, c.sources()
    ):
        raise PermissionError("closed, unchanged extension required")
    ctx = ext.original(rows)
    ext.replay(ctx, rows, window)
    i = ctx.history.done.get("review")
    if i is None or i != rows[-1]["id"] or ctx.trail.pending:
        raise ValueError("final review required")
    p = ext.ticket(i)
    obj = ext.evidence(i, p)
    out = obj["data"]
    measured = out["development"]
    state = ctx.trail.state
    train = training.verify(dev.publication(training.NAME))
    if (
        train["update"] != ext.END
        or train["checkpoint"] != state["identity"]
        or state["chain"] != train["chain"]
        or state["next"] != p["boundary"]["next"]
        or state["tensors"] != p["boundary"]["tensors"]
        or any(
            v != train["streams"][k][field]
            for k, item_ in measured["gradients"].items()
            for field, v in item_.items()
        )
    ):
        raise ValueError("different durable training or assessment evidence")

    def panel(folder, digest):
        return check(read_json(item(ctx.folder / folder, digest)), digest)

    actual = panel("reviews", measured["review"])
    held = panel("transfer", out["transfer_review"])
    done = ctx.matched.history.done
    ref = ctx.parent.review
    t = done["transfer-candidate"]
    held_ref = diagnostics.transfer_record(book.ticket(t), t, ctx.parent, book.evidence(t)["data"])
    probes = book.evidence(done["probe-candidate"])["data"]
    history = book.evidence(done["contrast-candidate"])["data"]
    focus = book.evidence(done["review"])["data"]["focus"]
    if (
        standard.summarize(actual) != measured["standard"]
        or gates(actual, 1, ctx.matched.origin.review) != measured["longitudinal"]
        or patterns.summarize(actual) != measured["patterns"]
        or standard.paired(ref, actual) != out["matched"]
        or standard.paired_transfer(held_ref, held) != out["held_change"]
        or contrast.summarize(history["records"]) != history["summary"]
        or history["swapped"] != out["contrasts"]["swapped"]
        or {g["scenario"] for g in actual["roots"]} & {g["scenario"] for g in held["roots"]}
    ):
        raise ValueError("failed independent assessment replay")
    new = dict(
        **select(
            measured,
            "longitudinal",
            "standard",
            "patterns",
            "paired",
            "transitions",
            "records",
            "focus_delta",
        ),
        **select(actual, "protocol", "panel", "documents_id"),
        layout=dev.layout(actual, "development"),
        focus=native.focus(measured["focus"]),
        decision=select(
            measured["companion"],
            "checks",
            "passed",
            "official",
            "verified_long",
            "joint_per_scenario",
        ),
    )
    transfer = dict(
        standard=out["transfer"],
        patterns=patterns.summarize(held),
        layout=dev.layout(held, "transfer"),
        **select(held, "panel", "documents_id", "protocol"),
    )
    change = dict(
        standard=out["matched"],
        transfer=out["held_change"],
        records=judgment.records(ref, actual),
        focus=supplement.focus_pairs(focus, measured["focus"]),
        transitions=elementary_progress.transitions(ref, actual),
        states=judgment.paired_states(probes["state"], out["state"]),
        display=analysis.display_pairs(history, out["contrasts"]),
        arithmetic=analysis.crossed_pairs(probes["observations"], out["observations"]),
    )
    diagnoses = {}
    for name, old, current in (("standard", ref, actual), ("transfer", held_ref, held)):
        diagnoses[name] = dict(
            before=dict(analysis.profile(old), routing=training.routing(old["roots"])),
            after=dict(analysis.profile(current), routing=training.routing(current["roots"])),
            changes=analysis.compare(old, current),
        )
    states = {split: judgment.state_counts(v) for split, v in out["state"].items()}
    charges = []
    for r in rows:
        j = r["id"]
        if j <= ext.TAIL:
            continue
        ticket = ext.ticket(j)
        charges.append(
            dict(
                ledger=r,
                decision=ticket["identity"],
                cap=ticket["seconds"],
                job=ticket["job"],
                evidence=ctx.history.chain[str(j)],
            )
        )
    receipt = check(read_json(ctx.folder / "receipts" / f"{i}.json"))
    if entries() != ledger:
        raise RuntimeError("campaign changed during replay")
    return sign(
        c.wire(
            dict(
                version=NAME,
                window=training.WINDOW,
                revision=training.REVISION,
                training=train["identity"],
                run=p["run"],
                source=p["origin"],
                checkpoint=state["identity"],
                previous=state["parent"],
                next=state["next"],
                tensors=state["tensors"],
                chain=state["chain"],
                composition=False,
                review=receipt["identity"],
                restore=out["restore"],
                device=out["device"],
                peak=out["memory"]["peak"],
                resources=select(
                    obj["resources"],
                    "thermal_warning",
                    "swap_used_mib",
                    "memory_free_percent",
                    "free_disk_gib",
                    "on_ac",
                ),
                storage=p["storage"],
                charges=charges,
                after=budget(rows),
                development=new,
                transfer=transfer,
                arithmetic=out["arithmetic"],
                state=states,
                contrasts=out["contrasts"]["summary"],
                swapped=history["swapped"],
                paired=change,
                diagnostics=diagnoses,
                draws=DRAWS,
                retention=analysis.prior_checks(
                    new, transfer["standard"], states, out["arithmetic"]
                ),
            )
        )
    )


def accounting(x, t, previous):
    records = x["charges"]
    if len(records) <= len(t["attempts"]):
        raise ValueError("missing review")
    rows = [a["ledger"] for a in records]
    last = rows[-1]
    cost = iii_budget(rows)
    finished = datetime.fromisoformat(last["finish_utc"]).timestamp()
    residual = ext.account(
        rows, dict(start=t["start"], deadline=t["deadline"], active=t["active_limit"]), finished
    )
    receipt = sign(
        dict(
            ledger=last["id"],
            decision=records[-1]["decision"],
            result=records[-1]["evidence"],
            seconds=last["seconds"],
            finished=last["finish_utc"],
        )
    )
    restored = sign(
        dict(
            ledger=last["id"],
            decision=records[-1]["decision"],
            run=x["run"],
            checkpoint=x["checkpoint"],
            tensors=x["tensors"],
            proof=x["next"],
        )
    )
    if (
        x["after"]["tail"] != last["id"]
        or x["restore"] != restored["identity"]
        or residual["left"] < 0
        or last["outcome"] != "completed"
        or records[-1]["job"] != "review"
        or receipt["identity"] != x["review"]
        or not isclose(cost["broad_seconds"], t["charged"])
        or not 0 < x["peak"] <= 11 * 2**30
    ):
        raise ValueError("unmatched extension charge")
    for j, a in enumerate(records):
        r = rows[j]
        kind = "train" if j < len(t["attempts"]) else "review"
        spec = ext.JOBS[kind]
        if (
            a["job"] != kind
            or r["phase"] != spec.phase
            or not 120 <= a["cap"] <= spec.cap
            or not SHA.fullmatch(a["evidence"])
            or r["outcome"] not in ("completed", "failed", "interrupted")
            or r["outcome"] == "completed"
            and r["seconds"] > a["cap"]
        ):
            raise ValueError("inconsistent job")
        if kind == "train":
            b = t["attempts"][j]
            if (
                b["decision"] != a["decision"]
                or b["closure"]["charged"] != r["seconds"]
                or b["closure"]["receipt"] != a["evidence"]
                or b["ledger"] != r["id"]
            ):
                raise ValueError("inconsistent training receipt")
    for pool in ("broad", "other"):
        key = pool + "_remaining_seconds"
        if not isclose(
            previous["after"][key] - cost[pool + "_seconds"], x["after"][key], abs_tol=1e-6
        ):
            raise ValueError("changed campaign balance")
    return dict(
        charged=cost["ledger_seconds"],
        elapsed=finished - t["start"],
        assessment=cost["other_seconds"],
        active_left=residual["left"],
        elapsed_left=residual["elapsed_left"],
    )


def verify_analysis(profile, record):
    c = record["counts"]["family"]
    direct = profile["direct"]
    total = record["counts"]["total"]
    false_binding = c["binding"]["false"]
    training.check_routing(
        profile["routing"],
        (256, 960, 1408),
        (false_binding, total["false"] - false_binding, total["called"]),
    )
    if (
        any(key.split("/")[0] not in c for key in direct)
        or any(
            not 0 <= v["clean"] <= v["n"] - v["false"] <= v["n"]
            or not v["clean"] <= v["stopped"] <= v["n"]
            for v in direct.values()
        )
        or sum(v["stopped"] for v in direct.values())
        != record["conditions"]["direct"]["terminated"]
    ):
        raise ValueError("inconsistent direct controls")
    for family, total in c.items():
        members = [v for k, v in direct.items() if k.split("/")[0] == family]
        if family == "echo" and not members:
            continue  # supplied returns only
        if any(
            sum(v[k] for v in members) != total[field]
            for k, field in (("n", "direct"), ("false", "false"), ("clean", "clean"))
        ):
            raise ValueError("changed direct family")
    if set(profile["pipeline"]) != {k for k, v in c.items() if v.get("required")}:
        raise ValueError("missing required family")
    if set(profile["numerical"]) != set(record["numeric"]):
        raise ValueError("missing numerical condition")
    for family, outcomes in profile["pipeline"].items():
        total = c[family]
        if (
            sum(outcomes.values()) != total["required"]
            or outcomes.get("success", 0) != total.get("joint", 0)
            or outcomes.get("declined", 0) != total["required"] - total["called"]
            or outcomes.get("reader", 0) + total.get("joint", 0) != total.get("supported", 0)
        ):
            raise ValueError("changed failure accounting")
    malformed = profile["malformed"]
    if sum(sum(cells.values()) for cells in malformed.values()) != record["numeric"]["required"][
        "all"
    ]["malformed"] or any(
        not 0 <= n <= profile["pipeline"][k][reason]
        for k, cells in malformed.items()
        for reason, n in cells.items()
    ):
        raise ValueError("unreconciled malformed outcomes")
    for k in ("sum", "difference"):
        slots = profile["addresses"][k]
        called = record["temporal_and_state"]["records/" + k]["called"]
        if (
            sum(slots.values()) != 64
            or slots.get("declined", 0) != 64 - called
            or min(slots.values()) < 0
        ):
            raise ValueError("unreconciled record addresses")
    z = profile["conditional"]
    if (
        z["n"] != 64
        or z["clean"] != c["conditional"]["clean"]
        or z["condition_true"] + z["condition_false"] != z["clean"]
        or not 2 * (z["then_only"] + z["else_only"]) <= z["constant_clean"] <= 2 * z["constant"]
        or z["constant_clean"] > z["clean"]
    ):
        raise ValueError("inconsistent branch summary")
    for kind, val in profile["numerical"].items():
        native_counts = record["numeric"][kind]["all"]
        if (
            sum(val.values()) != native_counts["n"]
            or val.get("malformed", 0) != native_counts["malformed"]
            or val.get("exact", 0) != native_counts["exact"]
        ):
            raise ValueError("inconsistent decimal output")
    for key, v in profile["programs"].items():
        s = v["section"]
        family, mode, *member = key.split("/")
        expected = 64 if member else c[family]["required"]
        covered = expected if mode == "marker" else s["calls"]
        if (
            s["n"] != expected
            or s.get("invoked", 0) != covered
            or sum(v["first_opcode"].values()) != covered
        ):
            raise ValueError("different program coverage")
        if (
            not member
            and mode == "required"
            and any(
                s[a] != c[family][b]
                for a, b in (
                    ("calls", "called"),
                    ("valid", "valid"),
                    ("supported", "supported"),
                    ("supported_exact", "joint"),
                )
            )
        ):
            raise ValueError("inconsistent autonomous execution counts")
        written = s.get("invoked", 0)
        if (
            sum(v["lengths"].get(k, 0) for k in ("short", "same", "long")) != written
            or sum(v["first_mismatch"].values()) != written
            or v["positions"].get("1", {}).get("instruction", 0) != s.get("instruction", 0)
        ):
            raise ValueError("inconsistent program accounting")


def verify_panels(x, previous, probe, transfer):
    t = x["development"]["standard"]
    reference = probe["summary"]["arithmetic"]
    c = x["arithmetic"]
    if c["groups"] != 64 or set(c["counts"]) != set(reference["counts"]):
        raise ValueError("different arithmetic support")
    for key, old in reference["counts"].items():
        new = c["counts"][key]
        if (
            set(new) != set(old)
            or new["n"] != old["n"]
            or any(not 0 <= v <= new["n"] for v in new.values())
            or (
                "supported" in old
                and not new["supported_exact"] <= new["supported"] <= new["valid"]
            )
            or ("exact" in old and new["exact"] > new["terminated"])
        ):
            raise ValueError("invalid crossed counts")
    for mode, limit in supplement.EXPECTED.items():
        stat = mode + "/all"
        k = "exact" if mode in ("verified", "opposite") else "supported_exact"
        if c["counts"][stat]["n"] != limit:
            raise ValueError("different crossed denominator")
        for size in ("all", "short", "long", "1", "2", "3", "4", "5", "6"):
            keys = (
                [stat]
                if size == "all"
                else [mode + "/width/" + v for v in {"short": "1234", "long": "56"}.get(size, size)]
            )
            n = sum(c["counts"][q]["n"] for q in keys)
            difference = sum(c["counts"][q][k] - reference["counts"][q][k] for q in keys)
            pair = x["paired"]["arithmetic"][mode + "/" + size]
            if (
                pair["presentations"] != n
                or not 1 <= pair["n"] <= 64
                or (size == "all" and pair["n"] != 64)
            ):
                raise ValueError("invalid crossed pair count")
            check_pair(pair, difference / n, pair["n"])
    for split in ("development", "transfer"):
        old = probe["state"][split]
        new = x["state"][split]
        if new["n"] != 256 or not 0 <= new["all_four"] <= new["both_current"] <= 64:
            raise ValueError("unmatched state questions")
        for k, cell in x["paired"]["states"][split].items():
            verify_single(cell, old[k], new[k])
    challenge = previous["followup"]["candidate"]
    if x["swapped"] != challenge["swapped"]:
        raise ValueError("changed display intervention")
    old = challenge["summary"]["display"]
    display = x["contrasts"]["display"]
    for name in ("base", "edit", "sum", "difference"):
        z = display[name]
        v = t["temporal_and_state"]["records/" + name]
        if (
            z["n"] != 64
            or z["original"] != v["clean"] + v["supported_exact"]
            or z["both"] + z["original_only"] != z["original"]
            or z["both"] + z["swapped_only"] != z["swapped"]
            or z["both"] + z["original_only"] + z["swapped_only"] > 64
        ):
            raise ValueError("unbalanced display intervention")
        for metric in (
            ("both",) if name in ("base", "edit") else ("both", "fixed_slots", "swapped_stale")
        ):
            verify_single(x["paired"]["display"][name + "/" + metric], old[name][metric], z[metric])
    for k, scope in select(
        transfer["scope"]["transfer"], "protocol", "panel", "documents_id"
    ).items():
        if x["transfer"][k] != scope:
            raise ValueError("changed transfer identity")


def verify_single(cell, old, new):
    if (cell["before"], cell["after"]) != (old, new):
        raise ValueError("different paired endpoints")
    p = cell["paired"]
    check_pair(p, (new - old) / 64, 64)
    if p["presentations"] != 64 or p["gains"] - p["losses"] != new - old:
        raise ValueError("unpaired roots")


def verify(record):
    x = check(record)
    t = training.verify(dev.publication(training.NAME))
    previous, incoming, probe, transfer = prior()
    a = x["development"]
    held = x["transfer"]
    to = x["paired"]
    if (
        x["version"] != NAME
        or x["training"] != t["identity"]
        or t["update"] != ext.END
        or x["window"] != training.WINDOW
        or x["revision"] != training.REVISION
        or x["run"] != t["lineage"]
        or x["checkpoint"] != t["checkpoint"]
        or x["chain"] != t["chain"]
        or x["source"] != t["origin"]
        or x["previous"] != t["publications"][-2]["state"]
        or any(not SHA.fullmatch(x["tensors"][k]) for k in ("model", "optimizer"))
        or x["composition"] is not False
        or x["draws"] != DRAWS
        or not ext.disk.PROJECT_BYTES <= x["storage"]["reserved_ceiling"] <= ext.disk.MAXIMUM
        or x["storage"]["physical_floor"] != ext.disk.FLOOR
        or x["storage"]["temporary"] != ext.disk.RESERVE
        or not SHA.fullmatch(x["restore"])
        or any(a[k] != incoming[k] for k in ("panel", "protocol", "documents_id"))
        or held["panel"] == a["panel"]
        or held["standard"]["language"] != a["standard"]["language"]
    ):
        raise ValueError("wrong endpoint or comparison")
    accounting(x, t, previous)
    refs = dev.references()
    dev.check_history(a, refs)
    for ref in ("elementary", "corrected"):
        dev.check_records(a["records"][ref], refs[ref], a["standard"])
    for name, baseline, outcome in (("standard", incoming, a), ("transfer", transfer, held)):
        v = outcome["standard"]
        before = baseline["standard"]
        if v["checkpoint"] != x["checkpoint"] or v["update"] != ext.END:
            raise ValueError("unbound evaluation endpoint")
        native.verify_denominators(v, 5689 if name == "standard" else 5696)
        patterns.verify(outcome["patterns"], v)
        dev.verify_layout(outcome["layout"], v)
        compare(before, v, to[name])
        group = x["diagnostics"][name]
        verify_analysis(group["before"], before)
        verify_analysis(group["after"], v)
        diff = group["changes"]
        numeric = diff["numeric_direct"]
        totals = [
            sum(
                f.get("clean", 0)
                for k, f in z["counts"]["family"].items()
                if k not in ("integrated", "time")
            )
            for z in (before, v)
        ]
        check_pair(numeric, (totals[1] - totals[0]) / 896, 336)
        if numeric["presentations"] != 896 or any(
            z["numeric"]["direct"]["all"]["n"] != 896 for z in (before, v)
        ):
            raise ValueError("different numeric control size")
        for side, q in (("before", baseline), ("after", outcome)):
            for k, slots in group[side]["addresses"].items():
                for stat, key in (("first_and_update", "02"), ("classified", None)):
                    n = (
                        sum(v for m, v in slots.items() if m not in ("other", "declined"))
                        if key is None
                        else slots.get(key, 0)
                    )
                    if n != sum(u[k + "_" + stat] for u in q["layout"].values()):
                        raise ValueError("changed classified program count")
        for side in ("gains", "losses"):
            if sum(diff[side].values()) != sum(
                m[side]
                for k, m in to[name]["by_family"].items()
                if k.endswith("/required/supported_exact")
            ):
                raise ValueError("different count of changed requests")
        for k, q in diff["paired"].items():
            family, kind = k.split("/")
            field = "joint" if kind == "required" else "clean"
            left, right = (r["counts"]["family"][family] for r in (before, v))
            check_pair(q, (right[field] - left[field]) / left[kind], q["n"])
            if q["presentations"] != left[kind] or q["n"] > 64:
                raise ValueError("different matched family size")
    support = [
        {k: v["n"] for k, v in group[side]["direct"].items()}
        for group in x["diagnostics"].values()
        for side in ("before", "after")
    ]
    if any(v != support[0] for v in support[1:]):
        raise ValueError("different direct control support")
    dev.check_records(to["records"], incoming["standard"], a["standard"])
    elementary_progress.verify_transitions(
        to["transitions"], incoming["standard"]["counts"]["total"], a["standard"]["counts"]["total"]
    )
    for name, group in a["focus"].items():
        change = group["counts"]["pairs"] - incoming["focus"][name]["counts"]["pairs"]
        check_pair(to["focus"][name], change / group["counts"]["n"], group["groups"])
    verify_panels(x, previous, probe, transfer)
    if x["retention"] != analysis.prior_checks(a, held["standard"], x["state"], x["arithmetic"]):
        raise ValueError("inconsistent retention thresholds")
    return x


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--private", action="store_true")
    opts = cli.parse_args()
    if opts.private:
        with exclusive(run_path() / "run.lock"), exclusive(artifact_home() / "compute.lock"):
            obj = collect()
    else:
        obj = dev.publication(NAME)
    print(json.dumps(verify(obj), separators=(",", ":"), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
