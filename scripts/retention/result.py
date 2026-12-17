"""Check the terminal verification against published denominators, ancestry and campaign charges."""

import argparse
from collections import Counter
from datetime import datetime
import json
from math import isclose

from cahokia.campaign import artifact_home, iii_budget
from cahokia.iii.accounting import entries, budget, exclusive
from cahokia.iii.admission import run_path
from cahokia.iii.config import fingerprint
from cahokia.iii.schedule import Cursor
from cahokia.iii.artifacts import check, read_json, SHA, sign

from scripts.confluence_analysis.repair_result import aggregate, compare, check_pair
from scripts.confluence_analysis import supplement
from . import (
    admission,
    amendment,
    book,
    contrast,
    custody as c,
    development as dev,
    panels,
    progress,
    report,
    runway,
    curriculum,
    trajectory,
)
from .development import publication

NAME = "iii-retention-result"


def inputs():
    d = dev.verify(publication(dev.NAME))
    p = {k: panels.verify(publication(panels.name("probe", k)), "probe", k, d) for k in panels.ARMS}
    t = {
        k: panels.verify(publication(panels.name("transfer", k)), "transfer", k, d)
        for k in panels.ARMS
    }
    return d, p, t


def identifiers(d, p, t):
    return {a["receipt"]["job"]: a["identity"] for a in (d, *p.values(), *t.values())}


def collect(rows, d, p, t):
    h = book.history(rows)
    i = h.done["verify"]
    plan, result, receipt = dev.closed(i, "verify", progress.verify(publication(progress.NAME)))
    if (
        i != rows[-1]["id"]
        or d["standard"]["identity"] != result["review"]
        or d["exposure"] != result["exposure"]
        or result["verified"] != receipt["endpoint"]
        or result["control"] != p["elementary"]["source"]
        or plan["manifest"] != result["manifest"]
    ):
        raise ValueError("incomplete terminal replay")
    history = admission.context(h, admission.inputs())
    if contrast.replay(history) != result["contrasts"]:
        raise ValueError("different diagnostic replay")
    followup = {}
    for k in ("candidate", "control"):
        name = "contrast-" + k
        ticket, measured, proof = dev.closed(h.done[name], name, publication(progress.NAME))
        if (
            ticket["transition"]["observer"] != amendment.OBSERVER
            or ticket["transition"]["method"] != amendment.METHOD
        ):
            raise ValueError("wrong diagnostic protocol")
        followup[k] = dict(
            receipt=proof,
            **{s: measured[s] for s in ("swapped", "material", "summary", "numerical")},
        )
    planned, future, future_proof = dev.closed(
        h.done["runway"], "runway", publication(progress.NAME)
    )
    if (
        planned["transition"]["preparation"] != amendment.RUNWAY
        or planned["manifest"] != result["manifest"]
        or planned["transition"] != plan["transition"]
    ):
        raise ValueError("different future policy")
    summary = runway.validate(future, d["next"], p["candidate"]["source"], d["exposure"]["cursor"])
    if (
        summary["reserved"] != fingerprint(history.seal["data"]["reserved"])
        or summary["validation_seconds"] != history.trail.progress.validation_seconds
    ):
        raise ValueError("unmatched schedule provenance")
    charges = []
    for row in rows:
        j = row["id"]
        if j <= c.TAIL:
            continue
        a = book.ticket(j)
        detail = {}
        if row["outcome"] == "completed":
            rec = check(read_json(c.home() / "receipts" / f"{j}.json"))
            data = book.evidence(j)["data"]
            detail["receipt"] = rec["identity"]
            if "memory" in data:
                detail.update(device=data["device"], peak=data["memory"]["peak"])
            if a["job"] in book.TRAIN:
                detail.update(
                    **{k: data[k] for k in ("saves", "health", "checks", "applied", "reason")}
                )
        charges.append(
            dict(
                row,
                job=a["job"],
                decision=a["identity"],
                evidence=h.chain[str(j)],
                revision=a["revision"],
                limit=a["seconds"],
                policy=a["storage"],
                **detail,
            )
        )
    return sign(
        c.wire(
            dict(
                version=NAME,
                window=c.WINDOW,
                protocol=plan["protocol"],
                panels=identifiers(d, p, t),
                receipt=receipt,
                charges=charges,
                future=dict(receipt=future_proof, summary=summary, source=amendment.RUNWAY),
                followup=followup,
                contrasts=result["contrasts"],
                method=amendment.METHOD,
                after=budget(rows),
                **{k: result[k] for k in ("comparisons", "verdict", "verified", "manifest")},
            )
        )
    )


def recompute(d, probes, transfers):
    """Evaluate the frozen predicates independently using only public numerators."""
    trial = d["standard"]
    total = trial["counts"]["total"]
    by = trial["counts"]["family"]
    probe = probes["candidate"]
    transfer = transfers["candidate"]["standard"]["counts"]["total"]
    focus = d["focus"]
    revision = d["records"]["elementary"]
    states = probe["state"]["development"]
    roles = probe["summary"]["roles"]
    cross = probe["summary"]["arithmetic"]["counts"]
    five, six = (cross["autonomous/width/" + k]["supported_exact"] for k in "56")
    reference = aggregate("repair-result")["standard"]["language"]

    def retained(domain):
        return trial["language"][domain]["bpb"] <= 1.02 * reference[domain]["bpb"]

    original = {
        "foundation": all(trial["official"]["criteria"].values()),
        "elementary": all(d["longitudinal"]["criteria"].values()),
        "companion": all(d["decision"]["checks"].values()),
    }
    desired = dict(
        clean=total["clean"] >= 700,
        false_calls=total["false"] == 0,
        computations=total["joint"] >= 600,
        records=by["records"]["joint"] >= 60,
        edits=by["edit"]["joint"] >= 230,
        three_digits=d["decision"]["verified_long"] == 264,
        long_results=five + six >= 300,
        pooled=retained("pooled"),
        python=retained("python"),
    )
    paired = dict(
        clean=d["paired"]["elementary"]["rates"]["direct/clean"]["interval"][0] > 0,
        records=revision["computations"]["interval"][0] > 0,
    )
    safeguards = dict(
        changed=revision["changed"]["after"] >= 32,
        other=revision["other"]["after"] >= 32,
        both=revision["both"]["after"] >= 24,
        history=states["original_changed"] + states["original_other"] >= 64,
        current_sum=revision["sum_joint"]["after"] >= 20,
        current_difference=revision["difference_joint"]["after"] >= 20,
        repeats=focus["same3"]["counts"]["joint"] >= 150,
        distinct_equal=roles["equal"]["joint"] >= 96,
        invariant=by["invariance"]["joint"] >= 144
        and d["patterns"]["invariance"]["identical"] >= 48,
        ordinary=focus["base3"]["counts"]["pairs"] >= 2100,
        renamed=focus["names3"]["counts"]["pairs"] >= 1600,
        five=five >= 80,
        six=six >= 180,
        register=by["register"]["joint"] >= 32,
        transfer=transfer["clean"] >= 680 and transfer["joint"] >= 540 and transfer["false"] == 0,
    )
    timing = d["patterns"]["time"]
    challenge = dict(
        transitions=timing["all_present"] >= 8,
        missing=timing["missing_correct"] >= 48,
        deducted=roles["deducted"]["joint"] >= 39,
        away=roles["away"]["joint"] >= 39,
    )
    matched = all(original.values()) and all(desired.values()) and all(paired.values())
    return dict(
        original=original,
        targets=desired,
        paired=paired,
        safeguards=safeguards,
        challenges=challenge,
        matched=matched,
        extended=matched and all(safeguards.values()),
        composition=False,
    )


def compare_panels(p, t, pairs):
    old, new = p["elementary"], p["candidate"]
    a, b = t["elementary"], t["candidate"]
    compare(a["standard"], b["standard"], pairs["transfer"])
    panels.continuations(a["completion"], b["completion"], pairs["completion"])
    probe = pairs["probe"]
    supplement.verify_change(probe, old["summary"], new["summary"])
    if old["scope"] != new["scope"] or a["scope"] != b["scope"]:
        raise ValueError("unmatched panel inputs")
    for domain, v in a["repetition"].items():
        if domain.endswith("/reference") and v != b["repetition"][domain]:
            raise ValueError("unmatched continuation reference")
    for left, right in zip(old["local"], new["local"], strict=True):
        if any(left[k] != right[k] for k in ("event", "arm", "depth", "matched", "labels")):
            raise ValueError("unmatched gradient work")
    for split in ("development", "transfer"):
        changes = probe["states"][split]
        if set(changes) != {
            "original_changed",
            "original_other",
            "current_changed",
            "current_other",
            "all_four",
        }:
            raise ValueError("incomplete state challenge")
        for key, w in changes.items():
            before, after = old["state"][split][key], new["state"][split][key]
            if (before, after) != (w["before"], w["after"]):
                raise ValueError("unmatched state change")
            check_pair(w["paired"], (after - before) / 64, 64)
    counts = [r["summary"]["arithmetic"]["counts"] for r in (old, new)]
    for key, widths in {
        **{w: w for w in "123456"},
        "all": "123456",
        "short": "1234",
        "long": "56",
    }.items():
        effect = probe["by_width"][key]
        cells = ["autonomous/width/" + w for w in widths]
        denom = sum(counts[0][w]["n"] for w in cells)
        if effect["presentations"] != denom or not 0 < effect["n"] <= 64:
            raise ValueError("different arithmetic panels")
        before, after = [sum(c[w]["supported_exact"] for w in cells) for c in counts]
        check_pair(effect, (after - before) / denom, effect["n"])


def check_cost(x, proofs):
    charges = x["charges"]
    tail = x["receipt"]["ledger"]
    if tail != charges[-1]["id"] or len(set(r["decision"] for r in charges)) != len(charges):
        raise ValueError("changed terminal ledger")
    source = check(aggregate("accounting"))["after"]
    if source["digest"] != c.PREFIX or source["tail"] != c.TAIL:
        raise ValueError("changed opening ledger")
    end = datetime.fromisoformat(charges[-1]["finish_utc"]).timestamp()
    book.charge(charges, end)
    totals = iii_budget(charges)
    for k in ("broad_seconds", "other_seconds", "ledger_seconds", "data_seconds"):
        base = k.removesuffix("_seconds")
        remains = (base + "_" if k != "ledger_seconds" else "") + "remaining_seconds"
        if not isclose(
            source[k] + totals[k], x["after"][k], abs_tol=1e-8, rel_tol=0
        ) or not isclose(source[remains] - totals[k], x["after"][remains], abs_tol=1e-8, rel_tol=0):
            raise ValueError("unreconciled campaign charge")
    training = progress.verify(publication(progress.NAME))
    sealed = report.verify(publication(report.NAME))
    truth = {v["ledger"]: v for v in training["attempts"]}
    if {r["id"] for r in charges if r["job"] in book.TRAIN} != set(truth):
        raise ValueError("different training attempts")
    if not isclose(
        sum(r["seconds"] for r in charges if r["id"] in truth),
        training["charged"],
        abs_tol=1e-8,
        rel_tol=0,
    ):
        raise ValueError("different training charge")
    done = {}
    last = c.START
    for j, r in enumerate(charges):
        spec = book.require(r["job"], done)
        t = datetime.fromisoformat(r["start_utc"]).timestamp()
        book.charge(charges[:j], t, r["limit"], spec.reserve)
        policy = r["policy"]
        if (
            t < last
            or not r["finish_utc"]
            or policy["base"] != 41843545600
            or policy["physical_floor"] != 15 * 2**30
            or policy["temporary"] != 2 * 2**30
            or not policy["base"] <= policy["project_cap"] <= policy["reserved_ceiling"]
            or policy["reserved_ceiling"] != policy["base"] + policy["additional_forecast"]
            or r["phase"] != spec.phase
            or not 0 < r["seconds"] <= r["limit"] <= spec.cap
            or not SHA.fullmatch(r["evidence"])
            or not SHA.fullmatch(r["decision"])
            or r["outcome"] not in {"completed", "failed", "interrupted"}
            or r["policy"]["reserved_ceiling"] > c.WINDOW["project_max"]
            or r.get("peak", 0) > 11 * 2**30
        ):
            raise ValueError("invalid measured charge")
        last = datetime.fromisoformat(r["finish_utc"]).timestamp()
        if r["id"] in truth:
            a = truth[r["id"]]
            if (
                a["source"] != r["revision"]
                or a["decision"] != r["decision"]
                or a["seconds"] != r["seconds"]
                or a["job"] != r["job"]
                or a.get("failure", a.get("result")) != r["evidence"]
                or r.get("applied") != a.get("closed")
                or a.get("peak") != r.get("peak")
            ):
                raise ValueError("unmatched attempt")
        if r["outcome"] == "completed":
            if r["job"] not in book.TRAIN or r["applied"] >= (
                dev.BASE + 64 if r["job"] == "qualify" else dev.END
            ):
                done[r["job"]] = r
    if (
        done["seal"]["id"] != sealed["ledger"]
        or done["seal"]["decision"] != sealed["decision"]
        or done["seal"]["revision"] != sealed["source"]
        or done["seal"]["evidence"] != sealed["manifest"]
        or done["fork"]["id"] != training["origin"]["fork"]
        or done["diagnose-cover"]["evidence"] != training["proof"]["diagnostic"]
        or done["diagnose-cover"]["seconds"] != training["proof"]["diagnostic_seconds"]
        or x["after"]["budget_seconds"] != source["budget_seconds"]
        or not SHA.fullmatch(x["after"]["digest"])
    ):
        raise ValueError("inconsistent opening or campaign allocation")
    for proof in proofs:
        row = done[proof["job"]]
        if row["id"] != proof["ledger"] or any(
            row[k] != proof[k]
            for k in ("receipt", "decision", "revision", "seconds", "evidence", "peak", "device")
        ):
            raise ValueError("unlinked panel charge")
    if x["after"]["tail"] != tail or sum(r["seconds"] for r in charges) > c.LIMIT:
        raise ValueError("changed release balance")


def check_followup(x, p):
    arms = x["followup"]
    before, after = arms["control"], arms["candidate"]
    if (
        x["method"] != amendment.METHOD
        or c.sha(c.BASE_PATH / "docs/iii/RETENTION_CONTRASTS.md") != x["method"]
        or set(arms) != {"candidate", "control"}
        or before["swapped"] != after["swapped"]
        or before["material"] != after["material"]
        or before["material"]["overlap"]
        or before["material"]["examined"] != 20048
        or sum(before["material"]["labels"].values()) != 1000
    ):
        raise ValueError("unmatched supplementary contrast")
    for arm, item in arms.items():
        model = "elementary" if arm == "control" else arm
        m = p[model]["numerical"]["all"]
        v = item["numerical"]
        proof = item["receipt"]
        if (
            proof["endpoint"] != p[model]["source"]["checkpoint"]
            or proof["job"] != "contrast-" + arm
            or proof["evidence"] != x["contrasts"]["proofs"][arm]
            or sum(v["errors"].values()) != v["n"]
            or v["n"] + m["exact"] != m["n"]
            or not 0 <= v["roots"] <= min(v["n"], 64)
        ):
            raise ValueError("inconsistent verified failures")
        stats = item["summary"]
        original = (
            dev.references()["elementary"]
            if arm == "control"
            else publication(dev.NAME)["standard"]
        )
        for k in ("sum", "difference", "base", "edit"):
            a = stats["display"][k]
            ref = original["temporal_and_state"]["records/" + k]
            score = "supported_exact" if k in ("sum", "difference") else "clean"
            if (
                a["n"] != 64
                or a["original"] != ref[score]
                or a["called"] != ref["called"]
                or a["both"] + a["original_only"] != a["original"]
                or a["both"] + a["swapped_only"] != a["swapped"]
                or a["original"] + a["swapped_only"] > 64
                or a["fixed_slots"] > min(a["called"], a["swapped_call"])
                or any(not 0 <= v <= 64 for v in a.values())
            ):
                raise ValueError("unmatched order counts")
        if (
            any(not 0 <= v <= 64 for v in stats["time"].values())
            or stats["time"]["correct_direction"] > stats["time"]["crosses"]
        ):
            raise ValueError("inconsistent clock choices")
        for s in stats["scores"].values():
            if (
                s["n"] != 64
                or not s["minimum"] <= s["median"] <= s["maximum"]
                or not 0 <= s["positive"] + s["zero"] <= 64
            ):
                raise ValueError("inconsistent clock observations")
    for k in ("base", "edit", "sum", "difference"):
        a, b = (q["summary"]["display"][k]["both"] for q in (before, after))
        check_pair(x["contrasts"]["both"][k], (b - a) / 64, 64)


def check_future(x, d, p):
    plan = x["future"]
    item = plan["summary"]
    start = Cursor(**d["exposure"]["cursor"])
    end = Cursor(**item["end"])
    forecast = trajectory.band_projection()
    sealed = publication(report.NAME)
    labels = Counter(
        f
        for j in range(start.event_steps - start.start_event, end.event_steps - start.start_event)
        for f, _ in curriculum.placements(j)
    )
    totals = Counter()
    for v in item["labels"].values():
        totals.update(v)
    if (
        any(totals[k] != item["counts"][k] for k in report.CORE)
        or sum(item["temporal"].values()) != item["labels"]["time"]["rows"]
        or sum(item["operators"].values()) != item["counts"]["calls"]
        or any(
            sum(item["signs"][mode + "/" + k].values()) != n
            for mode, widths in item["widths"].items()
            for k, n in widths.items()
        )
        or plan["receipt"]["job"] != "runway"
        or plan["receipt"]["endpoint"] != x["verified"]
        or plan["source"] != amendment.RUNWAY
        or item["source"] != p["candidate"]["source"]
        or item["start"] != vars(start)
        or item["version"] != runway.VERSION
        or item["decision"] != x["verdict"]
        or not item["decision"]["extended"]
        or item["first"] != d["next"]
        or item["carry"] != fingerprint(sealed["exposure"]["remaining"])
        or item["targets"] != sealed["inputs"]["targets"]
        or item["update"] != forecast["update"]
        or item["steps"] != forecast["steps"]
        or item["steps"] != end.update - start.update
        or item["added_targets"] != forecast["more"]
        or end.text_steps - start.text_steps != forecast["natural"]
        or end.event_steps - start.event_steps != forecast["events"]
        or item["roots"] != sum(labels.values())
        or item["counts"]["rows"] != item["roots"] * 4
        or {k: y["rows"] for k, y in item["labels"].items()}
        != {k: 4 * n for k, n in labels.items()}
        or sum(item["streams"].values()) != forecast["steps"]
        or sum(q["targets"] for q in item["domains"].values()) != forecast["more"]
        or max(item["gaps"].values()) > 32
        or [r["end"] for r in item["slices"]] != [52783, 64783, 76369]
        or item["slices"][-1]["cursor"] != item["end"]
        or any(
            not SHA.fullmatch(item[k])
            for k in ("work", "natural", "events", "order", "reserved", "partial")
        )
    ):
        raise ValueError("unverified future work")
    start_update = dev.END
    for part in item["slices"]:
        cursor = Cursor(**part["cursor"]).validate(runway.config())
        if (
            part["start"] != start_update
            or cursor.update - start.update != part["end"] - dev.END
            or not SHA.fullmatch(part["work"])
        ):
            raise ValueError("discontinuous future slice")
        start_update = part["end"]


def verify(record, d, p, t):
    x = check(record)
    if (
        x["version"] != NAME
        or x["window"] != c.WINDOW
        or x["protocol"] != c.protocol()
        or x["verified"] != d["standard"]["checkpoint"]
        or x["verified"] != x["receipt"]["endpoint"]
        or x["manifest"] != d["manifest"]
        or x["panels"] != identifiers(d, p, t)
        or x["verdict"] != recompute(d, p, t)
    ):
        raise ValueError("changed retention decision")
    check_future(x, d, p)
    check_cost(
        x,
        [
            x["receipt"],
            x["future"]["receipt"],
            *(j["receipt"] for j in (d, *p.values(), *t.values(), *x["followup"].values())),
        ],
    )
    check_followup(x, p)
    compare_panels(p, t, x["comparisons"])
    return x


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--private", action="store_true")
    args = cli.parse_args()
    records = inputs()
    if args.private:
        with exclusive(run_path() / "run.lock"), exclusive(artifact_home() / "compute.lock"):
            record = collect(entries(), *records)
    else:
        record = publication(NAME)
    print(json.dumps(verify(record, *records), sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
