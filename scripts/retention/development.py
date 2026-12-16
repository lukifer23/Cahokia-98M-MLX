"""Export and recheck Standard counts, references, paired intervals and historical decisions."""

import argparse
import json
from collections import Counter
from cahokia.iii.artifacts import check, read_json, sign, SHA
from cahokia.iii.config import fingerprint
from cahokia.iii.events import scenario
from cahokia.iii.protocol import Review, verify_scope, arrange
from scripts.confluence_next.recipe import config
from scripts.confluence_analysis import (
    elementary_progress,
    elementary_result,
    patterns,
    report as old,
)
from scripts.confluence_analysis.repair_result import aggregate, compare, check_pair
from . import admission, book, custody as c, progress, report
from .material import BASE, END

NAME = "iii-retention-development"
FIGURES = report.FIGURES


def publication(name):
    return check(read_json(FIGURES / (name + ".json")))


def references():
    base = aggregate("matched")
    corrected = aggregate("repair-result")
    previous = check(aggregate("elementary-result"))
    before = dict(
        base["standard"], corrected=corrected["standard"], elementary=previous["standard"]
    )
    if (
        before["corrected"]["checkpoint"],
        before["elementary"]["checkpoint"],
        before["corrected"]["identity"],
        before["elementary"]["identity"],
    ) != (c.CORRECTION, c.CONTROL, c.REVIEW, c.ASSESSMENT):
        raise ValueError("different historical comparisons")
    return before


def closed(i, job, training):
    p = book.ticket(i)
    evidence = book.evidence(i)
    r = check(read_json(c.home() / "receipts" / f"{i}.json"))
    d = evidence["data"]
    b = p["boundary"]
    if (
        p["job"] != job
        or p["run"] != training["run"]
        or not training["complete"]
        or p["start"] != END
        or p["end"] != END
        or b["checkpoint"] != training["checkpoint"]
        or b["durable"] != END
        or b["applied"] != END
        or b["tail"]
        or b["continuity"] != training["chain"]
        or p["protocol"] != c.protocol()
        or p["manifest"] != publication(report.NAME)["manifest"]
    ):
        raise ValueError("unmatched treatment endpoint")
    control = job.endswith("-control")
    if control:
        target = publication(report.NAME)["inputs"]["elementary"]
        proof = check(read_json(c.home() / "restored" / f"{i}.json"), d["restore"])
        if (
            p["evaluate"] != target
            or proof["run"] != target["lineage"]
            or proof["decision"] != p["identity"]
            or proof["ledger"] != i
            or proof["checkpoint"] != c.CONTROL
            or proof["tensors"] != target["tensors"]
        ):
            raise ValueError("unmatched reference proof")
    else:
        proof = admission.check_restore(i, p, d)
    if proof["loaded"] != proof["checkpoint"]:
        raise ValueError("unmatched loaded tensors")
    evidence_id = dict(
        ledger=i,
        job=job,
        endpoint=proof["loaded"],
        revision=p["revision"],
        decision=p["identity"],
        restore=proof["identity"],
        receipt=r["identity"],
        evidence=evidence["identity"],
        seconds=r["seconds"],
        device=d["device"],
        peak=d["memory"]["peak"],
    )
    return p, d, evidence_id


def layout(record, split):
    """Join actual three-literal program digests to the original display orientation."""
    if (
        split not in ("development", "transfer")
        or record["protocol"] != Review(split=split).identity
    ):
        raise ValueError("inadmissible layout panel")
    cfg = config()
    tapes = {
        fingerprint([[op, a, b]]): (op, a, b)
        for op in range(2, 8)
        for a in range(3)
        for b in range(3)
    }
    counts = {
        key: Counter(
            {
                m + "_" + k: 0
                for m in ("sum", "difference")
                for k in ("calls", "classified", "first_and_update", "exchanged", "stale")
            }
        )
        for key in ("first", "second")
    }
    for root in record["roots"]:
        if root["family"] != "records":
            continue
        for retry in range(128):
            events = scenario(cfg.seed, split, "records", root["index"], retry=retry)
            if (
                arrange(cfg, Review(split=split), "records", root["index"], events).identity
                == root["scenario"]
            ):
                break
        else:
            raise ValueError("unmatched record scenario")
        refs = {e.member: e.program[0] for e in events if e.program}
        _, changed, kept = refs["sum"]
        if changed != 2 or kept not in (0, 1) or refs["difference"] != (3, 1 - kept, 2):
            raise ValueError("different revision design")
        hits = counts["first" if kept == 1 else "second"]
        a = {r["member"]: r for r in root["rows"] if r["condition"] == "autonomous"}
        hits.update(
            n=1,
            both=int(a["base"]["clean"] and a["edit"]["clean"]),
            latest=int(a["base"]["clean"] and a["base"]["output"] == a["edit"]["output"]),
        )
        for member in refs:
            obs = a[member]
            hits[member + "_joint"] += int(obs["robust"] and obs["exact"])
            if not obs["called"]:
                continue
            hits[member + "_calls"] += 1
            sel = tapes.get(obs["tape"])
            if sel is None:
                continue
            op, l, r = sel
            w = obs["writer"][0]
            expected = refs[member]
            if (op, l == expected[1], r == expected[2]) != (w["chosen"], w["left"], w["right"]):
                raise ValueError("inconsistent record trace")
            hits[member + "_classified"] += 1
            hits[member + "_first_and_update"] += int((l, r) == (0, 2))
            hits[member + "_exchanged"] += int((op, r, l) == expected)
            hits[member + "_stale"] += int(
                (1 - expected[2] if member == "sum" else 1 - expected[1]) in (l, r)
            )
    return {k: dict(v) for k, v in counts.items()}


def verify_layout(v, native):
    if set(v) != {"first", "second"} or any(r["n"] != 32 for r in v.values()):
        raise ValueError("unbalanced display orders")
    for member in ("sum", "difference"):
        m = native["temporal_and_state"]["records/" + member]
        for label, stat in (("joint", "supported_exact"), ("calls", "called")):
            if sum(w[member + "_" + label] for w in v.values()) != m[stat]:
                raise ValueError("changed record strata")
        for group in v.values():
            if not 0 <= group[member + "_joint"] <= group[member + "_calls"] <= 32 or any(
                not 0
                <= group.get(member + "_" + k, 0)
                <= group.get(member + "_classified", 0)
                <= group[member + "_calls"]
                for k in ("first_and_update", "exchanged", "stale")
            ):
                raise ValueError("impossible operand counts")


def collect(i):
    training = progress.verify(publication(progress.NAME))
    p, d, proof = closed(i, "review", training)
    b = p["boundary"]
    r = check(read_json(c.folder() / "reviews" / (d["review"] + ".json")), d["review"])
    scope = book.evidence(publication(report.NAME)["ledger"])["data"]["development"]
    verify_scope(r, scope)
    ctx = r["binding"]
    f = check(read_json(c.folder() / "focused" / f"{i}.json"), d["focused_receipt"])
    if (
        d["verified"] != b["checkpoint"]
        or ctx["checkpoint"] != b["checkpoint"]
        or ctx["run"] != training["run"]
        or ctx["ledger"] != i
        or ctx["decision"] != p["identity"]
        or f["review"] != d["review"]
        or f["focus"] != d["focus"]
        or f["ledger"] != i
        or f["decision"] != p["identity"]
        or d["standard"]["identity"] != d["review"]
    ):
        raise ValueError("unbound Standard review")
    for key, values in d["gradients"].items():
        if any(training["streams"][key][field] != v for field, v in values.items()):
            raise ValueError("changed gradient evidence")
    return sign(
        c.wire(
            dict(
                version=NAME,
                layout=layout(r, "development"),
                receipt=proof,
                training=training["identity"],
                tensors=b["tensors"],
                next=b["next"],
                manifest=p["manifest"],
                **old.select(r, "panel", "documents_id", "protocol"),
                **old.select(
                    d,
                    "longitudinal",
                    "standard",
                    "exposure",
                    "patterns",
                    "paired",
                    "transitions",
                    "records",
                    "focused_receipt",
                    "focus_delta",
                ),
                focus=old.focus(d["focus"]),
                decision=old.select(
                    d["companion"],
                    "checks",
                    "passed",
                    "official",
                    "verified_long",
                    "joint_per_scenario",
                ),
            )
        )
    )


def check_history(x, prior):
    """Independently recover all 37 predicates from counts and group-level deltas."""
    trial = x["standard"]
    old.verify_standard(trial)
    old.verify_companion(trial, dict(x, native_focus=aggregate("matched")["native_focus"]))
    patterns.verify(x["patterns"], trial)
    if (
        x["longitudinal"] != elementary_result.elementary_gates(trial, x["paired"]["corrected"])
        or set(x["paired"]) != set(prior)
        or set(x["transitions"]) != set(prior)
    ):
        raise ValueError("changed historical decision or references")
    for name, base in prior.items():
        compare(base, trial, x["paired"][name])
        elementary_progress.verify_transitions(
            x["transitions"][name], base["counts"]["total"], trial["counts"]["total"]
        )
        if name in ("parent", "control"):
            delta = trial["counts"]["total"]["joint"] - base["counts"]["total"]["joint"]
            check_pair(x["decision"]["joint_per_scenario"][name], delta / 768, 768, scenario=True)


def check_records(cells, a, b):
    diff = cells["computations"]
    delta = b["counts"]["family"]["records"]["joint"] - a["counts"]["family"]["records"]["joint"]
    check_pair(diff, delta / 128, 64)
    if diff["presentations"] != 128:
        raise ValueError("missing paired record member")
    for k, w in cells.items():
        if k == "computations":
            continue
        before, after, p = w["before"], w["after"], w["paired"]
        check_pair(p, (after - before) / 64, 64)
        if (
            p["presentations"] != 64
            or not 0 <= before <= 64
            or not 0 <= after <= 64
            or p["gains"] - p["losses"] != after - before
            or p["losses"] > before
            or p["gains"] > 64 - before
        ):
            raise ValueError("incomplete matched record comparison")
    for tag, arm in (("before", a), ("after", b)):
        fields = {k: q[tag] for k, q in cells.items() if k != "computations"}
        temporal = arm["temporal_and_state"]
        if (
            fields["changed"] != temporal["records/base"]["clean"]
            or fields["other"] != temporal["records/edit"]["clean"]
            or fields["both"] > min(fields["changed"], fields["other"])
            or fields["both"] < fields["changed"] + fields["other"] - 64
            or fields["latest_both"] + fields["original_both"] > fields["repeated"]
        ):
            raise ValueError("wrong revision contrasts")
        for k in ("sum", "difference"):
            m = temporal["records/" + k]
            if (
                fields[k + "_joint"] != m["supported_exact"]
                or fields[k + "_called"] != m["called"]
                or fields[k + "_multiply"] + fields[k + "_opcode"] > 64
                or fields[k + "_duplicate"] > fields[k + "_classified"]
                or fields[k + "_updated"] > fields[k + "_classified"]
                or fields[k + "_joint"] > fields[k + "_marked"]
            ):
                raise ValueError("inconsistent record instructions")


def verify(record):
    x = check(record)
    t = progress.verify(publication(progress.NAME))
    s = publication(report.NAME)
    a = aggregate("elementary-result")
    r = x["receipt"]
    trial = x["standard"]
    ex = x["exposure"]
    if (
        x["version"] != NAME
        or x["training"] != t["identity"]
        or not t["complete"]
        or r["job"] != "review"
        or r["endpoint"] != t["checkpoint"]
        or r["ledger"] <= t["attempts"][-1]["ledger"]
        or not 0 < r["seconds"] <= book.JOBS["review"].cap
        or not 0 < r["peak"] <= 11 * 2**30
        or any(not SHA.fullmatch(r[k]) for k in ("receipt", "restore", "decision", "evidence"))
        or not all(SHA.fullmatch(x["tensors"][k]) for k in ("model", "optimizer"))
        or x["manifest"] != s["manifest"]
        or x["protocol"] != Review().identity
        or x["panel"] != a["panel"]
        or x["documents_id"] != a["documents_id"]
        or trial["checkpoint"] != t["checkpoint"]
        or trial["update"] != END
        or ex["cursor"] != s["cursor"]
        or ex["applied"] != END - BASE
        or ex["cover"] != t["proof"]["control"]
        or ex["chain"] != t["chain"]
        or any(ex[k] != s[k] for k in ("natural", "schedule", "accepted", "work"))
        or x["next"]["work"] != a["training"]["next"]["work"]
    ):
        raise ValueError("incompatible custody or exposure")
    prior = references()
    check_history(x, prior)
    verify_layout(x["layout"], trial)
    for name, ref in (("elementary", a), ("corrected", aggregate("repair-result"))):
        check_records(x["records"][name], prior[name], trial)
        for k, v in x["focus"].items():
            now = v["counts"]
            prev = ref["focus"][k]["counts"]
            check_pair(
                x["focus_delta"][name][k], (now["pairs"] - prev["pairs"]) / prev["n"], v["groups"]
            )
            if not 0 <= now["pairs"] <= min(now["clean"], now["joint"]) <= now["n"]:
                raise ValueError("invalid focused outcome")
    return x


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--review", type=int)
    args = cli.parse_args()
    obj = collect(args.review) if args.review else publication(NAME)
    print(json.dumps(verify(obj), sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
