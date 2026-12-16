"""Authenticate the actual transition and distinguish the sealed schedule from applied work."""

import argparse
from collections import Counter
import json
from math import isfinite

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import entries, locked, exclusive
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json, SHA
from cahokia.iii.config import fingerprint
from cahokia.iii.batch import check_period
from cahokia.iii.schedule import Cursor, BAGS
from cahokia.iii.protocol import validate
from scripts.confluence import release
from scripts.confluence_next import admit, elementary as stage, recipe
from scripts.iii_confluence_report import health_sample
from . import managed, report, diagnostic_report, repair_health
from .repair_result import aggregate

VERSION = "confluence-promotion-proof-v1"


def collect():
    row = managed.history(entries())[2]["promote-elementary"]
    p = managed.ticket(row)
    evidence = managed.evidence(row)
    data = evidence["data"]
    proof = check(
        read_json(managed.home() / "restored" / f"{row}.json"), data["restoration"]
    )
    rec = check(read_json(managed.home() / "receipts" / f"{row}.json"))
    b = p["boundary"]
    mat = data["material"]
    previous = p["acceptance"]["source"]
    if (
        p["job"] != "promote-elementary"
        or p["updates"]
        or p["start"] != p["end"]
        or p["start"] != stage.BASE
        or proof["ledger"] != row
        or proof["decision"] != p["identity"]
        or p["run"] != proof["run"]
        or p["run"] != previous["lineage"]
        or p["config"] != recipe.config().identity
        or p["schedule_cap"] != stage.END
        or proof["tensors"] != b["tensors"]
        or proof["tensors"] != previous["tensors"]
        or proof["checkpoint"] != b["checkpoint"]
        or b["checkpoint"] != previous["checkpoint"]
        or proof["proof"] != b["next"]
        or proof["advanced"] != data["advanced"]
        or b["applied"] != stage.BASE
        or b["durable"] != stage.BASE
        or b["tail"]
        or b["continuity"] != previous["chain"]
        or mat["work"][0] != proof["advanced"]["work"]
        or len(mat["work"]) != stage.STEPS
        or len(mat["events"]) != stage.STEPS // 10
        or data["cursor"] != p["acceptance"]["cursor"]
        or mat["remaining_period"]
        or evidence["identity"] != rec["result"]
    ):
        raise ValueError("unmatched elementary promotion")
    review = check(
        read_json(admit.folder() / "reviews" / (previous["review"] + ".json")),
        previous["review"],
    )
    base = check(read_json(release.branch() / "periodic" / "407-25351.json"))["review"]
    validate(review)
    validate(base)
    return dict(
        version=VERSION,
        ledger=row,
        revision=p["revision"],
        protocol=p["protocol"],
        decision=p["identity"],
        result=evidence["identity"],
        receipt=rec["identity"],
        seconds=rec["seconds"],
        peak=data["memory"]["peak"],
        acceptance=p["acceptance"],
        restore=proof["identity"],
        before=proof["proof"],
        advanced=proof["advanced"],
        schedule=fingerprint(mat["work"]),
        events=fingerprint(mat["events"]),
        planned=report.select(
            mat, "exposure", "reserved_replacements", "depths", "cursor", "signs"
        ),
        health=health_sample(review, base),
        panel=base["panel"],
        documents=base["documents_id"],
    )


def verify(data):
    before = aggregate("repair-training")
    correction = aggregate("repair-result")
    known = aggregate("health")
    a = data["acceptance"]
    src = a["source"]
    plan = data["planned"]
    amount = plan["exposure"]
    cursor = Cursor(**a["cursor"])
    cfg = recipe.config()
    original = Cursor(**before["cursor"])
    stage0 = data["before"]
    stage1 = data["advanced"]
    prior = correction["receipts"]
    costs = check(aggregate("accounting"))
    rows = [r for r in costs["charges"] if r["id"] == data["ledger"]]
    if (
        len(rows) != 1
        or rows[0]["job"] != "promote-elementary"
        or rows[0]["outcome"] != "completed"
        or any(
            rows[0][k] != data[k] for k in ("decision", "revision", "seconds", "result")
        )
    ):
        raise ValueError("unmatched promotion charge")
    repair_health.verify(
        dict(
            version=repair_health.VERSION,
            panel=data["panel"],
            documents=data["documents"],
            observations=[dict(review=src["review"], sample=data["health"])],
        )
    )

    if (
        data["version"] != VERSION
        or data["protocol"] != stage.policy()
        or not 0 < data["seconds"] <= managed.JOBS["promote-elementary"].limit
        or not 0 < data["peak"] <= 11 * 2**30
        or not all(
            SHA.fullmatch(data[k])
            for k in ("receipt", "result", "decision", "restore", "schedule", "events")
        )
        or src != diagnostic_report.reference(before, correction["standard"])
        or not correction["decision"]["passed"]
        or not all(correction["decision"]["checks"].values())
        or a["review"] != prior["review-repair"]["result"]
        or a["review_ledger"] != prior["review-repair"]["ledger"]
        or a["verified"] != prior["verify-repair"]["result"]
        or a["protocol"] != admit.policy()
        or a["control_rate"] != aggregate("repair-material")["control_rate"]
        or a["material"] != before["material"]
        or a["targets"] != 944656384
        or a["rates"] != [0.0075, 0.0005]
        or cursor != original.transition(cfg, a["targets"])
        or cursor.local
        or cursor.stage != 1
        or data["health"]["update"] != stage.BASE
        or data["panel"] != known["panel"]
        or data["documents"] != known["documents"]
        or stage0["schedule"] != list(original.next(cfg))
        or stage0["loss"] != before["next_loss"]
        or stage1["schedule"] != list(cursor.next(cfg))
        or not isfinite(stage1["loss"])
        or stage0["fraction"] != 1.0
        or stage1["fraction"] != 1.0
        or stage0["work"] == stage1["work"]
        or not all(SHA.fullmatch(o["work"]) for o in (stage0, stage1))
    ):
        raise ValueError("promotion evidence differs from the qualified foundation")
    counts = Counter()
    for _ in range(stage.STEPS):
        stream, _, depth = cursor.next(cfg)
        counts[f"{stream}/{depth}"] += 1
        cursor = cursor.applied(cfg)
    if (
        plan["cursor"] != vars(cursor)
        or counts != plan["depths"]
        or cursor.at_cap(cfg, a["targets"])
        or cursor.in_band(cfg, a["targets"])
        or amount["natural"] != 14400 * 4096
        or amount["rows"] != 1600 * 16
        or amount["routing"] + amount["returns"] - amount["calls"] != amount["rows"]
        or sum(v for k, v in amount.items() if k.startswith("sign/"))
        != amount["returns"]
        or any(type(n) is not int or n < 0 for n in amount.values())
        or plan["reserved_replacements"] < 0
    ):
        raise ValueError("changed planned supervision")
    check_period(1, amount)
    verify_signs(plan["signs"], amount)


def verify_signs(signs, amount):
    """Reconcile resolved opcodes with the supervised and supplied instructions."""
    # Native echo executes a supplied one-op program. Its writer and routing
    # labels are masked, while its numerical supervision is counted in full.
    by_op = Counter()
    supplied = Counter()
    polarities = Counter()
    for k, n in signs.items():
        family, op, s = k.split("/")
        if (
            family not in BAGS[1]
            or op not in set("234567")
            or s not in ("positive", "negative", "zero")
            or type(n) is not int
            or n <= 0
        ):
            raise ValueError("wrong signed operation stratum")
        polarities[s] += n
        if family == "echo":
            supplied[op] += n
        else:
            by_op[op] += n
    if (
        set(supplied) != {"2", "3"}
        or sum(supplied.values()) != amount["returns"] - amount["calls"]
        or sum(supplied.values()) != sum(amount[f"depth/{d}/echo"] for d in (1, 2, 3))
        or amount["tape/1"] != amount["returns"]
        or sum(by_op.values()) != amount["calls"]
        or polarities
        != {key: amount[f"sign/{key}"] for key in ("positive", "negative", "zero")}
    ):
        raise ValueError("inconsistent supplied or learned programs")
    for op in "234567":
        if by_op[op] != sum(amount.get(f"writer/{d}/{op}", 0) for d in (1, 2, 3)):
            raise ValueError("incomplete resolved operation counts")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    if args.private:
        with exclusive(run_path() / "run.lock"):
            if locked(artifact_home() / "compute.lock"):
                raise RuntimeError("wait for compute release")
            data = collect()
    else:
        data = aggregate("promotion")
    verify(data)
    print(
        json.dumps(
            data if args.private else data["receipt"],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
