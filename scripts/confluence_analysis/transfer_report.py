"""Check the four sealed transfer reviews, paired uncertainty and free natural completions."""

import argparse
from collections import Counter
import json
from math import isclose
import re

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import entries, exclusive, locked
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check
from . import (
    completion,
    diagnostic_report,
    managed,
    overlap,
    patterns,
    report,
    retention,
    standard,
    transfer,
)
from .repair_result import aggregate, compare

VERSION = "confluence-transfer-report-v1"


def collect(done):
    refs = diagnostic_report.sources(done)
    comparisons = {}
    prior = None
    arms = {}
    samples = {}
    for arm in transfer.ARMS:
        source = refs[arm]
        job = "transfer-" + arm
        row, p, d, proof, rec = diagnostic_report.verify_row(done, job, source)
        s = p["study"]
        if prior and (
            s != dict(prior["study"], arm=arm)
            or any(
                p[k] != prior[k]
                for k in ("references", "scripts", "revision", "tokenizer", "data")
            )
        ):
            raise ValueError("inconsistent panel or evaluation source")
        prior = p
        record = transfer.transfer_record(row, p, source, d)
        depth = {}
        for k, entry in d["depths"].items():
            v = retention.document_changes(
                source.review["documents"], entry["documents"], identical=k == "2"
            )
            if entry != dict(v, documents=entry["documents"]):
                raise ValueError("inconsistent depth analysis")
            depth[k] = v
        if arm == "parent":
            hits = d["overlap"]
        samples[arm] = overlap.stratified(hits, d["completion"]["rows"])
        arms[arm] = dict(
            ledger=row,
            receipt=rec["identity"],
            result=rec["result"],
            decision=p["identity"],
            restore=proof["identity"],
            seconds=rec["seconds"],
            standard=standard.transfer(record),
            patterns=patterns.summarize(record),
            completion=d["completion"]["summary"],
            depths=depth,
            **report.select(d, "source", "costs", "device", "memory"),
        )
        if arm == "corrected":
            if d["overlap_counts"] != samples:
                raise ValueError("changed occurrence attribution")
            comparisons = report.select(
                d, "paired", "completion_effects", "overlap_counts"
            )
    return dict(
        version=VERSION,
        revision=prior["revision"],
        arms=arms,
        study=prior["study"],
        **comparisons,
    )


def verify_overlap(summaries, observed):
    expected = {}
    for arm in transfer.ARMS:
        for d, v in summaries[arm]["completion"].items():
            for key in ("target", "context"):
                total = Counter()
                for phase in ("parent", "matched", "later", "absent"):
                    k = d + "/" + key + "/" + phase
                    c = observed[arm].get(k)
                    n = 0
                    if c is not None:
                        completion.check_counts(c)
                        if c["n"] <= 0:
                            raise ValueError("empty overlap cell")
                        n = c["n"]
                        total.update(c)
                    if expected.setdefault(k, n) != n:
                        raise ValueError("overlap groups changed")
                if dict(total) != v["counts"]:
                    raise ValueError("different overlap totals")
        if set(observed[arm]) != {k for k, n in expected.items() if n}:
            raise ValueError("unrecognized cut categories")
    for d in summaries["parent"]["completion"]:
        counts = [0, 0]
        for phase in ("parent", "matched", "later"):
            for j, key in enumerate(("target", "context")):
                counts[j] += expected[d + "/" + key + "/" + phase]
            if counts[0] < counts[1]:
                raise ValueError("missing matching target")


def verify(x, base, corrected, train):
    study = x["study"]
    arms = x["arms"]
    transfer.check_scope(study["transfer"], corrected["panel"])
    if (
        x["version"] != VERSION
        or not re.fullmatch("[0-9a-f]{40}", x["revision"])
        or study["version"] != transfer.VERSION
        or study["policy"] != transfer.policy()
        or study["arm"] != "corrected"
        or study["material"] != train["material"]
        or study["corrected"]
        != diagnostic_report.reference(train, corrected["standard"])
        or study["overlap"]["ends"] != [94466048, 106000384, 944656384]
        or study["overlap"]["version"] != overlap.VERSION
        or study["transfer"]["documents_id"] != corrected["documents"]
        or set(arms) != set(transfer.ARMS)
        or set(x["paired"]) != set(transfer.ARMS[:-1])
        or set(x["completion_effects"]) != set(x["paired"])
        or set(x["overlap_counts"]) != set(arms)
    ):
        raise ValueError("changed transfer provenance")
    if any(
        len({v[k] for v in arms.values()}) != 4
        for k in ("ledger", "decision", "restore", "receipt", "result")
    ):
        raise ValueError("reused transfer authorization")
    charges = {r["id"]: r for r in check(aggregate("accounting"))["charges"]}
    last = corrected["receipts"]["verify-repair"]["ledger"]
    for arm in transfer.ARMS:
        data = arms[arm]
        expected = study["corrected"] if arm == "corrected" else base["references"][arm]
        native = corrected["standard"] if arm == "corrected" else base["standard"][arm]
        trial = data["standard"]
        charge = charges.get(data["ledger"])
        if (
            not charge
            or charge["job"] != "transfer-" + arm
            or charge["revision"] != x["revision"]
            or charge["outcome"] != "completed"
            or any(charge[k] != data[k] for k in ("decision", "seconds", "result"))
        ):
            raise ValueError("unmatched transfer charge")
        report.verify_denominators(trial, 5696)
        patterns.verify(data["patterns"], trial)
        completion.verify(data["completion"], study["completion"])
        costs = {
            "restore",
            "language-1",
            "language-2",
            "language-3",
            "transfer",
            "completion",
            "complete",
        }
        if arm == "parent":
            costs.add("overlap")
        if arm == "corrected":
            costs.add("paired")
        if (
            data["ledger"] <= last
            or data["source"] != expected
            or trial["checkpoint"] != expected["checkpoint"]
            or trial["update"] != expected["update"]
            or "official" in trial
            or trial["identity"] == expected["review"]
            or trial["language"] != native["language"]
            or trial["conditions"]["opposite"]["n"] != 64
            or set(data["depths"]) != {"1", "2", "3"}
            or data["depths"]["2"]["language"] != native["language"]
            or set(data["costs"]) != costs
            or not 0
            < sum(data["costs"].values())
            <= data["seconds"]
            <= managed.JOBS["transfer-" + arm].limit
            or not 0 < data["memory"]["peak"] < 11 * 2**30
        ):
            raise ValueError("changed exposure or cost")
        last = data["ledger"]
        for depth, entry in data["depths"].items():
            for domain, prior in trial["language"].items():
                v = entry["language"][domain]
                if any(
                    v[k] != prior[k] for k in ("groups", "labels", "bytes")
                ) or not 0 < v["bpb"] < float("inf"):
                    raise ValueError("different depth support")
            for domain, n in (("pooled", 168), ("python", 24)):
                v = entry["paired"][domain]
                if v["group_mean"]["n"] != n or not 0 <= v["better"] + v["worse"] <= (
                    0 if depth == "2" else n
                ):
                    raise ValueError("unmatched depth comparisons")
        if arm == "corrected":
            continue
        compare(trial, arms["corrected"]["standard"], x["paired"][arm])
        changes = x["completion_effects"][arm]
        if set(changes) != set(data["completion"]):
            raise ValueError("missing completion contrasts")
        for domain, scores in changes.items():
            cell = data["completion"][domain]
            n = cell["groups"]
            if set(scores) != {"prefix", "first", "four", "full", "controls"}:
                raise ValueError("changed continuation metrics")
            for k, v in scores.items():
                limit = 16 if k == "prefix" else 1
                a, b = v["interval"]
                if (
                    v["n"] != n
                    or sum(v[key] for key in ("gains", "losses", "ties")) != n
                    or not -limit <= a <= b <= limit
                    or not -limit <= v["delta"] <= limit
                ):
                    raise ValueError("changed group interval")
                if cell["counts"]["n"] == 4 * n:
                    after = arms["corrected"]["completion"][domain]["counts"][k]
                    if not isclose(
                        v["delta"], (after - cell["counts"][k]) / (4 * n), abs_tol=1e-12
                    ):
                        raise ValueError("changed completion difference")
    verify_overlap(arms, x["overlap_counts"])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--private", action="store_true")
    args = cli.parse_args()
    if args.private:
        with exclusive(run_path() / "run.lock"):
            if locked(artifact_home() / "compute.lock"):
                raise RuntimeError("wait for compute to close")
            data = collect(managed.history(entries())[2])
    else:
        data = aggregate("transfer")
    verify(
        data,
        aggregate("matched"),
        aggregate("repair-result"),
        aggregate("repair-training"),
    )
    print(
        json.dumps(
            data if args.private else data["study"]["transfer"]["panel"],
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
