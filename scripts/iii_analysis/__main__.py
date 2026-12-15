"""Verify the closed paired study locally and print aggregate measurements only."""

from collections import Counter, defaultdict
import json
from statistics import fmean, median

from cahokia.iii.accounting import budget, entries, exclusive
from cahokia.iii.admission import item, run_path, stored_review
from cahokia.iii.artifacts import check, read_json
from cahokia.iii.config import Config, fingerprint
from scripts.iii_pair.exposure import ARMS
from scripts.iii_pair.window import (
    ALLOWED, SCIENCE, WINDOW, balances, directory, outcome, production, trial,
)
from .paired import check_pair, credentials, tests
from .probes import record
from .study import scope_for


def joint_overlap(left, right):
    """Within verified siblings, distinguish tied counts from identical successes."""
    groups = defaultdict(Counter)
    for a, b in zip(left["roots"], right["roots"], strict=True):
        if any(a[k] != b[k] for k in ("family", "index", "requests", "scenario")):
            raise ValueError("unmatched science root")
        for x, y in zip(a["rows"], b["rows"], strict=True):
            if any(x[k] != y[k] for k in ("condition", "member", "required")):
                raise ValueError("unmatched presentation")
            if x["condition"] != "autonomous" or not x["required"]:
                continue
            first, second = (r["joint"] and r["robust"] for r in (x, y))
            groups[a["family"]].update(
                n=1, both=int(first and second), gained=int(second and not first),
                lost=int(first and not second), routing=int(x["called"] != y["called"]),
                tape=int(x["tape"] != y["tape"]), output=int(x["output"] != y["output"]),
            )
    return groups


def direct_routing(review):
    groups = defaultdict(list)
    for root in review["roots"]:
        for row in root["rows"]:
            if row["condition"] == "autonomous" and not row["required"]:
                groups[root["family"]].append(row)
    counts = {}
    for family, rows in groups.items():
        margins = [x["margin"] for x in rows]
        counts[family] = dict(
            n=len(rows), false=sum(x["called"] for x in rows),
            valid=sum(x["valid"] for x in rows), clean=sum(x["clean"] for x in rows),
            outputs=len({x["output"] for x in rows}),
            programs=len({x["tape"] for x in rows if x["called"]}),
            mean_call=fmean(x["marker"] for x in rows),
            margin=[min(margins), median(margins), max(margins)],
        )
    score = review["summary"]["by_condition"]["all/autonomous"]["false_calls"]
    if (sum(c["n"] for c in counts.values()) != score["total"]
            or sum(c["false"] for c in counts.values()) != score["hits"]):
        raise ValueError("direct routing replay mismatch")
    return counts


def verify():
    root = directory()
    window = check(read_json(root / "window.json"), WINDOW)
    done = {j: outcome(j) for j in ALLOWED}
    last = max(v["ledger"] for v in done.values())
    rows = [r for r in entries() if r["id"] <= last]
    used, attempts, _ = balances(window, rows)
    if set(attempts) != set(done) or any(v != 1 for v in attempts.values()):
        raise ValueError("unexpected history for closed comparison")
    cfg = Config.load()
    production_run, parent = production(cfg, window)
    freeze = trial()
    arms = [credentials(k, cfg, production_run, parent, freeze) for k in ARMS]
    check_pair(*(a[0] for a in arms))
    covers = [check(read_json(root / a / "first-movement.json")) for a in ARMS]
    if covers[0]["tensors"] != covers[1]["tensors"] or covers[0]["data"] != covers[1]["data"]:
        raise ValueError("different first applications")
    evidence = {}
    for job, receipt in done.items():
        if job in ARMS or job == "prepare":
            continue
        if job in ("compare", "audit"):
            key = receipt["result"]
            result = check(read_json(item(root / "evidence", key)), key)
            if (result["decision"] != receipt["decision"] or result["ledger"] != receipt["ledger"]
                    or result["scope"] != scope_for(job)):
                raise ValueError("study inputs differ")
        else:
            result, _ = record(job)
        evidence[job] = result
    study = evidence["compare"]
    comparison = study["comparison"]
    for arm, (_, state, review, diagnostic) in zip(ARMS, arms, strict=True):
        s = comparison["science"][arm]
        if (state["identity"] != s["snapshot"] or s["assessment"] != review["identity"]
                or s["binding"] != diagnostic["report"]["identity"]):
            raise ValueError("wrong comparison endpoint")
    gates = tests(comparison["binding"], comparison["science"], comparison["changes"])
    if gates != comparison["criteria"] or all(gates.values()) != comparison["registered_pass"]:
        raise ValueError("decision replay mismatch")
    overlap = joint_overlap(*(a[2] for a in arms))
    direct = {"parent": direct_routing(stored_review(production_run, SCIENCE))}
    for arm, change in zip(ARMS, ("lost", "gained"), strict=True):
        direct[arm] = direct_routing(evidence["science-" + arm])
        science = comparison["science"][arm]
        if (sum(g["n"] for g in overlap.values()) != science["autonomous"]["call_recall"]["total"]
                or sum(g["both"] + g[change] for g in overlap.values()) != science["joint"]):
            raise ValueError("joint replay mismatch")
    return dict(
        receipts=fingerprint({k: v["identity"] for k, v in done.items()}),
        spent=used, budget=budget(rows), parent=parent["identity"],
        results={k: v["result"] for k, v in done.items()},
        comparison=comparison, continuation=study["continuation"], depth=study["depth"],
        context=study["context"], pointer=evidence["pointer"]["summary"],
        geometry=evidence["geometry"]["geometry"], practice=evidence["practice"]["counts"],
        routing=evidence["audit"]["routing"], joint_overlap=overlap, direct=direct,
    )


if __name__ == "__main__":
    with exclusive(run_path() / "run.lock"):
        print(json.dumps(verify(), indent=2, sort_keys=True, allow_nan=False))
