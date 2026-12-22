"""Reconstruct signed public III.3 aggregates. Private replay requires idle, closed rows."""

import argparse
from datetime import datetime
import json
from math import isclose

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import entries, budget, exclusive
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json, sign
from cahokia.iii.config import fingerprint
from scripts.compositional import custody, policy, release, teacher
from scripts.deliberation import material as old
from scripts.retention import book
from scripts.retention.custody import wire

FIGURES = custody.ROOT / "docs/figures"
JOBS = {"material": "prepare"}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def select(data, *keys):
    return {k: data[k] for k in keys}


def item(row):
    i = row["id"]
    p = release.ticket(i)
    data = dict(
        row,
        job=p["job"],
        source=p["revision"],
        decision=p["identity"],
        window=p["window"],
        prior=p["budget"]["digest"],
        schedule=p["schedule"],
        maximum=p["seconds"],
        reserve=p["reserve"],
        start=p["start"],
        goal=p["end"],
        forecast=p["storage"]["reserved_ceiling"],
    )
    if row["outcome"] == "completed":
        obj = release.evidence(i, p)
        d = obj["data"]
        samples = obj["samples"]
        size = obj["storage"]
        restored = check(read_json(custody.folder() / "restored" / f"{i}.json"), d["restore"])
        data.update(
            evidence=obj["identity"],
            device=d["device"],
            applied=d["applied"],
            durable=d["durable"],
            checkpoint=d["checkpoint"],
            restored=restored["checkpoint"],
            restore_seconds=restored["seconds"],
            peak=d["memory"]["peak"],
            allocated=max(v["allocated"] for v in size),
            free=min(v["free"] for v in size),
            samples=len(samples),
            ac=all(v["on_ac"] for v in samples),
            thermal=sum(v["thermal_warning"] for v in samples),
            minimum_speed=min(v["cpu_speed_limit"] for v in samples),
            minimum_free_percent=min(v["memory_free_percent"] for v in samples),
            max_swap_mib=max(v["swap_used_mib"] for v in samples),
            swap_growth_mib=max(v["swap_used_mib"] for v in samples) - samples[0]["swap_used_mib"],
        )
        if p["job"] in book.TRAIN:
            data.update(
                reason=d["reason"],
                reconstructed=d["replayed"],
                saves=len(d["saves"]),
                save_seconds=sum(v for u, v in d["saves"]),
            )
    elif row["outcome"] == "failed":
        failed = check(read_json(custody.folder() / "failed" / f"{i}.json"))
        require(failed["decision"] == p["identity"] and failed["ledger"] == i, "unmatched failure")
        data.update(
            error=failed["error"],
            evidence=failed["identity"],
            samples=len(failed["samples"]),
            sampled_memory=max((r["memory"] for r in failed["samples"]), default=0),
        )
    return data


def accounting(rows, tail):
    closed = [r for r in rows if r["id"] <= tail]
    attempts = [item(r) for r in closed if r["id"] > policy.TAIL]
    balance = budget(closed)
    end = datetime.fromisoformat(closed[-1]["finish_utc"]).timestamp()
    clock = policy.clock(closed, end)
    return dict(
        tail=tail,
        through=closed[-1]["finish_utc"],
        wall=end - policy.RECEIVED,
        charged=clock["spent"],
        remaining=clock["left"],
        limit=policy.ACTIVE,
        before=budget(policy.history(closed)),
        after=balance,
        attempts=attempts,
    )


def preparation(x):
    s = x.prepared["summary"]
    audit = s["audit"]
    tables = {}
    for k, v in audit["tables"].items():
        # Keep aggregate performance of a first-word lookup, never the surface strings.
        if k == "routing/first_word":
            tables[k] = dict(select(v, "n", "correct", "accuracy"), levels=len(v["counts"]))
        else:
            tables[k] = v
    return dict(
        **select(
            s,
            "counts",
            "version",
            "corpus",
            "prior",
            "start",
            "end",
            "natural",
            "work",
            "order",
            "added_targets",
            "events",
            "source",
            "reserved",
            "research",
            "fresh",
            "partial",
            "steps",
            "validation_seconds",
        ),
        audit=dict(audit, tables=tables),
        changed=len(s["changed"]),
        independent=x.prepared["research"]["seal"],
        new=x.prepared["fresh"]["seal"],
        reference=x.origin["rate"],
        previous=x.frozen.prepared["summary"]["counts"],
        compare_text=dict(
            extension=fingerprint(
                [r["work"] for r in old.source_order(x.historical) if r["stream"] == "text"]
            ),
            deliberation=x.frozen.prepared["summary"]["natural"],
        ),
        matching_text_batches=24487,
    )


MATERIAL = "8ba78f46f069195e9d98159ed6dfdf5199a2a04a2d4fb52bc00df78ae074ff1f"
WINDOW = "541b65e6e0b75252bf73eceadef397fefd7c664df7dddbcdf4a5e5e2c6df9bdc"
REVISION = "23d7e6ebed6097b6cbe15afeac5650217064c2b9"
SOURCE = "f2cd609407fa22d0c154136c61828674d92cbf609cdaf9e4f0e8b8ba9786e421"


def verify_accounting(t, job):
    baseline = check(
        read_json(FIGURES / "iii-deliberation-result.json"),
        "f214f84dcc60817f19c377647e03811e5f23ffc37be0aec71418b1beeb5364a0",
    )
    a = t["attempts"]
    require(
        a
        and t["before"] == baseline["ledger"]["after"]
        and t["tail"] == t["after"]["tail"] == a[-1]["id"]
        and a[-1]["job"] == job
        and t["through"] == a[-1]["finish_utc"]
        and a[-1]["outcome"] == "completed"
        and a[0]["window"] == release.INITIAL
        and a[0]["evidence"] == release.FAILURE
        and a[0]["prior"] == policy.PREFIX
        and a[0]["outcome"] == "failed"
        and a[1]["prior"] == release.FAILED_PREFIX
        and all(r["source"] == REVISION and r["window"] == WINDOW for r in a[1:])
        and t["limit"] == policy.ACTIVE,
        "unmatched ledger prefix or tail",
    )
    balance = policy.ACTIVE
    last = policy.RECEIVED
    for i, r in enumerate(a, policy.TAIL + 1):
        start = datetime.fromisoformat(r["start_utc"]).timestamp()
        end = datetime.fromisoformat(r["finish_utc"]).timestamp()
        j = policy.JOBS[r["job"]]
        require(
            i == r["id"]
            and r["phase"] == j.phase
            and last <= start <= end <= policy.DEADLINE
            and 0 < r["seconds"] <= r["maximum"] <= j.cap
            and r["reserve"] == j.reserve
            and r["maximum"] + j.reserve <= balance
            and start + r["maximum"] + j.reserve + 90 < policy.DEADLINE
            and r["forecast"] <= policy.receipt()["maximum_allocated"],
            "invalid job clock",
        )
        if r["outcome"] == "completed":
            require(
                0 < r["peak"] <= 11 * 2**30
                and r["ac"]
                and r["samples"] > 0
                and r["free"] >= 17 * 2**30
                and 0 < r["allocated"] <= r["forecast"]
                and r["start"] <= r["durable"] <= r["applied"] <= r["goal"]
                and r["restore_seconds"] > 0,
                "missing restoration or invalid resource use",
            )
        else:
            require(r["outcome"] in ("interrupted", "failed"), "unclosed attempt")
        balance -= r["seconds"]
        last = end
    require(
        isclose(t["wall"], last - policy.RECEIVED)
        and isclose(t["remaining"], balance)
        and isclose(t["charged"] + balance, t["limit"])
        and t["charged"] == sum(r["seconds"] for r in a)
        and isclose(
            t["after"]["remaining_seconds"] + t["charged"], t["before"]["remaining_seconds"]
        ),
        "unaccounted elapsed or active time",
    )


def verify_material(d):
    from scripts.iii_deliberation_report import public as previous

    base = previous("preparation")
    c = d["counts"]
    teacher.validate_counts(c)
    a = d["audit"]
    t = a["tables"]
    k = a["coverage"]
    upper = d["new"]
    require(
        d["steps"] == 27208
        and d["changed"] == 2721
        and d["matching_text_batches"] == 24487
        and d["added_targets"] == 24487 * 4096
        and all(
            d[i] == base["work"][i]
            for i in ("natural", "order", "start", "end", "steps", "research", "validation_seconds")
        )
        and all(d[i] != base["work"][i] for i in ("work", "events", "reserved"))
        and d["corpus"] == base["corpus"]
        and d["reference"] == base["rate"]
        and d["source"] == base["pending"]
        and set(d["compare_text"].values()) == {d["natural"]}
        and d["independent"] == base["research"]
        and fingerprint(d["independent"]) == d["research"]
        and fingerprint(upper) == d["fresh"]
        and (
            upper["roots"],
            upper["autonomous"],
            upper["required"],
            upper["ordered"],
            upper["practical"],
            upper["continuations"],
        )
        == (160, 2048, 1280, 256, 10, 4)
        and upper["prior"] == base["work"]["reserved"]
        and (
            d["source"]["family"],
            d["source"]["world"],
            d["source"]["remaining"],
            d["source"]["delivered"],
        )
        == ("conditional", 167, 0, 1),
        "mismatched control, carry or independent panels",
    )
    require(
        (c["rows"], c["routing"], c["calls"], c["returns"]) == (43536, 38108, 20066, 25494)
        and all(c[i] == d["previous"][i] for i in ("rows", "routing", "calls", "returns"))
        and sum(a["families"].values()) == c["rows"]
        and (a["distinct"]["roots"], a["distinct"]["read_pairs"], a["distinct"]["routing_groups"])
        == (10884, 1360, 676)
        and set(k["writes"]) == set(map(str, range(1, 9)))
        and sum(k["writes"].values()) == c["calls"]
        and k["writes"]["8"] == sum(c[f"bounded/{j}"] for j in (1, 2, 3))
        and sum(k["depth"].values()) == sum(k["length"].values()) == c["rows"]
        and max(map(int, k["length"])) <= 128,
        "incomplete accepted exposure",
    )
    for name, v in t.items():
        require(
            0 < v["correct"] <= v["n"] and v["correct"] / v["n"] == v["accuracy"],
            "bad majority rate",
        )
        if "counts" in v:
            rows = v["counts"].values()
            require(
                sum(map(max, (r.values() for r in rows))) == v["correct"]
                and sum(sum(r.values()) for r in rows) == v["n"],
                "category accounting",
            )
        if name.startswith("focused/"):
            require(
                v["n"] == 2704
                and v["correct"] == 1352
                and all(r["call"] == r["direct"] for r in v["counts"].values()),
                "focused association",
            )
    require(
        t["routing/keyword"]["n"] == 38108
        and t["routing/keyword"]["accuracy"] < 0.8
        and all(
            t["reduction/" + name]["accuracy"] <= 0.35
            for name in ("setting", "directive", "surface", "depth", "quarter", "clock")
        )
        and all(set(v) == set(k["writes"]) for v in t["reduction/quarter"]["counts"].values())
        and all(
            set(v.values()) == {169} and set(v) == {"0", "2", "3", "4"}
            for v in t["integrated/downstream"]["counts"].values()
        ),
        "incidental correlation or missing task",
    )


def validate_report(obj, stage):
    check(obj)
    t = obj["accounting"]
    d = obj["data"]
    job = JOBS[stage]
    require(
        obj["version"] == policy.VERSION
        and obj["stage"] == stage
        and obj["window"] == WINDOW
        and obj["revision"] == REVISION
        and obj["source"] == SOURCE
        and obj["material"] == MATERIAL
        and obj["receipt"] == release.RECEIPT
        and obj["origin"] == policy.ORIGIN
        and obj["previous"] == policy.COMPARATOR,
        "wrong treatment, control or operator scope",
    )
    verify_accounting(t, job)
    verify_material(d)
    return obj


PUBLISHED = {"material": "48462b111a61aeab5bbbfdf60c20a17b9c421d342bde34e1506c2d501f2fd4f0"}


def public(stage):
    obj = check(read_json(FIGURES / f"iii-compositional-{stage}.json"), PUBLISHED[stage])
    return validate_report(obj, stage)


def rebuild(rows, w, x, stage):
    tail = x.history.done[JOBS[stage]]
    d = preparation(x)
    info = accounting(rows, tail)
    return validate_report(
        sign(
            wire(
                dict(
                    stage=stage,
                    version=w["version"],
                    window=w["identity"],
                    receipt=w["receipt"]["identity"],
                    revision=w["revision"],
                    source=fingerprint(w["source"]),
                    origin=w["origin"]["checkpoint"],
                    previous=w["comparison"],
                    material=fingerprint(x.prepared),
                    lineage=release.ticket(tail)["run"],
                    data=d,
                    accounting=info,
                )
            )
        ),
        stage,
    )


def reconstruct(stages):
    with exclusive(run_path() / "run.lock"), exclusive(artifact_home() / "compute.lock"):
        rows = entries()
        require(all(r["finish_utc"] for r in rows), "unsettled campaign")
        w = release.read_window(pinned=False)
        x = release.context(rows, w)
        require(
            not x.intent and not x.trail.pending and not x.trail.partial, "incomplete checkpoint"
        )
        observed = [rebuild(rows, w, x, stage) for stage in stages]
        require(
            entries() == rows and release.read_window(pinned=False) == w, "source or ledger changed"
        )
        return observed


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=JOBS)
    cli.add_argument("--private", action="store_true")
    args = cli.parse_args()
    z = reconstruct([args.stage])[0] if args.private else public(args.stage)
    print(json.dumps(z, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
