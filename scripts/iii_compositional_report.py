"""Reconstruct signed public III.3 aggregates. Private replay requires idle, closed rows."""

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
from math import isclose

from cahokia.campaign import artifact_home, iii_budget
from cahokia.iii.accounting import entries, budget, exclusive
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json, sign
from cahokia.iii.config import fingerprint
from scripts import iii_deliberation_review as review
from scripts.compositional import custody, policy, release, teacher, judgement
from scripts.deliberation import spec, material as old, judgement as historical
from scripts.retention import judgment
from scripts.retention import book
from scripts.retention.custody import wire

FIGURES = custody.ROOT / "docs/figures"
JOBS = {"material": "prepare", "origin": "baseline"}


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


def native(x, job):
    d, dev, held = judgement.records(x, job)
    subjects, _ = review.historical(x)
    subjects["deliberation"] = historical.records(x.frozen)[1:]
    if job == "review":
        subjects["origin"] = judgement.records(x, "baseline")[1:]
    else:
        subjects["binding"] = historical.records(x.frozen, "baseline")[1:]
    panels = {}
    comparisons = {}
    for i, (name, r, split, folder, s) in enumerate(
        (
            ("standard", dev, "development", "reviews", d["development"]["standard"]),
            ("transfer", held, "transfer", "transfer", d["transfer"]),
        )
    ):
        observed = d["semantic"][folder]
        programs = {key: tuple(map(tuple, tape)) for key, tape in observed["programs"].items()}
        require(all(fingerprint(v) == k for k, v in programs.items()), "different program in audit")
        panels[name] = review.native(r, split, s, programs, observed)
        panels[name]["clean_numeric"] = review.clean_numeric(panels[name])
        comparisons[name] = {k: review.compare(v[i], r) for k, v in subjects.items()}
    r = d["development"]
    out = dict(
        panels=panels,
        comparisons=comparisons,
        observed=d["observed"],
        arithmetic=d["arithmetic"],
        display_and_clock=d["contrasts"]["summary"],
        state={split: judgment.state_counts(v) for split, v in d["state"].items()},
        elementary=r["longitudinal"],
        transition=d["transition"],
        composition=d["composition"],
        foundation=r["standard"]["official"],
        companion=select(
            r["companion"], "checks", "passed", "language", "verified_long", "joint_per_scenario"
        ),
        strata={
            k: select(
                v, "action_pairs", "competency", "conditions", "numeric", "temporal_and_state"
            )
            for k, v in (("standard", r["standard"]), ("transfer", d["transfer"]))
        },
        focus={
            k: select(v, "by_width", "complete", "counts", "groups") for k, v in r["focus"].items()
        },
    )
    if job == "baseline":
        fork = judgement.read(x, "fork")
        out["fork"] = select(fork, "next", "tensors", "rates", "linked", "engineering")
    return out


MATERIAL = "8ba78f46f069195e9d98159ed6dfdf5199a2a04a2d4fb52bc00df78ae074ff1f"
LINEAGE = "69b0c126d5f63ed93bb2ec34b1bac170b2c38d13cac0f263ecfcaf3bdf47279e"
FORK = "17764255832ebb57bbe5694a1d73199b7111e2f8d751e4a847e39c83431f4b48"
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
    increment = iii_budget(a)
    for pool in ("data", "broad", "other"):
        used = pool + "_seconds"
        left = pool + "_remaining_seconds"
        require(
            isclose(t["after"][used] - t["before"][used], increment[used], abs_tol=1e-7)
            and isclose(t["before"][left] - t["after"][left], increment[used], abs_tol=1e-7),
            "disagreement with the campaign pool",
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
                r["device"]["device"] == "Apple M3 Pro" and r["device"]["mlx"] == "0.32.5",
                "different backend",
            )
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


def native_references(origin):
    """Bind both halves of each published paired result to the actual measured panels."""
    historical_base = check(
        read_json(FIGURES / "iii-deliberation-baseline.json"),
        "0aebf4f35ef814842b4f47a81e57386b44e81394d048ed51dfe10f44130dc1f2",
    )
    historical_end = check(
        read_json(FIGURES / "iii-deliberation-review.json"),
        "3fc942413c513f57d412740495f96a318672badd1586a0ffc162aaf94f305300",
    )
    before = {}
    migrated = None if origin else public("origin")["data"]["panels"]
    for key in ("standard", "transfer"):
        a = historical_base["panels"][key]
        refs = dict(
            parent=a["parent"],
            control=a["control"],
            deliberation=historical_end["panels"][key]["candidate"],
        )
        if origin:
            refs["binding"] = a["transition"]
        else:
            refs["origin"] = migrated[key]
        before[key] = refs
    return before


def verify_native(d, job):
    from scripts import iii_native_pairs

    origin = job == "baseline"
    require(
        d["transition"] == origin
        and not d["composition"]
        and (d["observed"] == policy.ORIGIN) == origin,
        "unmatched assessment",
    )
    references = native_references(origin)
    for k, split in (("standard", "development"), ("transfer", "transfer")):
        v = d["panels"][k]
        review.validate_panel(v, split)
        require(
            review.clean_numeric(v) == v["clean_numeric"]
            and v["checkpoint"] == d["observed"]
            and v["update"] == (spec.BASE if origin else spec.END),
            "unmatched native source",
        )
        controls = d["comparisons"][k]
        require(set(controls) == set(references[k]), "missing reference")
        for name, info in controls.items():
            iii_native_pairs.verify(info["distribution"], info["pairs"])
            ref = references[k][name]
            for role, panel in (("before", ref), ("after", v)):
                require(
                    info["pairs"]["numeric"]["rows"][role] == review.clean_numeric(panel)
                    and info["pairs"]["current"]["rows"][role]
                    == panel["families"]["records"]["supported"],
                    "paired success counts disagree with native margins",
                )
    if origin:
        fork = d["fork"]
        for depth, commit in zip(("1", "2", "3"), (1, 2, 2), strict=True):
            path = fork["engineering"]["paths"][depth]
            require(
                path["commit"] == commit
                and path["dispatched"] == 1
                and len(path["cached"]) == 2
                and all(
                    v["writer"] <= 0.25 and max(v["next"], v["marker"]) < 0.10
                    for v in path["cached"]
                ),
                "changed commitment or failed causal cache check",
            )
        g = fork["engineering"]["gradients"]
        require(
            fork["linked"] == FORK
            and fork["tensors"] == dict(model=policy.MODEL, optimizer=policy.OPTIMIZER)
            and fork["next"]["schedule"] == ["text", 18823, 1]
            and fork["next"]["loss"] == 3.5240988731384277
            and all(v > 0 for v in g["bounded"]["eighth"].values())
            and all(v > 0 for v in g["elapsed"]["activity"].values()),
            "changed incoming tensors or gradients",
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
        and obj["lineage"] == (policy.LINEAGE if stage == "material" else LINEAGE)
        and obj["receipt"] == release.RECEIPT
        and obj["origin"] == policy.ORIGIN
        and obj["previous"] == policy.COMPARATOR,
        "wrong treatment, control or operator scope",
    )
    verify_accounting(t, job)
    if stage == "material":
        verify_material(d)
    else:
        material = public("material")
        attempts = t["attempts"]
        first = material["accounting"]["attempts"]
        require(
            attempts[: len(first)] == first
            and attempts[len(first)]["prior"] == material["accounting"]["after"]["digest"]
            and obj["material"] == material["material"],
            "different source or ledger prefix",
        )
        if stage == "origin":
            require(
                attempts[-1]["restored"] == attempts[-1]["checkpoint"] == FORK,
                "wrong comparator origin",
            )
        verify_native(d, job)
    return obj


PUBLISHED = {
    "material": "48462b111a61aeab5bbbfdf60c20a17b9c421d342bde34e1506c2d501f2fd4f0",
    "origin": "eef317667b5f44a3cb1c08af287fe1026b88137e0b788c5040624d238d0642b4",
}


def public(stage):
    obj = check(read_json(FIGURES / f"iii-compositional-{stage}.json"), PUBLISHED[stage])
    return validate_report(obj, stage)


def rebuild(rows, w, x, stage):
    job = JOBS[stage]
    tail = x.history.done[job]
    d = preparation(x) if stage == "material" else native(x, job)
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


@contextmanager
def idle():
    """Open one internally consistent prefix for any group of private measurements."""
    with exclusive(run_path() / "run.lock"), exclusive(artifact_home() / "compute.lock"):
        rows = entries()
        require(all(r["finish_utc"] for r in rows), "unsettled campaign")
        w = release.read_window(pinned=False)
        x = release.context(rows, w)
        require(
            not x.intent and not x.trail.pending and not x.trail.partial, "incomplete checkpoint"
        )
        yield rows, w, x
        require(
            entries() == rows and release.read_window(pinned=False) == w, "source or ledger changed"
        )


def reconstruct(stages):
    with idle() as state:
        return [rebuild(*state, stage) for stage in stages]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=JOBS)
    cli.add_argument("--private", action="store_true")
    args = cli.parse_args()
    z = reconstruct([args.stage])[0] if args.private else public(args.stage)
    print(json.dumps(z, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
