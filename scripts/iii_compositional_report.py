"""Reconstruct signed public III.3 aggregates. Private replay requires idle, closed rows."""

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
import json
from math import isclose, isfinite
from statistics import fmean, median

from cahokia.campaign import artifact_home, iii_budget
from cahokia.iii.accounting import entries, budget, exclusive
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json, sign
from cahokia.iii.config import fingerprint
from cahokia.iii.protocol import validate, verify_scope
from cahokia.iii.schedule import rate_fraction
from scripts import iii_binding_training as timing, iii_extension_report as base
from scripts import iii_deliberation_training as prior, iii_deliberation_review as review
from scripts.compositional import (
    custody,
    policy,
    release,
    teacher,
    judgement,
    reconstitution,
    portable,
)
from scripts.confluence_analysis import concentration
from scripts.deliberation import runtime, spec, material as old, judgement as historical
from scripts.retention import judgment
from scripts.retention import book, progress
from scripts.retention.custody import wire

FIGURES = custody.ROOT / "docs/figures"
THROUGH = {"qualification": policy.COVER, "midpoint": policy.SLICES[0], "training": spec.END}
JOBS = {"material": "prepare", "origin": "baseline", "native": "review"}


JOBS["recovery"] = JOBS["power"] = "train"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def select(data, *keys):
    return {k: data[k] for k in keys}


def stopped(row, plan, failure):
    """Read the signed applications and completed publications even without a closing save."""
    from cahokia.iii.manager import receipts

    folder = custody.folder()
    i = row["id"]
    b = plan["boundary"]
    path = folder / "steps" / f"{i}.jsonl"
    steps = list(receipts(path, incomplete=True)) if path.exists() else []
    saves = [
        pub
        for file in sorted((folder / "published").glob("*.json"))
        if (pub := check(read_json(file)))["ledger"] == i
    ]
    applied = plan["start"] + len(steps)
    durable = int(saves[-1]["generation"][1:13]) if saves else b["durable"]
    checkpoints = [b["checkpoint"]] + [s["state"] for s in saves]
    tail = b["tail"] + [r["identity"] for r in steps]
    pending = tail[durable - b["durable"] :]
    require(
        (not steps or steps[0]["previous"] == b["continuity"])
        and all(
            r["ledger"] == i and r["decision"] == plan["identity"] and r["update"] == j
            for j, r in enumerate(steps, plan["start"] + 1)
        )
        and all(
            p["parent"] == checkpoints[j]
            and b["durable"] < (u := int(p["generation"][1:13])) <= applied
            and p["chain"] == tail[u - b["durable"] - 1]
            for j, p in enumerate(saves)
        )
        and len(pending) == applied - durable
        and applied <= plan["end"],
        "invalid halted training journal or publication",
    )
    record = dict(
        applied=applied,
        durable=durable,
        checkpoint=checkpoints[-1],
        continuity=steps[-1]["identity"] if steps else b["continuity"],
        pending=len(pending),
        tail_digest=fingerprint(pending),
        serialized=[[int(s["generation"][1:13]), s["seconds"]] for s in saves],
    )
    if failure["detail"] == "AC disconnected":
        from scripts import iii_compositional_health as health

        require(failure["error"] == "LimitExceeded", "invalid power stop")
        record.update(fault="AC disconnected", periodic=[])
        if "reconstitution" in plan:
            from scripts.iii_compositional_recovery import abandoned

            record["abandoned"] = abandoned(folder, plan, failure)
        for step in steps:
            if not step["health"]:
                continue
            path = folder / "periodic" / f"{i}-{step['update'] - 1}.json"
            review = check(read_json(path), step["health"])
            require(
                review["chain"] == step["previous"] and review["decision"] == plan["identity"],
                "unbound screen before power stop",
            )
            validate(review["review"])
            verify_scope(review["review"], plan["evaluation"]["health"])
            record["periodic"].append(health.measure(review["review"], health.historical()))
    restore = folder / "restored" / f"{i}.json"
    if restore.exists():
        result = check(read_json(restore))
        require(
            result["ledger"] == i
            and result["decision"] == plan["identity"]
            and result["checkpoint"] == b["checkpoint"]
            and result["run"] == plan["run"]
            and result["tensors"] == b["tensors"]
            and result["proof"] == b["next"],
            "lost incoming proof for interrupted ticket",
        )
        record.update(restored=result["checkpoint"], restore_seconds=result["seconds"])
    else:
        require(not steps and not saves, "applied without a restoration proof")
    # A guard raises before Monitor can append its stopping observation. Publish
    # only the completed samples and the exception class, with no imputed values.
    samples, sizes = failure["samples"], failure["storage"]
    if samples:
        swap = [v["swap_used_mib"] for v in samples]
        record.update(
            ac=all(v["on_ac"] for v in samples),
            thermal=sum(v["thermal_warning"] for v in samples),
            minimum_speed=min(v["cpu_speed_limit"] for v in samples),
            minimum_free_percent=min(v["memory_free_percent"] for v in samples),
            max_swap_mib=max(swap),
            swap_growth_mib=max(swap) - swap[0],
            first_swap_mib=swap[0],
            last_two_swap_mib=swap[-2:],
        )
    if sizes:
        record.update(
            allocated=max(v["allocated"] for v in sizes), free=min(v["free"] for v in sizes)
        )
    return record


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
                saves=d["saves"],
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
        if p["job"] in book.TRAIN:
            data.update(stopped(row, p, failed))
    if "supply" in p and row["outcome"] in ("completed", "failed"):
        require(p["supply"] == portable.SUPPLY, "different power admission")
        samples = obj["samples"] if row["outcome"] == "completed" else failed["samples"]
        data.update(supply=p["supply"], battery=sum(not s["on_ac"] for s in samples))
        if row["outcome"] == "failed":
            if failed["error"] == "ArithmeticError" and failed["detail"] in {
                "interrupted replay mismatch in " + k for k in reconstitution.NUMERICAL
            }:
                data.update(fault=failed["detail"])
            elif portable.guard_stop(failed):
                data.update(fault=failed["detail"])
            elif portable.device_reset(failed):
                data.update(fault="Metal command buffer reset")
                if "interval" in p:
                    from .iii_compositional_recovery import interrupted_rows

                    data["partial"] = interrupted_rows(i, p)
        if p.get("interval"):
            data.update(interval=p["interval"])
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


def health(x):
    idx = x.history.done["qualify"]
    p = release.ticket(idx)
    d = release.evidence(idx, p)["data"]
    q = d["qualification"]
    record = q["health"]
    validate(record)
    verify_scope(record, p["evaluation"]["health"])
    require(
        record["binding"]
        == dict(run=p["run"], ledger=idx, decision=p["identity"], checkpoint=d["checkpoint"]),
        "incorrect qualification source",
    )
    observed = [r for g in record["roots"] for r in g["rows"]]
    plain = [v for v in observed if v["condition"] == "autonomous"]
    known = [v for v in observed if v["condition"] == "verified"]
    require(
        q["read"] == sum(v["exact"] for v in known) and q["verified"] == len(known),
        "reading result changed",
    )
    return dict(
        ledger=idx,
        **select(q, "checks", "passed", "updates", "events", "verified", "read", "mean_event_loss"),
        roots=len(record["roots"]),
        documents=len(record["documents"]),
        terminated=sum(v["stopped"] for v in plain),
        autonomous=len(plain),
    )


def measured(rows):
    nll = Counter()
    counts = Counter()
    for r in rows:
        for k, t in r["losses"].items():
            nll[k] += t["nll"]
            counts[k] += t["count"]
    return {k: dict(n=v, nll=nll[k], mean=nll[k] / v if v else None) for k, v in counts.items()}


def trends(rows):
    """Keep each complete timing block intact, including the part before the first save."""
    out = []
    for start in range(0, len(rows), runtime.BLOCK):
        block = rows[start : start + runtime.BLOCK]
        group = {}
        for stream in ("text", "event"):
            part = [r for r in block if r["stream"] == stream]
            group[stream] = dict(
                n=len(part),
                loss=fmean(r["loss"] for r in part),
                norm=fmean(r["gradient_norm"] for r in part),
                clipped=sum(r["clip_multiplier"] < 1 for r in part),
                multiplier=fmean(r["clip_multiplier"] for r in part),
            )
        out.append(
            dict(start=block[0]["update"], end=block[-1]["update"], losses=measured(block), **group)
        )
    return out


def restarts(x, rows):
    """Join each fresh process to its restored checkpoint and the first new work it applied."""
    starts = []
    for i, r in enumerate(rows):
        ledger = r["ledger"]
        if i and rows[i - 1]["ledger"] == ledger:
            continue
        p = x.history.attempts[ledger]
        b = p["boundary"]
        restore = check(read_json(x.folder / "restored" / f"{ledger}.json"))
        require(
            restore["ledger"] == ledger
            and restore["checkpoint"] == b["checkpoint"]
            and restore["run"] == x.parent.run["identity"]
            and restore["decision"] == p["identity"]
            and restore["tensors"] == b["tensors"]
            and restore["proof"] == b["next"]
            and b["applied"] == p["start"] == r["update"] - 1
            and r["previous"] == b["continuity"]
            and b["durable"] + len(b["tail"]) == b["applied"],
            "unverified process restart",
        )
        first = rows[b["durable"] - spec.BASE]
        require(
            first["work"] == b["next"]["work"]
            and first["lr_fraction"] == b["next"]["fraction"]
            and first["depth"] == b["next"]["schedule"][2]
            and first["stream"] == b["next"]["schedule"][0],
            "different first applied work",
        )
        starts.append(
            dict(
                ledger=ledger,
                checkpoint=restore["checkpoint"],
                tensors=restore["tensors"],
                durable=b["durable"],
                recovered=len(b["tail"]),
                **({"recovered_digest": fingerprint(b["tail"])} if b["tail"] else {}),
                first=r["update"],
                work=r["work"],
                scheduled=b["next"],
                measured_loss=first["loss"],
                prior_chain=b["continuity"],
                first_chain=r["identity"],
            )
        )
    return starts


def block_details(blocks, suffix, controls):
    for k, b in enumerate(blocks):
        part = slice(k * runtime.BLOCK, (k + 1) * runtime.BLOCK)
        b["ledgers"] = sorted({r["ledger"] for r in suffix[part]})
        b["cold_text"] = sum(r["cold"] for r in suffix[part] if r["stream"] == "text")
        b["cold_event"] = b["cold"] - b["cold_text"]
        if b["diagnostic"]:
            b["strata"] = timing.compare_timing(suffix[part], controls[part])
    return blocks


def training(x, through):
    suffix = x.trail.rows[: through - spec.BASE]
    coverage = prior.boundary(x, through)
    require(
        coverage["durable"] == through and coverage["applied"] == through and not coverage["tail"],
        "missing published boundary",
    )
    publications = base.publications(x.folder, through, x.parent.state["identity"])
    tail = publications[-1]["ledger"]
    charge = sum(
        r["seconds"]
        for r in entries()
        if policy.TAIL < r["id"] <= tail and release.ticket(r["id"])["job"] in book.TRAIN
    )
    cursor = spec.START
    total = Counter()
    controls = x.frozen.trail.rows[: len(suffix)]
    # The read-only no-gradient proof uses a different kernel than an application.
    # The two *training* kernels must match before the first changed work item.
    require(
        all(
            r["stream"] == "text"
            and all(
                r[k] == s[k]
                for k in (
                    "update",
                    "work",
                    "loss",
                    "gradient_norm",
                    "depth",
                    "lr_fraction",
                    "clip_multiplier",
                )
            )
            for r, s in zip(suffix[:5], controls[:5], strict=True)
        )
        and suffix[5]["stream"] == "event"
        and suffix[5]["work"] != controls[5]["work"],
        "premature difference from frozen Deliberation",
    )
    natural = []
    from scripts import iii_compositional_health as screens

    health_checks = []
    references = screens.historical()
    last = x.parent.state["chain"]
    elapsed = x.prepared["summary"]["validation_seconds"]
    for n, (r, before) in enumerate(zip(suffix, controls, strict=True)):
        cfg = x.parent.config
        stream, index, d = cursor.next(cfg)
        decision = x.history.attempts[r["ledger"]]
        require(
            r["previous"] == last
            and r["decision"] == decision["identity"]
            and decision["start"] < r["update"] <= decision["end"]
            and isfinite(r["loss"])
            and r["loss"] >= 0
            and 0 < r["gradient_norm"] < float("inf")
            and r["clip_multiplier"] == min(1.0, cfg.training.clip_norm / r["gradient_norm"])
            and r["lr_fraction"]
            == before["lr_fraction"]
            == rate_fraction(cfg, cursor, spec.TARGETS, opening=16)
            and (("movement" in r) == (stream == "event" and cursor.event_steps % 32 == 0))
            and (bool(r["health"]) == (elapsed >= cfg.training.validation_seconds))
            and 0 < r["synchronized_seconds"] <= r["active_seconds"] < float("inf"),
            "incorrect optimizer step, clock, periodic or displacement sample",
        )
        last = r["identity"]
        elapsed = (0.0 if r["health"] else elapsed) + r["active_seconds"]
        require(
            r["stream"] == stream
            and r["depth"] == d
            and r["work"] == x.prepared["work"][n]
            and (stream == "text") == (r["work"] == before["work"])
            and r["update"] == spec.BASE + n + 1,
            "mismatched stream or control",
        )
        if stream == "event":
            require(
                fingerprint(r["exposure"]) == x.prepared["events"][index - 2091], "changed event"
            )
        else:
            natural.append(r["work"])
        if r["health"]:
            path = x.folder / "periodic" / f"{r['ledger']}-{r['update'] - 1}.json"
            v = check(read_json(path), r["health"])["review"]
            health_checks.append(screens.measure(v, references))
        cursor = cursor.applied(x.parent.config)
        total.update(r["exposure"])
    from scripts import iii_compositional_recovery as reconstruction

    replacements = []
    numerical = reconstruction.numerical_path(x, suffix, replacements)
    extra = {}
    if through > policy.COVER:
        extra = dict(
            early=screens.early(suffix, controls),
            replacements=replacements,
            effective_early=screens.early(numerical, controls)["candidate"],
            previous_windows=[
                measured(controls[i : i + runtime.BLOCK])
                for i in range(0, len(controls), runtime.BLOCK)
            ],
            recovery=published("recovery")["identity"],
            power=published("power")["identity"],
        )
    streams = progress.streams(numerical)
    seconds = sum(r["times"]["synchronized_seconds"] for r in streams.values())
    for k in streams:
        mult = [r["clip_multiplier"] for r in numerical if r["stream"] == k]
        streams[k]["clip"] = dict(minimum=min(mult), median=median(mult), mean=fmean(mult))
    require(
        coverage["checkpoint"] == publications[-1]["state"]
        and coverage["continuity"] == suffix[-1]["identity"] == publications[-1]["chain"]
        and coverage["next"]["schedule"] == list(cursor.next(x.parent.config)),
        "different durable proof",
    )
    blocks = runtime.blocks(suffix, x.origin["rate"]["rate"])
    if through > policy.COVER:
        for observed in public("progress")["observations"]:
            if observed["applied"] <= through:
                actual = suffix[observed["applied"] - spec.BASE - 1]
                require(
                    observed["journal"] == actual["identity"]
                    and all(
                        observed[key] == actual[key]
                        for key in (
                            "decision",
                            "ledger",
                            "stream",
                            "loss",
                            "gradient_norm",
                            "clip_multiplier",
                        )
                    ),
                    "live observation and signed journal differ",
                )
    outcomes = {row["id"]: row["outcome"] for row in entries()}
    for i, p in x.history.attempts.items():
        if i > tail or outcomes[i] != "completed":
            continue
        measurement = release.evidence(i, p)["data"]
        count = (measurement["applied"] - spec.BASE) // runtime.BLOCK
        require(
            measurement["blocks"] == blocks[:count]
            and p["schedule"]
            == fingerprint(x.prepared["work"][p["start"] - spec.BASE : p["end"] - spec.BASE]),
            "registered speed or work does not match the journal",
        )
    for timing_record, screen in zip(
        timing.health_clocks(x.folder, suffix), health_checks, strict=True
    ):
        require(timing_record["update"] == screen["update"], "unmatched health clock")
        screen.update(select(timing_record, "documents", "decoding"))
    block_details(blocks, suffix, controls)
    saves = [
        select(p, "update", "parent", "state", "chain", "ledger", "seconds") for p in publications
    ]
    return tail, dict(
        through=through,
        applied=len(suffix),
        checkpoint=coverage["checkpoint"],
        chain=coverage["continuity"],
        next=coverage["next"],
        cursor=vars(cursor),
        origin=x.parent.state["identity"],
        origin_next=x.parent.state["next"],
        origin_tensors=x.parent.state["tensors"],
        targets=4096 * cursor.text_steps,
        added=total["natural"],
        counts=dict(total),
        natural=fingerprint(natural),
        work=fingerprint([r["work"] for r in suffix]),
        qualification=health(x),
        restarts=restarts(x, suffix),
        publications=saves,
        periodic=health_checks,
        **extra,
        reference=x.origin["rate"]["rate"],
        streams=streams,
        losses=measured(numerical),
        charged=charge,
        charged_rate=total["natural"] / charge,
        synchronized_seconds=seconds,
        synchronized_rate=total["natural"] / seconds,
        blocks=blocks,
        movement=timing.movement(numerical) if any("movement" in r for r in suffix) else None,
        timing=timing.timing(suffix),
        depths=base.breakdown(numerical),
        warm=timing.matched_warm(suffix, controls),
        validation_seconds=elapsed,
        trends=trends(numerical),
        previous_losses=measured(controls),
        paired=timing.compare_timing(suffix, controls),
        rank=concentration.summarize({"candidate": numerical})["candidate"],
        practice=prior.practice_strata(numerical),
        remaining=spec.TARGETS - cursor.text_steps * 4096,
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
    else:
        out.update(
            patterns=r["patterns"],
            previous=r["paired"],
            transitions=r["transitions"],
            corrected_records=r["records"]["corrected"],
            records=r["records"]["elementary"],
            focus_change={key: r["focus"][key]["paired"] for key in ("base3", "names3")},
        )
    return out


MATERIAL = "8ba78f46f069195e9d98159ed6dfdf5199a2a04a2d4fb52bc00df78ae074ff1f"
LINEAGE = "69b0c126d5f63ed93bb2ec34b1bac170b2c38d13cac0f263ecfcaf3bdf47279e"
FORK = "17764255832ebb57bbe5694a1d73199b7111e2f8d751e4a847e39c83431f4b48"
WINDOW = "541b65e6e0b75252bf73eceadef397fefd7c664df7dddbcdf4a5e5e2c6df9bdc"
REVISION = "23d7e6ebed6097b6cbe15afeac5650217064c2b9"
SOURCE = "f2cd609407fa22d0c154136c61828674d92cbf609cdaf9e4f0e8b8ba9786e421"


RECOVERY_WINDOW = "bcb00c416cd8577a5d04db801a79b12ae174946273f7eed9188c39f3dd63c3c2"
RECOVERY_REVISION = "dcbed7de19404176ebc48dca3b5283f51f38506c"
RECOVERY_SOURCE = "a70c843ee0c2fb819eda296dedf16b358828daf562a18bea62c983349b3bf398"


POWER_WINDOW = "b44803e7d38fb2769d12c7480433e0f44e82de0ad8158538e5b725befced03ef"
POWER_REVISION = "e7fdea34a2d118768ec8fbd75e844859cce45bbc"
POWER_SOURCE = "943eb38fafcdffced0dcdd2974a834ee942268db2ae8546fa70769bb715faa9b"


PORTABLE_WINDOW = "825cd5e038d4e099343f3ee736e33baad0141bd9f9ae9e694a277baeb07c9c29"
PORTABLE_REVISION = "35b43894b27821bd89180f67638c1b13a34ee3af"
PORTABLE_SOURCE = "7f1bc6ef28448290ea0fe30ff68fcbb298f934c2c75f6196a52d6d4199964775"
LAST_AC_TICKET = 480
DEVICE_WINDOW = "2c0eba49742ddd43ec15e9ed4f682d0a9621d43342ffc41552f68db1250951a3"
DEVICE_REVISION = "82080befe04158bed723c21027048dcb14cb92f7"
DEVICE_SOURCE = "19ed263dafd1e8dc81fdbdff7dea17ba889baef936a5981e5415a49c5ed7043d"
LAST_PORTABLE_TICKET = 482


def executable(ledger):
    if ledger <= reconstitution.LAST:
        return WINDOW, REVISION, SOURCE
    if ledger <= reconstitution.POWER.replay:
        return RECOVERY_WINDOW, RECOVERY_REVISION, RECOVERY_SOURCE
    if ledger <= LAST_AC_TICKET:
        return POWER_WINDOW, POWER_REVISION, POWER_SOURCE
    if ledger <= LAST_PORTABLE_TICKET:
        return PORTABLE_WINDOW, PORTABLE_REVISION, PORTABLE_SOURCE
    return DEVICE_WINDOW, DEVICE_REVISION, DEVICE_SOURCE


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
        and all((r["window"], r["source"]) == executable(r["id"])[:2] for r in a[1:])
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
        if i > LAST_AC_TICKET and r["outcome"] != "interrupted":
            require(
                r["supply"] == portable.SUPPLY
                and 0 <= r["battery"] <= r["samples"]
                and (not r["samples"] or r["ac"] == (r["battery"] == 0)),
                "incorrect power source summary",
            )
        if r["outcome"] == "completed":
            require(
                r["device"]["device"] == "Apple M3 Pro" and r["device"]["mlx"] == "0.32.5",
                "different backend",
            )
            require(
                0 < r["peak"] <= 11 * 2**30
                and (i > LAST_AC_TICKET or r["ac"])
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


def verify_control_losses(d):
    """Natural batches match one for one. Procedure comparisons have different labels."""
    totals, costs = Counter(), Counter()
    windows = d["previous_windows"]
    series = d["trends"]
    reference = d["previous_losses"]
    require(len(windows) == len(series), "missing III.2 loss interval")
    for before, after in zip(windows, series, strict=True):
        require(
            set(before) == set(reference)
            and before["natural"]["n"] == after["losses"]["natural"]["n"]
            and before["termination"]["n"] == after["losses"]["termination"]["n"],
            "incorrect matched targets or presentation counts",
        )
        for name, loss in before.items():
            count, cost = loss["n"], loss["nll"]
            require(
                type(count) is int
                and count >= 0
                and isfinite(cost)
                and cost >= 0
                and (count > 0 or cost == 0)
                and loss["mean"] == (cost / count if count else None),
                "invalid preceding-control loss",
            )
            totals[name] += count
            costs[name] += cost
    for k, v in reference.items():
        require(
            totals[k] == v["n"] and isclose(costs[k], v["nll"]) and v["mean"] == v["nll"] / v["n"],
            "III.2 loss totals disagree",
        )
        for i, w in enumerate(d["early"]["previous"][:2]):
            group = windows[4 * i : 4 * i + 4]
            require(
                sum(u[k]["n"] for u in group) == w[k]["n"]
                and isclose(sum(u[k]["nll"] for u in group), w[k]["nll"]),
                "different early III.2 losses",
            )


def verify_trends(d):
    totals = Counter()
    nll = Counter()
    last = spec.BASE
    for i, segment in enumerate(d["trends"]):
        start = last + 1
        end = segment["end"]
        require(
            segment["start"] == start
            and end == min(d["through"], last + 400)
            and segment["event"]["n"] == (end - last + 4) // 10
            and segment["text"]["n"] + segment["event"]["n"] == end - last,
            "non-contiguous trend",
        )
        for k, v in segment["losses"].items():
            require(
                v["n"] >= 0
                and 0 <= v["nll"] < float("inf")
                and v["mean"] == (v["nll"] / v["n"] if v["n"] else None),
                "invalid loss",
            )
            totals[k] += v["n"]
            nll[k] += v["nll"]
        last = end
    require(last == d["through"], "incomplete loss history")
    for stream, s in d["streams"].items():
        rows = [r[stream] for r in d["trends"]]
        require(
            sum(r["n"] for r in rows) == s["n"]
            and sum(r["clipped"] for r in rows) == s["clipped"]
            and isclose(sum(r["n"] * r["loss"] for r in rows) / s["n"], s["mean_loss"])
            and isclose(sum(r["n"] * r["multiplier"] for r in rows) / s["n"], s["clip"]["mean"]),
            "trend statistics disagree with stream",
        )
        concentration.verify_stream(stream, d["rank"][stream], s, loss=s["mean_loss"])
        for k, count in s["labels"].items():
            v = d["losses"][k]
            require(
                v["n"] == totals[k] == count
                and isclose(nll[k], v["nll"])
                and v["mean"] == (v["nll"] / count if count else None),
                "unaccounted label",
            )
    require(
        sum(totals[k] for k in ("opcode", "left", "right")) == totals["fields"]
        and isclose(sum(nll[k] for k in ("opcode", "left", "right")), nll["fields"], rel_tol=2e-6)
        and totals["termination"] == d["counts"]["rows"],
        "instruction or stop loss mismatch",
    )


def verify_recovery(attempts, restarts, publications):
    """Match the first reconstructed save to the terminal digest of the preceding journal."""
    for i, a in attempts.items():
        if a["outcome"] == "failed":
            completed = [[r["update"], r["seconds"]] for r in publications if r["ledger"] == i]
            require(
                a["serialized"] == completed
                and a["start"] <= a["applied"] <= a["goal"]
                and a["applied"] - a["durable"] == a["pending"] >= 0
                and (not completed or a["durable"] == completed[-1][0])
                and 0 <= a["sampled_memory"] <= 11 * 2**30,
                "inconsistent halted ticket",
            )
    for x in restarts:
        a = attempts[x["ledger"]]
        require(
            a.get("reconstructed", x["recovered"]) == x["recovered"],
            "reconstruction count mismatch",
        )
        if not x["recovered"]:
            continue
        # When an interrupted replay stops before making a new application, its
        # successor still has to bind the same applied head.
        prior = max(i for i in attempts if i < x["ledger"])
        prev = attempts[prior]
        rebuilt = [
            r for r in publications if r["ledger"] == x["ledger"] and r["update"] == a["start"]
        ]
        require(
            prev["outcome"] == "failed"
            and prev["pending"] == x["recovered"]
            and prev["tail_digest"] == x["recovered_digest"]
            and prev["checkpoint"] == x["checkpoint"]
            and prev["applied"] == a["start"] == x["first"] - 1
            and len(rebuilt) == 1
            and rebuilt[0]["chain"] == prev["continuity"] == x["prior_chain"],
            "reconstructed save or first new application changed",
        )


def verify_blocks(blocks, reference):
    for i, b in enumerate(blocks):
        require(
            b["start"] == spec.BASE + 1 + 400 * i
            and b["end"] == b["start"] + 399
            and b["rate"] == 360 * 4096 / b["seconds"]
            and b["ratio"] == b["rate"] / reference
            and b["diagnostic"] == (b["rate"] <= 0.95 * reference)
            and b["slow"] == (b["rate"] <= 0.9 * reference)
            and b["diagnostic"] == ("strata" in b),
            "wrong timing block",
        )


def verify_training(d, t, stage):
    through = THROUGH[stage]
    q = d["qualification"]
    require(
        d["through"] == through
        and d["applied"] == through - spec.BASE
        and d["origin"] == FORK
        and d["origin_tensors"] == dict(model=policy.MODEL, optimizer=policy.OPTIMIZER)
        and d["origin_next"]["schedule"] == ["text", 18823, 1]
        and q["passed"]
        and set(q["checks"])
        == {
            "applications",
            "depth",
            "gradients",
            "payloads",
            "procedural",
            "recovery",
            "termination",
            "text",
        }
        and all(v is True for v in q["checks"].values())
        and (q["updates"], q["events"], q["roots"], q["documents"]) == (128, 13, 12, 14)
        and q["verified"] == 24
        and 0.75 * q["verified"] <= q["read"] <= q["verified"]
        and q["autonomous"] == 41
        and 0.60 * q["autonomous"] <= q["terminated"] <= q["autonomous"],
        "failed restoration or qualification",
    )
    c = d["counts"]
    teacher.validate_counts(c)
    prior.verify_exposure(d)
    training_attempts = [
        a for a in t["attempts"] if a["job"] in book.TRAIN and a["outcome"] == "completed"
    ]
    require(
        training_attempts
        and training_attempts[0]["job"] == "qualify"
        and training_attempts[0]["id"] == q["ledger"]
        and training_attempts[0]["goal"] == policy.COVER,
        "missing initial training ticket",
    )
    for attempt in training_attempts:
        saved = [p for p in d["publications"] if p["ledger"] == attempt["id"]]
        require(
            [p["update"] for p in saved] == [u for u, _ in attempt["saves"]]
            and all(v > 0 for u, v in attempt["saves"])
            and sum(v for u, v in attempt["saves"]) == attempt["save_seconds"],
            "save clocks or publications disagree",
        )
    prior.verify_performance(dict(d, attempts=training_attempts))
    verify_trends(d)
    cursor = spec.START
    cfg = spec.config()
    for _ in range(d["applied"]):
        cursor = cursor.applied(cfg)
    text = cursor.text_steps - spec.START.text_steps
    events = cursor.event_steps - spec.START.event_steps
    require(
        d["cursor"] == vars(cursor)
        and d["next"]["schedule"] == list(cursor.next(spec.config()))
        and len(d["blocks"]) == d["applied"] // runtime.BLOCK
        and c["natural"] == d["added"] == text * 4096
        and d["targets"] == 4096 * cursor.text_steps
        and d["remaining"] == spec.TARGETS - d["targets"]
        and d["streams"]["text"]["n"] == text
        and d["streams"]["event"]["n"] == events
        and c["rows"] == 16 * events
        and d["losses"]["fields"]["n"] == c["fields"]
        and d["losses"]["assistant"]["n"] == c["assistant"]
        and d["losses"]["places"]["n"] == c["places"],
        "training exposure or denominators differ",
    )
    require(
        isclose(d["charged"], sum(v["seconds"] for v in t["attempts"] if v["job"] in book.TRAIN))
        and isclose(
            d["synchronized_seconds"],
            sum(v["times"]["synchronized_seconds"] for v in d["streams"].values()),
        )
        and d["charged_rate"] == d["added"] / d["charged"]
        and d["synchronized_rate"] == d["added"] / d["synchronized_seconds"],
        "training rate mismatch",
    )
    last = spec.BASE
    parent = d["origin"]
    for r in d["publications"]:
        require(
            last < r["update"] <= through and r["parent"] == parent and r["seconds"] > 0,
            "broken publication",
        )
        last, parent = r["update"], r["state"]
    require(
        last == through
        and parent == d["checkpoint"] == t["attempts"][-1]["checkpoint"]
        and d["publications"][-1]["chain"] == d["chain"]
        and d["publications"][0]["update"] == spec.BASE + 1,
        "wrong head or first save",
    )
    by_ledger = {a["id"]: a for a in t["attempts"] if a["job"] in book.TRAIN}
    states = {spec.BASE: d["origin"]} | {s["update"]: s["state"] for s in d["publications"]}
    entries = d["restarts"]
    require(
        entries
        and entries[0]["scheduled"] == d["origin_next"]
        and entries[0]["tensors"] == d["origin_tensors"]
        and [r["ledger"] for r in entries]
        == sorted(
            i for i, row in by_ledger.items() if row.get("applied", row["start"]) > row["start"]
        ),
        "missing process boundary",
    )
    for r in entries:
        item = by_ledger[r["ledger"]]
        require(
            item["start"] + 1 == r["first"] == r["durable"] + r["recovered"] + 1
            and item["restored"] == r["checkpoint"] == states[r["durable"]]
            and (r["recovered"] or r["scheduled"]["work"] == r["work"])
            and 0 <= r["measured_loss"] < float("inf"),
            "lost or duplicated application",
        )
    verify_recovery(by_ledger, entries, d["publications"])
    verify_blocks(d["blocks"], d["reference"])
    if through > policy.COVER:
        from scripts import (
            iii_compositional_progress as snapshots,
            iii_compositional_health as screens,
        )

        from scripts import iii_compositional_recovery as reconstruction

        reconstruction.continued(d, t)
        screens.check_series(d)
        verify_control_losses(d)

        predecessor = "qualification" if stage == "midpoint" else "midpoint"
        closed = published(predecessor)
        attempts = closed["accounting"]["attempts"]
        prev = closed["data"]
        boundary = d["restarts"][len(prev["restarts"])]
        require(
            t["attempts"][: len(attempts)] == attempts
            and t["attempts"][len(attempts)]["prior"] == closed["accounting"]["after"]["digest"]
            and d["qualification"] == prev["qualification"]
            and boundary["scheduled"] == prev["next"]
            and boundary["prior_chain"] == prev["chain"]
            and boundary["checkpoint"] == prev["checkpoint"]
            and boundary["first"] == prev["through"] + 1
            and all(
                d[k][: len(prev[k])] == prev[k]
                for k in ("publications", "periodic", "blocks", "restarts")
            ),
            "changed preceding qualification or sustained boundary",
        )
        readings = public("progress")
        for stopped_row in readings.get("stops", []):
            if stopped_row["id"] <= t["tail"]:
                require(stopped_row == by_ledger[stopped_row["id"]], "resource stop changed")
                for screen in stopped_row.get("periodic", []):
                    actual = next(s for s in d["periodic"] if s["update"] == screen["update"])
                    require(select(actual, *screen) == screen, "screen preceding a stop changed")
        for observed in readings["observations"]:
            if observed["applied"] <= through:
                snapshots.reconcile(observed, dict(data=d, accounting=t))
    if stage == "training":
        for k in ("trends", "previous_windows"):
            require(d[k][: len(prev[k])] == prev[k], "midpoint loss windows changed")
        a = public("material")["data"]
        require(
            d["work"] == a["work"]
            and d["natural"] == a["natural"]
            and Counter(c) == Counter(a["counts"], natural=a["added_targets"])
            and d["targets"] == 283398144
            and d["remaining"] == 661258240,
            "endpoint differs from seal",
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


def verify_proof(panel):
    """Keep a supported return, a terminated answer and an all-input proof distinct."""
    counts = panel["all_programs"]
    families = {k for k, r in panel["families"].items() if k != "echo" and r["required"]}
    expected = {f"{m}/{k}" for m in ("autonomous", "marker") for k in families | {"all"}}
    require(set(counts) == expected, "missing native proof strata")
    for mode in ("autonomous", "marker"):
        require(
            sum((Counter(counts[mode + "/" + k]) for k in families), Counter())
            == Counter(counts[mode + "/all"]),
            "program audit lost a family",
        )
        for key in families | {"all"}:
            v = panel["counts"] if key == "all" else panel["families"][key]
            name = mode + "/" + key
            legacy = Counter(panel["proof"][name])
            audited = Counter(counts[name])
            n = v["required"]
            calls = v["called"] if mode == "autonomous" else n
            classes = ("inequivalent", "unresolved", "counterfactual", "reference", "structural")
            require(
                n == legacy["n"] == audited["n"]
                and all(type(x) is int and 0 <= x <= n for x in audited.values())
                and audited["audit/declined"] == n - calls
                and sum(audited["audit/" + c] for c in classes) == calls
                and audited["proven"] <= audited["audit/reference"] + audited["audit/structural"]
                and audited["finite"] <= audited["audit/counterfactual"]
                and audited["historical"] == legacy["joint"] <= legacy["registered"] <= calls
                and all(
                    audited["probed/" + c] == legacy["result/" + c] <= audited["audit/" + c]
                    for c in classes
                ),
                "wrong or incomplete proof classes",
            )
            if mode == "autonomous":
                require(
                    v["joint"] == legacy["joint"]
                    and v["supported"] == legacy["registered"]
                    and v["joint"] <= v["supported"] <= v["valid"] <= calls,
                    "registered return confused with joint success",
                )


def endpoint_view(d):
    """Use the existing longitudinal verifier with the terminal native measurements."""
    return dict(d, panels={k: {"candidate": v} for k, v in d["panels"].items()})


def verify_display(d):
    dev = d["panels"]["standard"]
    contrasts = d["display_and_clock"]["display"]
    require(
        d["arithmetic"]["groups"] == 64
        and d["arithmetic"]["counts"]["autonomous/all"]["n"] == 896
        and set(contrasts) == {"base", "edit", "sum", "difference"}
        and all(
            row["n"] == 64
            and row["original"] == row["both"] + row["original_only"]
            and row["swapped"] == row["both"] + row["swapped_only"]
            and row["original_only"] + row["swapped"] <= 64
            for row in contrasts.values()
        )
        and sum(contrasts[k]["original"] for k in ("sum", "difference"))
        == dev["families"]["records"]["joint"]
        and set(d["state"]) == {"development", "transfer"}
        and all(r["n"] == 256 for r in d["state"].values()),
        "wrong display or crossed arithmetic denominator",
    )


def verify_native(d, job):
    from scripts import iii_native_pairs

    origin = job == "baseline"
    require(
        d["transition"] == origin
        and not d["composition"]
        and (d["observed"] == policy.ORIGIN) == origin,
        "unmatched assessment",
    )
    verify_display(d)
    references = native_references(origin)
    for k, split in (("standard", "development"), ("transfer", "transfer")):
        v = d["panels"][k]
        review.validate_panel(v, split)
        verify_proof(v)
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
                    == panel["families"]["records"]["joint"],
                    "paired success counts disagree with native margins",
                )
    if not origin:
        review.inherited(endpoint_view(d))
        for name, key, n in (
            ("foundation", "criteria", 10),
            ("elementary", "criteria", 14),
            ("companion", "checks", 13),
        ):
            gates = d[name][key]
            require(
                len(gates) == n and d[name]["passed"] == all(gates.values()),
                "wrong prior acceptance criteria",
            )
    else:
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
    job = ("train" if stage != "qualification" else "qualify") if stage in THROUGH else JOBS[stage]
    require(
        obj["version"] == policy.VERSION
        and obj["stage"] == stage
        and (obj["window"], obj["revision"], obj["source"]) == executable(t["tail"])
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
        elif stage == "native":
            require(
                d["observed"] == attempts[-1]["checkpoint"] == attempts[-1]["restored"],
                "wrong native endpoint",
            )
        if stage in THROUGH:
            verify_training(d, t, stage)
        elif stage in ("recovery", "power"):
            from scripts import iii_compositional_recovery as reconstruction

            reconstruction.verify(d, t, reconstruction.interval(stage))
        elif stage in ("origin", "native"):
            verify_native(d, job)
        else:
            raise ValueError("unknown evidence type")
    return obj


PUBLISHED = {
    "material": "48462b111a61aeab5bbbfdf60c20a17b9c421d342bde34e1506c2d501f2fd4f0",
    "origin": "eef317667b5f44a3cb1c08af287fe1026b88137e0b788c5040624d238d0642b4",
    "qualification": "95838d6b6c3538a80ab365a4e2733b08339a4472f392bb1e51c2bdd09adf7148",
    "progress": "dcc37b6feefb9ed2ef02c8a590173aad82fc3e4162d379269cac4a02cabbe79e",
    "storage": "83ac2120bc06eddd4df91b2a6e3900d481faa3e02bca8d5388a3224dcbf4c905",
    "recovery": "ad14f139217a840437fc8bdf13b83c9f0d02b67bb1b4b46a7b2c2c2fd77e11fa",
    "power": "e0f11c73277842f4e984089eca421487c29ea9a428477ee2d281cbd8aec9782c",
}


def published(stage):
    return check(read_json(FIGURES / f"iii-compositional-{stage}.json"), PUBLISHED[stage])


def public(stage):
    if stage == "progress":
        from scripts import iii_compositional_progress

        return iii_compositional_progress.public()
    if stage == "storage":
        from scripts import iii_compositional_storage

        return iii_compositional_storage.checked(published(stage))
    return validate_report(published(stage), stage)


def rebuild(rows, w, x, stage):
    if stage in THROUGH:
        tail, d = training(x, THROUGH[stage])
    elif stage in ("recovery", "power"):
        from scripts import iii_compositional_recovery as reconstruction

        tail, d = reconstruction.collect(x, reconstruction.interval(stage))
    else:
        job = JOBS[stage]
        tail = x.history.done[job]
        d = preparation(x) if stage == "material" else native(x, job)
    info = accounting(rows, tail)
    w = release.registration_at(w, tail)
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
    cli.add_argument("stage", choices=PUBLISHED)
    cli.add_argument("--private", action="store_true")
    args = cli.parse_args()
    if args.stage == "progress" and args.private:
        cli.error("use scripts.iii_compositional_progress --saved with the archived status files")
    if args.stage == "storage" and args.private:
        cli.error("use scripts.iii_compositional_storage --saved with the closed inventories")
    z = reconstruct([args.stage])[0] if args.private else public(args.stage)
    print(json.dumps(z, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
