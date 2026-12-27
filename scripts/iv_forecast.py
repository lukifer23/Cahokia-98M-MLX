"""Reprice the single registered IV schedule. No training or checkpoint mutation."""

from collections import Counter
from datetime import datetime
import argparse
import json
import math
from pathlib import Path

import numpy as np

from cahokia.iv.campaign import AUTHORITY, file_hash, home
from cahokia.iv.corpus import INDEX, NATURAL, work
from cahokia.iv.schedule import INTERVALS, bounds, phases, bucket, event_depth, rng
from scripts.iv_progress import FIGURES, checked, read, stamp, check

RESERVE = 34 * 3600


def long_contexts(d):
    """Inspect only authenticated training document boundaries, never the blind partition."""
    root = home() / "corpus"
    manifest = checked(root / "manifest.json", d["corpus"])
    counts = Counter()
    starts = {}
    target = d["target"] // NATURAL
    for i in range(bounds(target)[2], target):
        if i % 4 != 1 or rng("long", i).randrange(16):
            continue
        name, offset, depth = work(i)
        if name not in starts:
            path = root / f"{name}-train.idx"
            if file_hash(path) != manifest["corpora"][name]["train"]["files"][path.name]:
                raise ValueError("training index checksum")
            starts[name] = np.memmap(path, dtype=INDEX, mode="r")["start"].copy()
        page = starts[name]
        k = offset * NATURAL
        # course.item requires no document boundary in [k-4096, k+1024).
        if k >= NATURAL and np.diff(np.searchsorted(page, [k - NATURAL, k + 1024]))[0] == 0:
            phase = 3 if i < bounds(target)[3] else 4
            counts[f"{phase}/{depth}"] += 1
    return dict(counts)


def schedule(d, extended):
    """Full shape counts from the fixed indices. 8K eligibility needs private offsets."""
    target = d["target"] // NATURAL
    plan = []
    for j, (start, end, spacing, events) in enumerate(
        zip((0, *bounds(target)[:-1]), bounds(target), INTERVALS, phases(target), strict=True)
    ):
        counts = Counter()
        possible = Counter()
        for i in range(start, end):
            depth = work(i)[2]
            ctx = 1024 if j == 0 else 2048
            if j >= 3 and rng("long", i).randrange(16) == 0:
                ctx = 4096
                possible[depth] += int(i % 4 == 1)
            counts[f"text/{ctx}/depth-{depth}"] += 1
        for depth, capacity in possible.items():
            n = extended.get(f"{j}/{depth}", 0)
            if type(n) is not int or not 0 <= n <= capacity:
                raise ValueError("ineligible long count")
            if n:
                counts[f"text/4096/depth-{depth}"] -= n
                counts[f"text/8192/depth-{depth}"] += n
        for i in range(events):
            prefix = (start + (i + 1) * spacing) * 4 >= target and i % 4 == 2
            key = f"event/{bucket(j, i)}/depth-{event_depth(j, i)}"
            counts[key + ("/generated-prefix" if prefix else "")] += 1
        plan.append(
            dict(
                shape=dict(counts),
                text=end - start,
                events=events,
                event_fraction=events / (end - start + events),
            )
        )
    c = Counter()
    for phase in plan:
        c.update(phase["shape"])
    tables = read(FIGURES / "iv-events.json")["coverage"]["tables"]
    for col, index in (("context", 1), ("depth", 2)):
        actual = Counter()
        for name, n in c.items():
            if name.startswith("event/"):
                actual[name.split("/")[index].removeprefix("depth-")] += n * 16
        if dict(actual) != tables[col]:
            raise ValueError("mismatch with packed event schedule")
    if sum(c.values()) != target + d["planned_events"] or sum(
        v for k, v in c.items() if k.startswith("text/8192/")
    ) != sum(extended.values()):
        raise ValueError("invalid schedule")
    return plan


def prices(d, shapes):
    probes = read(FIGURES / "iv-engineering.json")["observations"]
    observations = {}
    opt = {}
    # Separate the changed event graph even at shapes used on both sides of
    # the transition. Retain lifetime measurements until eight new warm samples.
    for stream, key in (("text", "text"), ("event", "events"), ("grounded", "grounded_events")):
        if key not in d:
            continue
        totals = d[key]
        opt[stream] = totals["optimizer"] / totals["applications"]
        for name, v in totals["by_shape"].items():
            n = v["applications"] - v["cold"]
            observations[f"{stream}/{name}"] = dict(
                warm_count=n,
                warm=(v["seconds"] - v["cold_seconds"]) / n if n else None,
                cold_count=v["cold"],
                cold=v["cold_seconds"] / v["cold"] if v["cold"] else None,
            )

    result = {}
    for name in sorted(shapes, key=lambda k: (k.endswith("/generated-prefix"), k)):
        seen = observations.get(name)
        base, suffix = name.removesuffix("/generated-prefix"), name.endswith("/generated-prefix")
        stream, ctx, depth = base.split("/")
        corrected = (
            observations.get(name.replace("event/", "grounded/")) if stream == "event" else None
        )
        latency = opt.get("grounded", opt[stream]) if stream == "event" else opt[stream]
        if corrected and corrected["warm_count"] >= 8:
            method = "grounded production"
            seconds = corrected["warm"]
        elif seen and seen["warm_count"] >= 8:
            method = "production"
            seconds = seen["warm"]
        elif suffix:
            # Show the break-even price and sensitivity instead of treating one
            # cold generation probe as an observation of steady prefix overhead.
            method = "prefix sensitivity"
            seconds = result[base]["seconds"]
        else:
            candidates = [
                p
                for p in probes
                if p["stream"] == stream
                and p["context"] == int(ctx)
                and not p["prefix"]
                and p["depth"] == 3
            ]
            probe = min(candidates, key=lambda p: p["cold"])
            method = "cold gradient" if probe["cold"] else "warm gradient"
            # The depth scaling is derived separately per stream using a trained shape.
            ref = "text/1024/" if stream == "text" else "event/128/"
            if stream == "event" and all(
                observations.get("grounded/128/" + key, {}).get("warm_count", 0) >= 8
                for key in (depth, "depth-3")
            ):
                ref = "grounded/128/"
            factor = (observations[ref + depth]["warm"] - latency) / (
                observations[ref + "depth-3"]["warm"] - latency
            )
            seconds = latency + factor * probe["seconds"]
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("invalid cost")
        result[name] = dict(
            observed=seen,
            source=method,
            seconds=seconds,
            **(dict(grounded=corrected) if corrected else {}),
        )
    return result


def forecast(d, extended):
    check(d)
    plan = schedule(d, extended)
    remaining = Counter()
    for phase in plan:
        remaining.update(phase["shape"])
    pricing = prices(d, remaining)
    generated = 0
    for stream, key in (("text", "text"), ("event", "events")):
        for name, value in d[key]["by_shape"].items():
            n = value["applications"]
            remaining[f"{stream}/{name}"] -= n
            if "generated-prefix" in name:
                generated += n
    if min(remaining.values()) < 0:
        raise ValueError("unscheduled application")

    ledger = d["ledger"]
    instant = datetime.fromisoformat(ledger["as_of"]).timestamp()
    lag = instant - datetime.fromisoformat(d["updated"]).timestamp()
    if lag < 0:
        raise ValueError("wait for the ledger heartbeat covering this save")
    charge = ledger["training_seconds"]
    sync = d["application_seconds"]
    active = AUTHORITY["seconds"] - ledger["campaign_seconds"]
    wall = AUTHORITY["deadline"] - instant
    available = min(active, wall) - RESERVE
    if available <= 0:
        raise ValueError("no remaining pretraining authority")
    left = d["target"] - d["labels"]
    # Keep all charged time to the covering heartbeat. This biases throughput down.
    factor = max(1.01, charge / sync)
    base = sum(count * pricing[k]["seconds"] for k, count in remaining.items())
    unknown = sum(n for k, n in remaining.items() if pricing[k]["source"] == "prefix sensitivity")
    planning = left / NATURAL * d["planning_seconds"]

    def price(cost):
        seconds = (base + unknown * cost) * factor
        return dict(
            seconds=seconds,
            margin_seconds=available - seconds,
            uninterrupted_utc=stamp(instant + seconds),
        )

    phases_cost = ledger["phase_seconds"]
    return dict(
        position=d["position"],
        generation=d["generation"],
        **(
            dict(
                elapsed_training_seconds=sum(b["elapsed"] for b in d["blocks_of_400"]["windows"])
                + (d["blocks_of_400"]["partial"] or {}).get("elapsed", 0),
                elapsed_campaign_seconds=instant - AUTHORITY["received"],
                wall_margin_at_registered_cost=wall - RESERVE - planning,
            )
            if "windows" in d["blocks_of_400"]
            else {}
        ),
        extended=extended,
        phase_plan=plan,
        prices=pricing,
        remaining=dict(remaining),
        trained_long={str(x): d["contexts"]["text"].get(str(x), 0) for x in (4096, 8192)},
        preceding_context_tokens=NATURAL * d["contexts"]["text"].get("8192", 0),
        generated_prefix_updates=generated,
        unpriced_prefix_updates=unknown,
        trained_event_fraction=d["events"]["applications"] / d["position"],
        synchronized_targets_per_second=d["labels"] / sync,
        charged_training_through_heartbeat=d["labels"] / charge,
        charged_campaign_through_heartbeat=d["labels"] / ledger["campaign_seconds"],
        heartbeat_offset_seconds=lag,
        active_remaining=active,
        wall_remaining=wall,
        pretraining_seconds=available,
        reserve=RESERVE,
        remaining_labels=left,
        minimum_future_targets_per_second=left / available,
        training_overhead_factor=factor,
        save_seconds=d["saves"]["seconds"],
        health_seconds=sum(h["language"]["seconds"] for h in d["health"]),
        recovery_test_seconds=sum(v for k, v in phases_cost.items() if k.startswith("recovery-")),
        review_seconds=sum(v for k, v in phases_cost.items() if k.startswith("review-")),
        outside_synchronized_steps=charge - sync,
        registered_remaining_seconds=planning,
        registered_margin_seconds=available - planning,
        registered_cost_to_date=(d["labels"] / NATURAL - 448) * d["planning_seconds"],
        training_charge_after_qualification=charge
        - read(FIGURES / "iv-qualification.json")["ledger"]["training_seconds"],
        prefix_break_even_extra_seconds=(available / factor - base) / unknown if unknown else None,
        scenarios={str(i): price(i) for i in (0, 1, 3)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture", type=Path, help="directory containing the private progress capture"
    )
    args = parser.parse_args()
    directory = args.capture or FIGURES
    d = read(directory / "iv-progress.json")
    path = directory / "iv-forecast.json"
    if args.capture:
        f = forecast(d, long_contexts(d))
        path.write_text(json.dumps(f, sort_keys=True, allow_nan=False, indent=2) + "\n")
    else:
        f = read(path)
        if f != forecast(d, f["extended"]):
            raise ValueError("forecast mismatch")
    print("Verified IV cost forecast at", f["position"])


if __name__ == "__main__":
    main()
