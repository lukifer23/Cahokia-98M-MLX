"""Independent closed-row checks on the two live generations and all shared tensor inodes."""

from collections import Counter
from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.iii.artifacts import check, read_json, storage
from cahokia.iii.snapshots import FILES, GENERATION, inspect
from scripts import iii_binding_storage as disk
from scripts.binding import storage as accounting
from scripts.compositional import policy, release
from scripts.deliberation import runtime, spec


def inventory(home: Path, folder: Path):
    """Visit prior files first. Charge the origin links and endpoint only to their owners."""
    counts, owners, areas, linked = (Counter() for _ in range(4))
    seen = set()
    for f in sorted(home.rglob("*"), key=lambda p: (p.is_relative_to(folder), p)):
        if f.is_dir():
            continue
        stat = f.lstat()
        key = stat.st_dev, stat.st_ino
        n = stat.st_blocks * 512
        rel = f.relative_to(home)
        own = f.is_relative_to(folder)
        category = "III.3" if own else disk.category(rel)
        counts.update(paths=1, logical=stat.st_size)
        if own and f.is_symlink():
            raise ValueError("redirected file in successor")
        if key in seen:
            counts.update(links=1, linked_bytes=n)
            if own and disk.tensor_kind(rel):
                if rel.parts[3] not in ("origin", "pins") or "pins" not in rel.parts:
                    raise ValueError("unaccounted tensor alias")
                linked[rel.parts[3]] += n
            continue
        seen.add(key)
        counts.update(inodes=1, unique_logical=stat.st_size, allocated=n)
        owners[category] += n
        if own:
            areas[disk.binding_area(rel)] += n
            if disk.tensor_kind(rel):
                if rel.parts[3] != "checkpoints":
                    raise ValueError("unshared pin")
                counts.update(rolling_tensors=1, rolling_bytes=n)
    return dict(totals=dict(counts), owners=dict(owners), areas=dict(areas), shared=dict(linked))


def pair(folder, source, pin_required):
    """Hash each model and optimizer independently of the signed journal replay."""
    cfg, run = source.config, source.run
    summary = disk.audit_folder(folder, origin=source.state["identity"], lineage=run["identity"])
    current = sorted(p for p in (folder / "checkpoints").iterdir() if GENERATION.fullmatch(p.name))
    if summary["pinned"] != pin_required or len(current) != 2:
        raise ValueError("unexpected rollback or pin count")
    records = []
    for path in current:
        pub = check(read_json(folder / "published" / (path.name + ".json")))
        state = inspect(path, cfg, run, expected=pub["state"])
        records.append(
            {
                k: state[k]
                for k in ("update", "identity", "chain", "parent", "tensors", "rates", "next")
            }
        )
    if (
        records[-1]["parent"] != records[0]["identity"]
        or records[-1]["identity"] != summary["checkpoint"]
    ):
        raise ValueError("wrong roll order")
    return dict(summary=summary, records=records)


def snapshot(x):
    folder = x.folder
    if x.intent or x.trail.pending or accounting.unfinished(folder):
        raise ValueError("publication incomplete")
    at_end = x.trail.state["update"] == spec.END
    # The review worker links the frozen endpoint before its first model call.
    # A snapshot immediately after the final training row precedes that link.
    pinned = (folder / "pins" / "endpoint").exists()
    if ("review" in x.history.done and not pinned) or (not at_end and pinned):
        raise ValueError("wrong pin boundary")
    current = pair(folder, x.parent, pinned)
    history = pair(x.frozen.folder, x.incoming, True)
    for tensor in FILES[:2]:
        if not (x.parent.pin / tensor).samefile(x.incoming.pin / tensor):
            raise ValueError("detached incoming tensor")
    usage = inventory(artifact_home(), folder)
    meter = storage()
    if meter["project_allocated_bytes"] != usage["totals"]["allocated"]:
        raise ValueError("inode counts disagree")
    # Persist the minimum physical space observed during the last operation. A new
    # snapshot of free disk space at replay time would not reproduce that reading.
    latest = max(x.history.chain, key=int)
    closing = release.evidence(int(latest))
    physical = min(s["free"] for s in closing["storage"])
    forecast = accounting.projection(
        dict(meter, available_bytes=physical), *runtime.reserves(folder, False)
    )
    record = dict(
        **usage,
        previous=history,
        current=current,
        forecast=forecast,
        free=physical,
        lineage=x.parent.run["identity"],
        origin=x.parent.state["identity"],
        ledger=int(latest),
        evidence=closing["identity"],
    )
    verify(record, x.trail.state["identity"], x.trail.state["chain"], pinned)
    return record


def verify(z, checkpoint, chain, pinned=True):
    totals = z["totals"]
    c = z["current"]["summary"]
    h = z["previous"]["summary"]
    p = z["forecast"]
    usage = dict(
        project_allocated_bytes=totals["allocated"],
        available_bytes=z["free"],
        project_cap_bytes=41843545600,
        free_space_floor_bytes=15 * 2**30,
        additional_peak_bytes=2 * 2**30,
    )
    projection = accounting.projection(
        usage, p["active_growth"], p["production"], p["future_pin"], p["serialization"]
    )
    if (
        projection != p
        or p["reserved_ceiling"] > policy.receipt()["maximum_allocated"]
        or any(
            type(n) is not int or n < 0
            for k in ("owners", "shared", "areas", "totals")
            for n in z[k].values()
        )
        or totals["allocated"] != sum(z["owners"].values())
        or totals["rolling_bytes"] != 2 * z["shared"]["origin"]
        or totals["linked_bytes"] < sum(z["shared"].values())
        or p["future_pin"] != (0 if pinned else p["serialization"])
        or sum(z["areas"].values()) != z["owners"]["III.3"]
        or totals["paths"] != totals["inodes"] + totals["links"]
        or totals["logical"] < totals["unique_logical"]
        or totals["rolling_tensors"] != 4
        or totals["rolling_bytes"] > z["areas"]["rolling pair"]
        or set(z["shared"]) != ({"origin", "pins"} if pinned else {"origin"})
        or z["shared"]["origin"] <= 0
        or c["checkpoint"] != checkpoint
        or c["journal"] != chain
        or c["pinned"] != pinned
        or h["checkpoint"] != policy.COMPARATOR
        or not h["pinned"]
    ):
        raise ValueError("unreconciled physical allocation or current pin")
    for name in ("previous", "current"):
        a = z[name]
        summary = a["summary"]
        rollback, latest = a["records"]
        if (
            rollback["identity"] != latest["parent"]
            or latest["identity"] != summary["checkpoint"]
            or latest["chain"] != summary["journal"]
            or rollback["update"] != summary["previous"]
            or latest["update"] != summary["durable"]
            or latest["update"] <= rollback["update"]
            or summary["staging_entries"]
            or not summary["serialization_pointer_tracks_publication"]
        ):
            raise ValueError("unverified rolling generations")


STAGES = ("qualification", "midpoint", "training", "result")


def checked(series):
    """Pair each once-measured inventory with its closed receipt and covering publications."""
    from scripts import iii_compositional_report as report
    from cahokia.iii.artifacts import SHA

    check(series)
    records = series["snapshots"]
    if (
        series["stage"] != "storage"
        or series["version"] != policy.VERSION
        or not records
        or series["lineage"] != report.LINEAGE
        or set(records) != set(STAGES[: len(records)])
    ):
        raise ValueError("incomplete measured inventories")
    prior = check(
        read_json(report.FIGURES / "iii-deliberation-result-storage.json"),
        "e1ac4a2b3110d80e645bdbd4e864050f7a9b75232d8ae399c983fe0b7c95b477",
    )
    historical = check(
        read_json(report.FIGURES / "iii-deliberation-training.json"), prior["training"]
    )
    frozen = records["qualification"]["previous"]
    old = frozen["records"][-1]
    if (
        frozen["summary"] != prior["current"]
        or old["tensors"] != historical["proof"]["tensors"]
        or old["next"] != historical["proof"]["next"]
        or any(
            record["identity"] != save["state"]
            or any(record[k] != save[k] for k in ("chain", "update", "parent"))
            for record, save in zip(frozen["records"], historical["publications"][-2:], strict=True)
        )
    ):
        raise ValueError("historical generations differ from the published endpoint")
    last = policy.TAIL
    for name in STAGES[: len(records)]:
        z = records[name]
        stage = report.public(name) if name != "result" else report.published(name)
        target = report.public("training") if name == "result" else stage
        t = target["data"]
        a = stage["accounting"]["attempts"][-1]
        s = z["current"]["summary"]
        verify(z, t["checkpoint"], t["chain"], pinned=name == "result")
        if (
            z["lineage"] != report.LINEAGE
            or z["origin"] != report.FORK
            or z["ledger"] != a["id"]
            or z["ledger"] <= last
            or z["evidence"] != a["evidence"]
            or z["free"] != a["free"]
            or z["previous"] != frozen
            or z["totals"]["allocated"] > z["forecast"]["reserved_ceiling"]
            or s["publications"] != len(t["publications"])
            or s["durable"] != t["through"]
            or sum(v["update"] == s["previous"] for v in t["publications"]) != 1
            or z["current"]["records"][-1]["next"] != t["next"]
            or z["shared"]["origin"] != prior["linked"]["origin"]
        ):
            raise ValueError("checkpoint and storage observations disagree")
        for status, row in zip(z["current"]["records"], t["publications"][-2:], strict=True):
            if (
                status["identity"] != row["state"]
                or any(status[k] != row[k] for k in ("update", "chain", "parent"))
                or set(status["tensors"]) != {"model", "optimizer"}
                or not all(SHA.fullmatch(v) for v in status["tensors"].values())
            ):
                raise ValueError("lost or relabeled recovery generation")
        last = z["ledger"]
    if "result" in records:
        before, after = (records[k] for k in ("training", "result"))
        if (
            before["current"]["records"] != after["current"]["records"]
            or after["shared"]["pins"] != after["shared"]["origin"]
            or after["shared"]["pins"] * 2 != after["totals"]["rolling_bytes"]
        ):
            raise ValueError("different endpoint or duplicated tensors during assessment")
    return series


def series(records):
    from cahokia.iii.artifacts import sign
    from scripts import iii_compositional_report as report

    return checked(
        sign(
            dict(
                version=policy.VERSION,
                stage="storage",
                lineage=report.LINEAGE,
                snapshots=dict(zip(STAGES[: len(records)], records, strict=True)),
            )
        )
    )


def current():
    """A new live measurement is separate from the immutable dated series."""
    from scripts import iii_compositional_report as report

    with report.idle() as state:
        return snapshot(state[-1])


def main():
    import argparse
    import json
    from scripts import iii_compositional_report as report

    options = argparse.ArgumentParser(description=__doc__)
    source = options.add_mutually_exclusive_group()
    source.add_argument(
        "--saved", type=Path, nargs="+", help="archived observations in closure order"
    )
    source.add_argument(
        "--live", action="store_true", help="inspect a new allocation under both locks"
    )
    args = options.parse_args()
    if args.live:
        z = current()
    elif args.saved:
        z = series([read_json(f) for f in args.saved])
    else:
        z = checked(report.published("storage"))
    print(json.dumps(z, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
