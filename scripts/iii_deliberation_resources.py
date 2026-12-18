"""Closed Deliberation telemetry and inode accounting. Never inspect an active save."""

from argparse import ArgumentParser
import json
from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import budget, entries, exclusive
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import SHA, check, read_json, sign, storage
from cahokia.iii.snapshots import FILES, head
from scripts import (
    iii_binding_storage as disk,
    iii_binding_telemetry as samples,
    iii_deliberation_report as report,
)
from scripts.binding import storage as policy
from scripts.deliberation import custody, runtime, spec


STORAGE = "deliberation-storage-v1"
SERIES = "deliberation-telemetry-v1"
JOBS = ("qualify", "train")


def schedule(train):
    """Adapt the two different uses of 'after' (ledger vs journal) explicitly."""
    chain = report.public("migration")["chain"]
    attempts = []
    for t in train["attempts"]:
        attempts.append(dict(t, start=t["from_update"], continuity=chain, after=t["chain"]))
        chain = t["chain"]
    return dict(train, attempts=attempts, budget={"tail": attempts[-1]["ledger"]})


def telemetry(path, train):
    return samples.collect(
        path, schedule(train), folder=custody.folder(), version=SERIES, jobs=JOBS
    )


def check_telemetry(record, train):
    return samples.verify(record, schedule(train), version=SERIES, jobs=JOBS)


def pinned_bytes(owner, destination, expected):
    current = head(owner / "checkpoints")
    pin = destination / "pins" / "endpoint"
    if (
        current is None
        or pin.resolve() != pin
        or check(read_json(current / "state.json"), expected)
        != check(read_json(pin / "state.json"), expected)
        or any((pin / f).is_symlink() or not (pin / f).samefile(current / f) for f in FILES[:2])
    ):
        raise ValueError("pin must share both immutable tensors with its verified source")
    return sum((pin / f).stat().st_blocks * 512 for f in FILES[:2])


def snapshot(train, rows):
    """Caller holds the two campaign locks. Bind this scan to both actual durable pairs."""
    lead = train["attempts"][-1]
    prefix = budget([r for r in rows if r["id"] <= lead["ledger"]])
    if prefix["digest"] != lead["after"] or any(r["finish_utc"] is None for r in rows):
        raise ValueError("unresolved or changed training account")
    folder = custody.folder()
    old = custody.binding.folder()
    if policy.unfinished(old) or policy.unfinished(folder):
        raise ValueError("unresolved publication")
    historical = disk.audit_folder(old)
    pair = disk.audit_folder(folder, origin=train["origin"], lineage=train["run"])
    counts = disk.inventory(artifact_home(), successor=folder)
    preserved = dict(
        source=pinned_bytes(old, folder / "source", spec.TRANSITION),
        origin=pinned_bytes(folder / "origin", folder / "origin", train["origin"]),
    )
    if pair["pinned"]:
        preserved["pins"] = pinned_bytes(folder, folder, train["proof"]["checkpoint"])
    if preserved != counts["linked"]:
        raise ValueError("shared allocation disagrees with the actual pin graph")
    size = storage()
    allocation = runtime.allocation(folder)
    if entries() != rows or size["project_allocated_bytes"] != counts["totals"]["allocated"]:
        raise ValueError("campaign changed during storage scan")
    return sign(
        dict(
            version=STORAGE,
            ledger=budget(rows)["digest"],
            tail=rows[-1]["id"],
            lineage=spec.LINEAGE,
            publications=historical,
            run=train["run"],
            training=train["identity"],
            current=pair,
            source_pin=spec.TRANSITION,
            origin_pin=train["origin"],
            allocation=allocation,
            usage=size,
            large_threshold=disk.LARGE,
            **counts,
        )
    )


def check_storage(record, train):
    s = disk.verify(record, version=STORAGE)
    t = s["current"]
    base = report.prior()
    earlier = s["publications"]
    last = train["attempts"][-1]
    usage = s["usage"]
    a = s["allocation"]
    costs = [a[k] for k in ("active_growth", "production", "future_pin", "serialization")]
    unit = spec.config().model.summary()["state_bytes"] + policy.MIB
    if (
        s["training"] != train["identity"]
        or s["run"] != train["run"]
        or s["tail"] < last["ledger"]
        or not SHA.fullmatch(s["ledger"])
        or s["tail"] == last["ledger"]
        and s["ledger"] != last["after"]
        or s["source_pin"] != spec.TRANSITION
        or s["origin_pin"] != train["origin"]
        or earlier["checkpoint"] != spec.TRANSITION
        or earlier["journal"] != base["chain"]
        or earlier["durable"] != spec.BASE
        or earlier["publications"] != len(base["publications"])
        or earlier["previous"] != base["publications"][-2]["update"]
        or earlier["latest_publication"] != base["publications"][-1]["identity"]
        or t["checkpoint"] != train["proof"]["checkpoint"]
        or t["journal"] != train["proof"]["continuity"]
        or t["durable"] != train["through"]
        or t["previous"] != train["publications"][-2]["update"]
        or t["latest_publication"] != train["publications"][-1]["identity"]
        or t["publications"] != len(train["publications"])
        or t["staging_entries"]
        or not t["serialization_pointer_tracks_publication"]
        or t["pinned"] != (train["through"] == spec.END)
        or set(s["linked"])
        != ({"origin", "source", "pins"} if t["pinned"] else {"origin", "source"})
        or not all(
            type(n) is int and n >= 0 for g in ("linked", "successor") for n in s[g].values()
        )
        or sum(s["successor"].values()) != s["categories"]["Deliberation"]
        or not 0 < s["linked"]["source"] <= s["binding"]["rolling pair"]
        or not 0 < s["linked"]["origin"] <= s["successor"]["migrated source"]
        or t["pinned"]
        and not 0 < s["linked"]["pins"] <= s["successor"]["rolling pair"]
        or sum(s["linked"].values()) + sum(s["shared_tensors"].values())
        > s["totals"]["repeated_allocation"]
        or usage["project_allocated_bytes"] != s["totals"]["allocated"]
        or a["active_growth"] != (unit if t["pinned"] else 0)
        or a["serialization"] != unit
        or a["future_pin"] != (0 if t["pinned"] else unit)
        or policy.projection(usage, *costs) != a
    ):
        raise ValueError("mismatched Deliberation storage or custody")
    return s


def check_final_storage(record, train, result):
    s = check_storage(record, train)
    after = result["ledger"]["after"]
    if (
        not result["complete"]
        or result["training"] != train["identity"]
        or result["checkpoint"] != s["current"]["checkpoint"]
        or s["tail"] != after["tail"]
        or s["ledger"] != after["digest"]
        or not s["current"]["pinned"]
    ):
        raise ValueError("different closing account or milestone")
    return s


@report.replay()
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("milestone", choices=("segment", "training", "result"))
    parser.add_argument("kind", choices=("storage", "telemetry"))
    priv = parser.add_mutually_exclusive_group()
    priv.add_argument(
        "--saved", type=Path, help="Private JSONL of archived worker objects from status"
    )
    priv.add_argument(
        "--live", action="store_true", help="New read-only scan of the current footprint"
    )
    args = parser.parse_args()
    final = args.milestone == "result"
    if final and args.kind != "storage":
        parser.error("training telemetry has its own recorded boundary")
    train = report.public("training" if final else args.milestone)
    if args.saved:
        if args.kind != "telemetry":
            parser.error("only status observations can be replayed from a saved archive")
        record = telemetry(args.saved, train)
    elif args.live:
        if args.kind != "storage":
            parser.error("only storage can be measured live, with compute idle")
        with exclusive(run_path() / "run.lock"), exclusive(artifact_home() / "compute.lock"):
            record = snapshot(train, entries())
    else:
        record = read_json(report.FIGURES / f"iii-deliberation-{args.milestone}-{args.kind}.json")
    verify = check_telemetry if args.kind == "telemetry" else check_storage
    value = (
        check_final_storage(record, train, report.public("result"))
        if final
        else verify(record, train)
    )
    print(json.dumps(value, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
