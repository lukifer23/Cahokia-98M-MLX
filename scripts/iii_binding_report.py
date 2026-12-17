"""Publish only aggregate supervision and a verified, durable journal prefix."""

import argparse
from collections import Counter
from itertools import islice
import json

from cahokia.iii.accounting import entries, budget
from cahokia.iii.artifacts import check, read_json, sign
from cahokia.iii.config import fingerprint
from cahokia.iii.manager import receipts
from cahokia.iii.schedule import Cursor
from scripts import iii_extension_report as base
from scripts.binding import custody as c, material, release
from scripts.confluence_next import recipe
from scripts.retention import development, progress, book

NAME = "iii-binding-pause"
SOURCE = "6301d70e3b98a71d5720a262a67c143e8572dc4e"
WINDOW = "78dfe819451a2ca2834821a19dd1e64673b2a1ba6855cf3c68be597ece330b08"
FORK = "f40dfa9ef0303d6ad732dd8b3b3e1aff49cbfeb90c43d98d4dc83b0b7943664c"
LINEAGE = "e63ec486dcd4a3539e05139e904baace31ae6f8d2b860aaad9f26b5b8f7001b9"
MATERIAL = "bc7ea41485cf2c40967504c4c6820e23ca8b136a4d204c9c80da388891d6cc7f"
SEAL = 450
SNAPSHOT = "215a4a2655425452651c2846069658ab2a51974acb8745ce419d3bce806c4d1d"
START, END = material.START, material.END


def treatment(seal):
    d = seal["data"]
    s = d["prepared"]["summary"]
    counts = s["distribution"]
    if (
        s["control"] != c.ORDER
        or s["natural"] != c.NATURAL
        or d["fork"] != FORK
        or d["lineage"] != LINEAGE
        or fingerprint(s) != MATERIAL
        or counts["work"]
        != fingerprint(
            [
                w
                for w, name in zip(d["prepared"]["work"], streams(s), strict=True)
                if name == "event"
            ]
        )
    ):
        raise ValueError("different sealed treatment")
    return dict(
        ledger=SEAL,
        evidence=seal["identity"],
        manifest=MATERIAL,
        changed=len(s["changed"]),
        first_change=s["changed"][0],
        changed_set=fingerprint(s["changed"]),
        unique_edges=counts["distinct_edges"],
        **base.select(
            s,
            "carry",
            "start",
            "end",
            "first",
            "validation_seconds",
            "partial",
            "order",
            "natural",
            "work",
            "events",
            "prompts",
            "unique_prompts",
            "reserved",
            "labels",
            "coverage",
            "streams",
            "counts",
            "roots",
            "independent",
            "widths",
            "signs",
            "operators",
            "temporal",
            "slots",
            "rejected",
            "gaps",
            "identifiers",
            "shortcuts",
            "timings",
            "slices",
        ),
        cells=counts["cells"],
        associations=counts["associations"],
        tables={k: v for k, v in counts["tables"].items() if k != "name_role"},
    )


def streams(s):
    cfg = recipe.config()
    pos = Cursor(**s["start"])
    for _ in range(END - START):
        yield pos.next(cfg)[0]
        pos = pos.applied(cfg)
    if vars(pos) != s["end"]:
        raise ValueError("invalid course endpoint")


def attempt(p, row):
    i = row["id"]
    info = dict(
        ledger=i,
        approval=p["identity"],
        job=p["job"],
        seconds=p["seconds"],
        start=p["start"],
        end=p["end"],
        source=p["revision"],
        window=p["window"],
        budget=p["budget"]["digest"],
        ceiling=p["storage"]["reserved_ceiling"],
    )
    if row["outcome"] != "completed":
        raise ValueError("unsettled binding attempt")
    obj = release.evidence(i, p)
    d = obj["data"]
    if d["applied"] != p["end"] and d.get("reason") != "operator-pause":
        raise ValueError("unrecognized partial result")
    info.update(
        receipt=check(read_json(c.folder() / "receipts" / f"{i}.json"))["identity"],
        result=obj["identity"],
        charged=row["seconds"],
        device=d["device"],
        restore=d["restore"],
        memory=d["memory"],
        resources=base.select(
            obj["resources"],
            "free_disk_gib",
            "memory_free_percent",
            "on_ac",
            "swap_used_mib",
            "thermal_warning",
        ),
        applied=d["applied"],
        checkpoint=d["checkpoint"],
    )
    if p["job"] in book.TRAIN:
        info.update(reason=d["reason"], saves=d["saves"], rebuilt=d["replayed"])
    return info


PAUSE = 451
CHECKPOINT = "7a14efe78b418fbf90aa6e086651d94374ed777eccee860af06d9b320f91beec"
LEDGER = "de0fec9d1e130065c0bb239d08fed9705d89528cf25d47b9bf3d4edbd1adfdef"


def collect():
    """Recompute the December 17 snapshot from sealed receipts, even after subsequent rotation."""
    from cahokia.iii.accounting import exclusive
    from cahokia.iii.admission import run_path
    from cahokia.campaign import artifact_home

    with exclusive(run_path() / "run.lock"), exclusive(artifact_home() / "compute.lock"):
        rows = entries()
        if any(row["finish_utc"] is None for row in rows):
            raise PermissionError("idle, settled ledger required")
        ledger = [row for row in rows if row["id"] <= PAUSE]
        w = release.read_window(pinned=False)
        if budget(ledger)["digest"] != LEDGER or w["identity"] != WINDOW:
            raise ValueError("changed authorization or charges")
        seal = release.evidence(SEAL)
        result = release.evidence(PAUSE)
        prepared = seal["data"]["prepared"]
        s = prepared["summary"]
        p = release.ticket(PAUSE)
        d = result["data"]
        b = p["boundary"]
        handoff = c.ext.handoff()
        if (
            b["checkpoint"] != FORK
            or b["tensors"] != handoff["tensors"]
            or b["next"] != handoff["next"]
            or p["prior"] != {str(SEAL): seal["identity"]}
            or p["material"] != MATERIAL
            or p["run"] != LINEAGE
            or p["schedule"] != fingerprint(prepared["work"][:64])
            or p["end"] != release.COVER
            or d["reason"] != "operator-pause"
            or d["applied"] != 40804
        ):
            raise ValueError("incorrect fork, training plan or stop")
        directory = c.folder()
        pubs = base.publications(directory, d["applied"], FORK)
        journal = list(receipts(directory / "steps" / f"{PAUSE}.jsonl"))
        control = list(islice(receipts(c.ext.folder() / "steps" / "446.jsonl"), len(journal)))
        changes = material.order_changes([row["work"] for row in journal], control)
        cursor = Cursor(**s["start"])
        elapsed = s["validation_seconds"]
        chain = b["continuity"]
        exposure = Counter()
        for j, row in enumerate(journal):
            if row["previous"] != chain or row["ledger"] != PAUSE:
                raise ValueError("discontinuous journal")
            if j < 3:
                from scripts.confluence_next.recovery import verify_rebuilt

                verify_rebuilt(control[j], row)
            cursor, elapsed, _ = base.check_step(
                recipe.config(), row, cursor, j, p, s, prepared, directory, elapsed
            )
            exposure.update(row["exposure"])
            chain = row["identity"]
        if (
            len(journal) != d["applied"] - START
            or changes != [u for u in s["changed"] if u <= d["applied"]]
            or d["chain"] != chain
            or any(pub["chain"] != journal[pub["update"] - START - 1]["identity"] for pub in pubs)
        ):
            raise ValueError("unmatched publication")
        next_work = prepared["work"][len(journal)]
        if rows[-1]["id"] == PAUSE:
            from cahokia.iii.snapshots import head

            state = check(read_json(head(directory / "checkpoints") / "state.json"), CHECKPOINT)
        else:
            boundary = release.ticket(PAUSE + 1)["boundary"]
            if boundary["checkpoint"] != CHECKPOINT or boundary["continuity"] != chain:
                raise ValueError("different successor boundary")
            state = boundary
        if (
            state["next"]["work"] != next_work
            or list(cursor.next(recipe.config())) != state["next"]["schedule"]
        ):
            raise ValueError("different next application")
        attempts = [attempt(release.ticket(a["id"]), a) for a in ledger[-2:]]
        return sign(
            c.prior.wire(
                dict(
                    version=NAME,
                    window=WINDOW,
                    revision=SOURCE,
                    start=w["start"],
                    deadline=w["deadline"],
                    active=w["active"],
                    protocol=w["protocol"],
                    control=c.CONTROL,
                    parent=c.PARENT,
                    origin=FORK,
                    lineage=LINEAGE,
                    material=treatment(seal),
                    attempts=attempts,
                    common=d["common"],
                    changed=changes,
                    update=d["applied"],
                    chain=chain,
                    checkpoint=d["checkpoint"],
                    tensors=state["tensors"],
                    next=state["next"],
                    cursor=vars(cursor),
                    exposure=dict(exposure),
                    validation_seconds=elapsed,
                    publications=pubs,
                    streams=progress.streams(journal),
                    budget=budget(ledger),
                    complete=False,
                )
            )
        )


def verify(record):
    d = check(record)
    a, b = d["attempts"]
    s = d["material"]
    x = d["exposure"]
    st = d["streams"]
    if (
        d["version"] != NAME
        or d["window"] != WINDOW
        or d["revision"] != SOURCE
        or d["lineage"] != LINEAGE
        or d["origin"] != FORK
        or d["parent"] != c.PARENT
        or d["control"] != c.CONTROL
        or d["checkpoint"] != CHECKPOINT
        or d["budget"]["digest"] != LEDGER
        or d["update"] != 40804
        or d["complete"]
        or d["start"] != release.RECEIVED
        or d["deadline"] != release.DEADLINE
        or d["active"] != release.ACTIVE
        or d["protocol"] != c.protocol()
        or [a["ledger"], b["ledger"]] != [450, 451]
        or a["job"] != "seal"
        or b["job"] != "qualify"
        or b["applied"] != d["update"]
        or b["end"] != release.COVER
        or b["reason"] != "operator-pause"
        or b["checkpoint"] != CHECKPOINT
        or [v["update"] for v in d["publications"]] != [40784, 40804]
        or d["publications"][0]["parent"] != FORK
        or d["publications"][-1]["state"] != CHECKPOINT
        or d["publications"][-1]["chain"] != d["chain"]
        or d["publications"][-1]["parent"] != d["publications"][0]["state"]
        or len(d["common"]) != 3
        or any(not all(v["exact"].values()) for v in d["common"])
        or d["changed"] != [40787, 40797]
        or s["manifest"] != MATERIAL
        or s["natural"] != c.NATURAL
        or s["counts"]["rows"] != 56944
        or sum(v["rows"] for v in s["labels"].values()) != 56944
        or s["changed"] != 3268
        or s["coverage"]["records"]["matched_displays"] != 2856
        or s["coverage"]["conditional"]["branch/0"] != 2848
        or s["coverage"]["conditional"]["branch/1"] != 2848
        or st["text"]["n"] != 19
        or st["event"]["n"] != 2
        or x["natural"] != 77824
        or x["rows"] != 32
        or d["cursor"]["text_steps"] * 4096 != 152215552 + x["natural"]
        or d["next"]["schedule"] != ["text", 11302, 2]
        or any(
            t["source"] != SOURCE or t["window"] != WINDOW or not 0 < t["charged"] <= t["seconds"]
            for t in (a, b)
        )
    ):
        raise ValueError("inconsistent pause evidence")
    return check(d, SNAPSHOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    output = verify(collect() if args.private else development.publication(NAME))
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))
