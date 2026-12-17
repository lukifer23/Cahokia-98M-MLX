"""Replay closed Binding tickets through a fixed publication, without inference."""

import argparse
from collections import Counter
from datetime import datetime
import json
from math import isclose

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import budget, entries, exclusive
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import check, read_json, sign
from cahokia.iii.config import fingerprint
from cahokia.iii.manager import receipts
from cahokia.iii.schedule import Cursor
from scripts import iii_binding_report as pause, iii_extension_report as base
from scripts.binding import custody as c, release
from scripts.confluence_next import recipe
from scripts.retention import development, progress

NAME = "iii-binding-qualification"
COVER = release.COVER


def closing_state(directory, ledger, update, checkpoint):
    """A later decision retains the exact proof when the rolls have rotated."""
    if entries()[-1]["id"] > ledger:
        state = release.ticket(ledger + 1)["boundary"]
        if state["durable"] != update or state["checkpoint"] != checkpoint:
            raise ValueError("changed successor restore")
        return state["continuity"], state["tensors"], state["next"]
    from cahokia.iii.snapshots import head

    state = check(read_json(head(directory / "checkpoints") / "state.json"), checkpoint)
    if state["update"] != update or state["lineage"] != pause.LINEAGE:
        raise ValueError("wrong published generation")
    return state["chain"], state["tensors"], state["next"]


def collect():
    """Reconstruct both pieces of qualification from the real receipts."""
    snapshot = pause.verify(pause.collect())
    with exclusive(run_path() / "run.lock"), exclusive(artifact_home() / "compute.lock"):
        live = entries()
        if any(r["finish_utc"] is None for r in live):
            raise PermissionError("wait for an idle campaign")
        ledger = [r for r in live if r["id"] <= pause.PAUSE + 1]
        row = ledger[-1]
        i = row["id"]
        p = release.ticket(i)
        b = p["boundary"]
        prepared = release.evidence(pause.SEAL)["data"]["prepared"]
        s = prepared["summary"]
        if (
            i != pause.PAUSE + 1
            or p["prior"] != {str(a["ledger"]): a["result"] for a in snapshot["attempts"]}
            or p["budget"] != snapshot["budget"]
            or p["run"] != pause.LINEAGE
            or p["origin"] != pause.FORK
            or p["revision"] != pause.SOURCE
            or p["control"] != c.CONTROL
            or p["material"] != fingerprint(s)
            or fingerprint(s) != pause.MATERIAL
            or p["schedule"] != fingerprint(prepared["work"][21:64])
            or p["job"] != "qualify"
            or p["end"] != COVER
            or row["phase"] != p["phase"]
            or p["start"] != snapshot["update"]
            or b["applied"] != p["start"]
            or b["durable"] != p["start"]
            or b["incomplete"]
            or b["tail"]
            or b["continuity"] != snapshot["chain"]
            or any(b[k] != snapshot[k] for k in ("checkpoint", "tensors", "next"))
        ):
            raise ValueError("different qualification decision")
        release.account(
            ledger[:-1],
            datetime.fromisoformat(row["start_utc"]).timestamp(),
            p["seconds"],
            p["reserve"],
        )
        d = release.evidence(i, p)["data"]
        attempt = pause.attempt(p, row)
        folder = c.folder()
        cfg = recipe.config()
        restore = check(read_json(folder / "restored" / f"{i}.json"), d["restore"])
        after = list(receipts(folder / "steps" / f"{i}.jsonl"))
        rows = list(receipts(folder / "steps" / f"{pause.PAUSE}.jsonl")) + after
        chain, elapsed = snapshot["chain"], snapshot["validation_seconds"]
        cursor = Cursor(**snapshot["cursor"])
        for j, r in enumerate(after, 21):
            if r["previous"] != chain or r["ledger"] != i:
                raise ValueError("discontinuous qualification")
            cursor, elapsed, _ = base.check_step(cfg, r, cursor, j, p, s, prepared, folder, elapsed)
            chain = r["identity"]
        pubs = base.publications(folder, COVER, pause.FORK)
        final, tensors, proof = closing_state(folder, i, COVER, d["checkpoint"])
        if (
            len(rows) != 64
            or len(after) != 43
            or d["chain"] != chain
            or chain != final
            or d["applied"] != COVER
            or d["checkpoint"] != pubs[-1]["state"]
            or any(q["chain"] != rows[q["update"] - pause.START - 1]["identity"] for q in pubs)
            or list(cursor.next(cfg)) != proof["schedule"]
            or proof["work"] != prepared["work"][64]
            or after[0]["work"] != b["next"]["work"]
            # The signed no-gradient restore and the compiled training loss
            # are separate observations on the same work.
            or restore["proof"] != b["next"]
            or restore["tensors"] != b["tensors"]
            or after[0]["depth"] != b["next"]["schedule"][2]
            or after[0]["lr_fraction"] != b["next"]["fraction"]
            or after[0]["loss"] != after[0]["losses"]["natural"]["nll"] / 4096
        ):
            raise ValueError("unverified application or closing state")
        c.ext.Context.validate_activity(rows)
        counts = Counter()
        for r in rows:
            counts.update(r["exposure"])
        return sign(
            c.prior.wire(
                dict(
                    version=NAME,
                    pause=snapshot["identity"],
                    lineage=pause.LINEAGE,
                    window=pause.WINDOW,
                    material=pause.MATERIAL,
                    control=c.CONTROL,
                    budget=budget(ledger),
                    attempt=attempt,
                    restored=base.select(b, "checkpoint", "next", "tensors"),
                    first=base.select(after[0], "work", "update", "depth", "lr_fraction", "loss"),
                    checkpoint=d["checkpoint"],
                    chain=chain,
                    tensors=tensors,
                    next=proof,
                    cursor=vars(cursor),
                    validation_seconds=elapsed,
                    publications=pubs,
                    exposure=dict(counts),
                    streams=progress.streams(rows),
                    changed=[u for u in s["changed"] if u <= COVER],
                    control_rate=p["control_rate"],
                    update=COVER,
                )
            )
        )


SNAPSHOT = "bdd94b630bc7271fc3ac39f1fbabeaaa439c769e71fd4703a97236b8d8d82cf1"


def verify(record):
    x = check(record)
    prior = pause.verify(development.publication(pause.NAME))
    a = x["attempt"]
    b = x["restored"]
    first = x["first"]
    pubs = x["publications"]
    t, e = (x["streams"][name] for name in ("text", "event"))
    counts = x["exposure"]
    cfg = recipe.config()
    cursor = Cursor(**prior["cursor"])
    for _ in range(COVER - prior["update"]):
        cursor = cursor.applied(cfg)
    if (
        x["version"] != NAME
        or x["pause"] != prior["identity"]
        or x["window"] != pause.WINDOW
        or x["lineage"] != pause.LINEAGE
        or x["material"] != pause.MATERIAL
        or x["control"] != c.CONTROL
        or x["update"] != COVER
        or vars(cursor) != x["cursor"]
        or b != base.select(prior, "checkpoint", "next", "tensors")
        or first["update"] != prior["update"] + 1
        or first["work"] != b["next"]["work"]
        or first["depth"] != b["next"]["schedule"][2]
        or first["lr_fraction"] != b["next"]["fraction"]
        or b["next"]["loss"] != 3.3443942070007324
        or first["loss"] != 3.3446598052978516
        or x["next"]["schedule"] != list(cursor.next(cfg))
        or x["next"]["loss"] != 3.02105712890625
    ):
        raise ValueError("inconsistent resume")
    if (
        a["window"] != pause.WINDOW
        or a["source"] != pause.SOURCE
        or a["ledger"] != pause.PAUSE + 1
        or a["ledger"] != x["budget"]["tail"]
        or a["budget"] != prior["budget"]["digest"]
        or a["start"] != prior["update"]
        or a["job"] != "qualify"
        or a["end"] != COVER
        or a["applied"] != COVER
        or a["rebuilt"]
        or a["checkpoint"] != x["checkpoint"]
        or a["reason"] != "slice"
        or not 0 < a["charged"] <= a["seconds"] <= release.JOBS["qualify"].cap
        or not isclose(
            x["budget"]["ledger_seconds"] - prior["budget"]["ledger_seconds"],
            a["charged"],
            rel_tol=0,
            abs_tol=1e-9,
        )
        or [v[0] for v in a["saves"]] != [40805, COVER]
        or [q["update"] for q in pubs] != [40784, 40804, 40805, COVER]
        or pubs[:2] != prior["publications"]
        or any(q["parent"] != p["state"] for p, q in zip(pubs, pubs[1:]))
        or pubs[-1]["state"] != x["checkpoint"]
        or pubs[-1]["chain"] != x["chain"]
    ):
        raise ValueError("unmatched qualification charge or publication")
    if (
        t["n"] + e["n"] != COVER - pause.START
        or counts["natural"] != 57 * 4096
        or counts["natural"] != t["n"] * 4096
        or counts["rows"] != 7 * 16
        or counts["rows"] != e["n"] * 16
        or x["changed"] != list(range(40787, COVER + 1, 10))
        or any(e["labels"][k] != counts[k] for k in ("assistant", "routing", "fields", "places"))
        or any(
            e["components"][k]["nonzero"] == 0
            for k in ("selector", "blend", "writer", "reader", "clock", "bridge", "shared")
        )
        or any(
            sum(s["depths"].values()) != s["n"]
            or not 0 < s["times"]["synchronized_seconds"] <= s["times"]["active_seconds"]
            for s in (t, e)
        )
    ):
        raise ValueError("inconsistent qualification delivery")
    return check(x, SNAPSHOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    output = verify(collect() if args.private else development.publication(NAME))
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))
