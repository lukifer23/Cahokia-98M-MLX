"""Authenticate two local checkpoint reviews and export only aggregates. No MLX."""

import argparse
import hashlib
import json
import re
import runpy
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.compute.program import ProgramEngine
from cahokia.data.tokenizer import load_tokenizer
from cahokia.eval.depth_review import PROTOCOL, freeze_panel
from cahokia.eval.ii_pair import compare
from cahokia.runtime.ii_transition import APPROVED, DELTA


EARLY = "ii-pre-refinement"
PAUSE_SHA256 = "5eb440a71cd55ca3d16e3ceabc0830751bfd018bdf773fb142a90a610c819f92"
MANIFEST = "d2ee82114380465f543c61a876e4b9665c206aae036fc7fa34212b01a89ba79a"


def verify_pause(home, ledger, state, manifest):
    """The operator receipt is a save at a boundary. It contains no outgoing parity claim."""
    entry = ledger.execute("SELECT pid, start_utc, finish_utc FROM compute WHERE id=? "
                           "AND phase='managed-ii-broad' AND outcome='completed'", (state["ledger_row_id"],)).fetchone()
    if (manifest != MANIFEST or not entry or not entry[2] or entry[1] != state["ledger_start_utc"]
            or state["update"] != 71502 or state["source_dirty"]):
        raise ValueError("unknown early intervention")
    source, = (home/"runs/managed/cahokia-ii").glob(f"*-{entry[0]}-hybrid.jsonl")
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PAUSE_SHA256:
        raise ValueError("pause receipt changed")
    header, *records = map(json.loads, raw.splitlines())
    last, boundary, write = records[-3:]
    if (any(header[k] != state[k] for k in ("attempt", "ledger_row_id", "dataset_prefix_sha256",
                                            "tokenizer_sha256", "source_commit", "sources", "model"))
            or last["update"] != state["update"] or boundary != {"boundary": state["update"], "reason": "pause"}
            or write["state_digest"] != state["state_digest"] or "checkpoint" not in write
            or any(r.get("evaluation") == "after" for r in records)):
        raise ValueError("invalid operator boundary")
    return dict(kind="operator-pause", ledger=state["ledger_row_id"], sha256=PAUSE_SHA256, outgoing=False)


def receipt(home, ledger, number, pin, historical):
    entry = ledger.execute("SELECT pid, start_utc, finish_utc, seconds FROM compute WHERE id=? "
                           "AND phase='ii-checkpoint-review' AND outcome='completed' AND finish_utc IS NOT NULL",
                           (number,)).fetchone()
    if not entry:
        raise ValueError("no completed checkpoint review")
    pid, start, end, seconds = entry
    found = []
    for path in (home / "runs/ii-reviews").glob(f"*-{pid}.jsonl"):
        with path.open() as f:
            header = json.loads(next(f))
        if start <= header["utc"] <= end:
            found.append(path)
    if len(found) != 1:
        raise ValueError("ambiguous checkpoint review")
    data = found[0].read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    header = rows[0]
    inspect = runpy.run_path(str(Path(__file__).with_name("ii-state.py")))["inspect"]
    state, _ = inspect(home / "milestones/cahokia-ii" / pin, None)
    expected = dict(checkpoint=state["manifest"], source=state["source_commit"], state=state["state_digest"],
                    update=state["update"], targets=state["targets_seen"])
    if (header["dirty"] is not False or rows[-1].get("unchanged") is not True
            or not header["utc"] <= rows[-1]["utc"] <= end or any(header[k] != v for k, v in expected.items())
            or not re.fullmatch("[0-9a-f]{40}", header["evaluation_source"])):
        raise ValueError("incompatible checkpoint review")
    commit = header["evaluation_source"]
    if historical and (number not in (198, 199) or commit != "c2cfa5e8e01f807bb4da6c2dbe8f8ef2a8ef493a"):
        raise ValueError("unknown legacy evaluator")

    def digest(name):
        content = subprocess.check_output(["git", "show", f"{commit}:{name}"])
        return hashlib.sha256(content).hexdigest()

    if digest("scripts/ii-review.py") != header["review_sha256"]:
        raise ValueError("unverified review source")
    boundary = {}
    if not historical:
        saved = json.loads((home / "milestones/cahokia-ii" / pin / "state.json").read_bytes())
        if header.get("representation", "twos") != saved.get("representation", "twos"):
            raise ValueError("review representation differs from its pin")
        if (header["pin"] != pin or header["delta_sha256"] != digest("src/cahokia/model/delta.py")
                or header["delta_sha256"] != APPROVED[DELTA]
                or header["mlx"] != saved["mlx"] or header["tokenizer"] != saved["tokenizer_sha256"]):
            raise ValueError("changed evaluator environment")
        path = home / "private/language-depth" / f"{PROTOCOL}.json"
        if not path.is_file():
            raise ValueError("missing frozen language panel")
        panel, _ = freeze_panel(home / "data/broad-v1", path)
        for row in rows:
            if "language" in row and (row["panel"] != panel["fingerprint"]
                                      or [d["document_id"] for d in row["documents"]] != panel["full"]):
                raise ValueError("wrong document identities or order")
        if pin == EARLY:
            if any("outgoing_parity" in r for r in rows):
                raise ValueError("a pause cannot assert timed parity")
            boundary["intervention"] = verify_pause(home, ledger, saved, state["manifest"])
        if pin in ("ii-2h", "ii-6h") and saved.get("refinement_window") != {"ii-2h":"c", "ii-6h":"d"}[pin]:
            raise ValueError("wrong II.1 review window")
        if pin in ("broad-48h", "ii-2h", "ii-6h"):
            parity, = [r["outgoing_parity"] for r in rows if "outgoing_parity" in r]
            if (parity["update"] != saved["update"] or parity["event_cases"] != saved["event_examples"]
                    or parity["ledger_row"] != saved["ledger_row_id"] or not 0 <= parity["max_nats_per_target"] <= 1e-6):
                raise ValueError("missing outgoing checkpoint parity")
    return rows, dict(representation=header.get("representation", "twos"), **expected, **boundary, ledger_row=number, charged_seconds=seconds, evaluator=commit,
                      review_sha256=header["review_sha256"], receipt_sha256=hashlib.sha256(data).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=int, required=True)
    parser.add_argument("--after", type=int, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--early", action="store_true", help="24-hour pin to verified operator pause")
    mode.add_argument("--refined", choices=("ii-2h", "ii-6h"), help="operator pause to timed refined review")
    mode.add_argument("--opening-rehearsal", action="store_true", help="only archived rows 199 and 198")
    parser.add_argument("--controls", action="store_true", help="pair Standard crossed and places receipts")
    args = parser.parse_args()
    if args.controls and not args.refined:
        parser.error("--controls requires a refined endpoint")
    home = artifact_home()
    old = args.opening_rehearsal
    first = "first-2m" if old else EARLY if args.refined else "broad-24h"
    last = "broad-24h" if old else EARLY if args.early else args.refined or "broad-48h"
    with closing(sqlite3.connect(f"{(home / 'campaign.sqlite3').as_uri()}?mode=ro", uri=True)) as ledger:
        a, prior = receipt(home, ledger, args.before, first, old)
        b, later = receipt(home, ledger, args.after, last, old)
    tokenizer = load_tokenizer(home / "data/broad-v1/tokenizer.json")
    if args.controls:
        from cahokia.eval import ii_crossed, ii_places
        from cahokia.eval.ii_place_pair import compare_controls
        engine = ProgramEngine()
        ii_crossed.identity(tokenizer, engine)
        if ii_places.identity(tokenizer, engine) != ii_places.FROZEN:
            raise ValueError("transfer panel changed")
        result = compare_controls(a, b)
    else:
        result = compare(a, b, tokenizer, ProgramEngine(), historical=old)
    print(json.dumps(dict(before=prior, after=later, **result), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
