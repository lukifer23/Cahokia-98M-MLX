"""Reconcile a recorded public test charge, never an approval for model work."""

from contextlib import closing
from pathlib import Path
import sqlite3
from cahokia.campaign import artifact_home
from cahokia.iii.artifacts import check, read_json, sha
from cahokia.iii.config import fingerprint
from scripts.confluence.release import WINDOW

# An immutable observation of a legacy public GPU test. Includes the full private
# test log, original SQL record with process ID and complete preceding receipt chain.
WITNESS = "654133568d07272d3a01c949af4eabb74e352ab6c2a73f42e0c5107fa374f2c2"


def validate(record, row, prefix, prior, stored, test):
    check(record, WITNESS)
    if (
        record["window"] != WINDOW
        or record["entry"] != stored
        or stored != dict(row, pid=stored["pid"])
        or record["prefix"] != fingerprint(prefix)
        or record["test"] != test
        or record["prior"] != prior
        or row["phase"] != "model-correctness"
        or row["outcome"] != "completed"
        or not row["finish_utc"]
        or row["seconds"] <= 0
        or prefix[-1] != row
    ):
        raise ValueError("unmatched legacy test charge")
    return record["identity"]


def public_test(folder, rows, row, prior):
    i = row["id"]
    if i != 414 or any(
        (folder / sub / f"{i}.json").exists()
        for sub in ("tickets", "receipts", "failed", "progress", "restored")
    ):
        raise ValueError("unregistered or ambiguous non-III row")
    record = check(read_json(folder / "checks" / f"{i}.json"), WITNESS)
    uri = (artifact_home() / "campaign.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        stored = dict(db.execute("SELECT * FROM compute WHERE id=?", (i,)).fetchone())
    path = Path(__file__).resolve().parents[2] / "tests/test_model.py"
    return validate(
        record, row, [r for r in rows if r["id"] <= i], prior, stored, sha(path)
    )
