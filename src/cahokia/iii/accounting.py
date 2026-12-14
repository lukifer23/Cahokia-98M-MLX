"""Authoritative campaign time, ownership and interrupted-attempt boundaries."""

from contextlib import closing, contextmanager
import fcntl
import sqlite3

from cahokia.campaign import artifact_home, BROAD_BUDGET_SECONDS, BUDGET_SECONDS

from .config import fingerprint

BROAD = ("managed-broad-pretraining", "managed-ii-broad", "iii-qualify", "iii-train")


def locked(path):
    if not path.exists():
        return False
    with path.open("rb") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


@contextmanager
def exclusive(path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("redirected lock")
    with path.open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("III run lock already held") from exc
        yield lock


def entries():
    db = artifact_home() / "campaign.sqlite3"
    if not db.exists():
        return []
    with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)) as ledger:
        ledger.row_factory = sqlite3.Row
        return [
            dict(row)
            for row in ledger.execute(
                "SELECT id, phase, start_utc, finish_utc, seconds, outcome FROM compute ORDER BY id"
            )
        ]


def budget(rows):
    # compute_session charges one additional heartbeat when recovering an open row.
    used = broad = 0.0
    for row in rows:
        charged = (row["seconds"] or 0) + (15 if row["finish_utc"] is None else 0)
        used += charged
        if row["phase"] in BROAD:
            broad += charged
    return dict(
        tail=rows[-1]["id"] if rows else 0,
        digest=fingerprint(rows),
        remaining_seconds=max(0.0, BUDGET_SECONDS - used),
        broad_remaining_seconds=max(0.0, BROAD_BUDGET_SECONDS - broad),
    )


def admit_time(kind, seconds, *, recover=False):
    if type(seconds) is not int or seconds <= 0:
        raise ValueError("positive time bound required")
    if locked(artifact_home() / "compute.lock"):
        raise RuntimeError("campaign compute already owned")
    rows = entries()
    unfinished = [r for r in rows if r["finish_utc"] is None]
    if unfinished:
        if (
            not recover
            or len(unfinished) != 1
            or unfinished[0] != rows[-1]
            or not rows[-1]["phase"].startswith("iii-")
        ):
            raise RuntimeError("unsettled ledger row requires explicit interruption review")
    result = budget(rows)
    if seconds > result["remaining_seconds"] or (
        "iii-" + kind in BROAD and seconds > result["broad_remaining_seconds"]
    ):
        raise RuntimeError("proposed duration exceeds the remaining campaign or broad allowance")
    return result


def require_completed(row_id, phase):
    entry = next((r for r in entries() if r["id"] == row_id), None)
    if (
        not entry
        or (entry["phase"], entry["outcome"]) != (phase, "completed")
        or entry["finish_utc"] is None
    ):
        raise ValueError("missing completed ledger receipt")
    return entry
