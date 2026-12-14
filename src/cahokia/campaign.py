"""Exclusive local compute admission and persistent active-time accounting."""

import fcntl
import os
import sqlite3
import time
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Thread

STORAGE_CAP_GIB = 25
BUDGET_SECONDS = 168 * 3600
BROAD_BUDGET_SECONDS = 86 * 3600

III_BUDGET_SECONDS = 168 * 3600
III_BROAD_SECONDS = 113 * 3600
III_OTHER_SECONDS = III_BUDGET_SECONDS - III_BROAD_SECONDS
III_DATA_SECONDS = 8 * 3600
III_BROAD = frozenset(("iii-qualify", "iii-confirm", "iii-train"))
III_DATA = frozenset(("iii-acquire", "iii-data", "iii-audit"))


def iii_budget(rows, *, recover=False):
    """One phase partition for the dashboard, proposals and the locked admission."""
    broad = other = data = 0.0
    for row in rows:
        phase = row["phase"]
        if not phase.startswith("iii-"):
            continue
        cost = (row["seconds"] or 0.0) + (15 if recover and row["finish_utc"] is None else 0)
        if phase in III_BROAD:
            broad += cost
        else:
            other += cost
            if phase in III_DATA:
                data += cost
    return dict(
        budget_seconds=III_BUDGET_SECONDS, ledger_seconds=broad + other,
        broad_seconds=broad, other_seconds=other, data_seconds=data,
        remaining_seconds=max(0.0, III_BUDGET_SECONDS - broad - other),
        broad_remaining_seconds=max(0.0, III_BROAD_SECONDS - broad),
        other_remaining_seconds=max(0.0, III_OTHER_SECONDS - other),
        data_remaining_seconds=max(0.0, III_DATA_SECONDS - data),
    )


def iii_available(phase, budget):
    if not phase.startswith("iii-"):
        raise ValueError("expected a III phase")
    pool = "broad_remaining_seconds" if phase in III_BROAD else "other_remaining_seconds"
    room = min(budget["remaining_seconds"], budget[pool])
    return min(room, budget["data_remaining_seconds"]) if phase in III_DATA else room


def artifact_home():
    home = Path(os.environ.get("CAHOKIA_HOME", Path.home() / ".local/share/cahokia")).expanduser().resolve()
    checkout = Path(__file__).resolve().parents[2]
    if home == checkout or checkout in home.parents or home in checkout.parents:
        raise ValueError("CAHOKIA_HOME must be separate from the checkout")
    return home


def utc_now():
    return datetime.now(UTC).isoformat()


def previous_phase_seconds(phase):
    database = artifact_home() / "campaign.sqlite3"
    if not database.is_file():
        return 0.0
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as ledger:
        elapsed, = ledger.execute(
            "SELECT coalesce(sum(seconds), 0) FROM compute WHERE phase = ? AND finish_utc IS NOT NULL",
            (phase,),
        ).fetchone()
    return elapsed


def ledger_report():
    home = artifact_home()
    database = home / "campaign.sqlite3"
    attempts = []
    if database.is_file():
        with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as ledger:
            ledger.row_factory = sqlite3.Row
            attempts = [dict(row) for row in ledger.execute(
                "SELECT phase, start_utc, finish_utc, coalesce(seconds, 0) AS seconds, outcome "
                "FROM compute ORDER BY id"
            )]
    phases = {}
    for row in attempts:
        phase = phases.setdefault(row["phase"], {"ledger_seconds": 0.0, "attempts": 0, "outcomes": {}})
        phase["ledger_seconds"] += row["seconds"]
        phase["attempts"] += 1
        outcome = row["outcome"] or "open"
        phase["outcomes"][outcome] = phase["outcomes"].get(outcome, 0) + 1
    used = sum(row["seconds"] for row in attempts if not row["phase"].startswith("iii-"))
    all_used = sum(row["seconds"] for row in attempts)
    snapshot = datetime.now(UTC)
    start = attempts[0]["start_utc"] if attempts else None
    elapsed = (snapshot - datetime.fromisoformat(start)).total_seconds() if start else 0.0
    return {
        "snapshot_utc": snapshot.isoformat(), "campaign_first_session_utc": start,
        "budget_seconds": BUDGET_SECONDS, "ledger_seconds": used,
        "remaining_budget_seconds": max(0.0, BUDGET_SECONDS - used),
        "scope": "legacy I and II", "iii": iii_budget(attempts),
        "all_ledger_seconds": all_used,
        "unaccounted_wall_seconds": max(0.0, elapsed - all_used),
        "open_session": next((row for row in reversed(attempts) if row["finish_utc"] is None), None),
        "phases": phases,
    }


@contextmanager
def compute_session(phase, *, receipt=None):
    home = artifact_home()
    home.mkdir(parents=True, exist_ok=True)
    with (home / "compute.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("A Cahokia compute process already holds the campaign lock") from exc
        with sqlite3.connect(home / "campaign.sqlite3") as ledger:
            ledger.execute("""
                CREATE TABLE IF NOT EXISTS compute (
                    id INTEGER PRIMARY KEY, phase TEXT NOT NULL, pid INTEGER NOT NULL,
                    start_utc TEXT NOT NULL, finish_utc TEXT, seconds REAL, outcome TEXT
                )
            """)
            start_utc = utc_now()
            # Charge at most one unobserved heartbeat interval after an interrupted process.
            ledger.execute("""
                UPDATE compute SET finish_utc = ?, outcome = 'interrupted',
                    seconds = coalesce(seconds, 0) + 15
                WHERE finish_utc IS NULL
            """, (start_utc,))
            if phase.startswith("iii-"):
                ledger.row_factory = sqlite3.Row
                rows = ledger.execute("SELECT phase, seconds, finish_utc FROM compute ORDER BY id")
                available = iii_available(phase, iii_budget(rows))
            else:
                used, = ledger.execute(
                    "SELECT coalesce(sum(seconds), 0) FROM compute WHERE substr(phase,1,4) != 'iii-'"
                ).fetchone()
                available = BUDGET_SECONDS - used
            if available <= 0:
                # A refused admission must not roll back recovery of an open row.
                ledger.commit()
                raise RuntimeError("Cahokia active compute budget has been exhausted")
            row_id = ledger.execute(
                "INSERT INTO compute (phase, pid, start_utc) VALUES (?, ?, ?)",
                (phase, os.getpid(), start_utc),
            ).lastrowid
            ledger.commit()
            if receipt is not None:
                receipt.update(ledger_row_id=row_id, ledger_phase=phase, ledger_start_utc=start_utc)
            started = time.monotonic()
            finished = Event()

            def heartbeat():
                with sqlite3.connect(home / "campaign.sqlite3") as writer:
                    while not finished.wait(15):
                        with writer:
                            writer.execute(
                                "UPDATE compute SET seconds = ? WHERE id = ?",
                                (time.monotonic() - started, row_id),
                            )

            ticker = Thread(target=heartbeat, daemon=True)
            ticker.start()
            outcome = "completed"
            try:
                yield available
            except BaseException:
                outcome = "failed"
                raise
            finally:
                finished.set()
                ticker.join()
                ledger.execute(
                    "UPDATE compute SET finish_utc = ?, seconds = ?, outcome = ? WHERE id = ?",
                    (utc_now(), time.monotonic() - started, outcome, row_id),
                )
                # The connection context rolls back on a propagated exception.
                # Persist a handled failure before releasing the compute lock.
                ledger.commit()
