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
    used = sum(row["seconds"] for row in attempts)
    snapshot = datetime.now(UTC)
    start = attempts[0]["start_utc"] if attempts else None
    elapsed = (snapshot - datetime.fromisoformat(start)).total_seconds() if start else 0.0
    return {
        "snapshot_utc": snapshot.isoformat(), "campaign_first_session_utc": start,
        "budget_seconds": BUDGET_SECONDS, "ledger_seconds": used,
        "remaining_budget_seconds": max(0.0, BUDGET_SECONDS - used),
        "unaccounted_wall_seconds": max(0.0, elapsed - used),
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
            used, = ledger.execute("SELECT coalesce(sum(seconds), 0) FROM compute").fetchone()
            if used >= BUDGET_SECONDS:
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
                yield BUDGET_SECONDS - used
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
