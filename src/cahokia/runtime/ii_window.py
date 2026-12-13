"""Intervention-relative limits in charged managed broad time, including failed attempts."""

import math
import sqlite3
from contextlib import closing

from cahokia.campaign import artifact_home
from cahokia.runtime.ii_migration import UPDATE

BASE = 95575.79222375
LIMITS = {"verify": 180, "a": 900, "b": 1800, "c": 7200, "d": 21600}
RESERVE = 60  # stop updates early for the covering save, evaluation and close


def allowance(window, state, spent):
    if window not in LIMITS or not math.isfinite(spent) or spent < 0:
        raise ValueError("a bounded II.1 review window is required")
    prior = state.get("refinement_window")
    if state["update"] == UPDATE:
        if window != "verify" or prior is not None:
            raise ValueError("qualification must start at the parent")
    elif state["update"] < UPDATE or prior not in LIMITS:
        raise ValueError("invalid II.1 boundary")
    elif window != prior:
        if list(LIMITS).index(window) != list(LIMITS).index(prior)+1 or spent < LIMITS[prior]-RESERVE-2:
            raise ValueError("previous II.1 window incomplete")
    left = LIMITS[window]-spent-RESERVE
    if left < 60:
        raise ValueError("II.1 review boundary reached")
    return left


def spent_seconds():
    with closing(sqlite3.connect(f"{(artifact_home()/'campaign.sqlite3').as_uri()}?mode=ro", uri=True)) as ledger:
        original, total = ledger.execute(
            "SELECT sum(CASE WHEN id<=211 THEN seconds ELSE 0 END), sum(seconds) FROM compute "
            "WHERE phase='managed-ii-broad' AND finish_utc IS NOT NULL").fetchone()
    if original is None or abs(original-BASE) > 1e-6:
        raise ValueError("II broad ledger origin differs")
    return total-original
