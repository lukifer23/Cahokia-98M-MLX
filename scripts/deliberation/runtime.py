"""Resource and throughput checks specific to the larger model and phase-local cursor."""

from collections import Counter
from math import isfinite
from statistics import median
from functools import lru_cache
from cahokia.iii.schedule import depth

from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import FLOOR, PROJECT_BYTES, RESERVE, storage
from cahokia.iii.config import Config
from cahokia.iii.limits import LimitExceeded
from cahokia.iii.snapshots import rotation_growth
from scripts.binding import storage as disk
from .spec import config, BASE, START


@lru_cache(maxsize=1024)
def strata(first):
    cfg = config()
    q = (first - BASE - 1) // 10
    text = START.text_steps - START.start_text + q * 9
    event = START.event_steps - START.start_event + q
    return Counter(
        (s, depth(cfg, 1, s, i))
        for s, n, a in (("text", 360, text), ("event", 40, event))
        for i in range(a, a + n)
    )


BLOCK = 400


def blocks(rows, reference):
    return [block(rows[i : i + BLOCK], reference) for i in range(0, len(rows) - BLOCK + 1, BLOCK)]


def block(rows, reference):
    if len(rows) != BLOCK or not 0 < reference < float("inf"):
        raise ValueError("incomplete performance block")
    first = rows[0]["update"]
    if (first - BASE - 1) % BLOCK:
        raise ValueError("wrong block phase")
    cells = Counter()
    for i, row in enumerate(rows):
        stream = "event" if i % 10 == 5 else "text"
        if (
            row["update"] != first + i
            or row["stream"] != stream
            or row["exposure"].get("natural", 0) != (4096 if stream == "text" else 0)
            or not 0 < row["synchronized_seconds"] < float("inf")
            or type(row["cold"]) is not bool
            or not 0 < row["clip_multiplier"] <= 1
            or not all(isfinite(x) and x >= 0 for x in row["gradient_groups"].values())
        ):
            raise ValueError("unmatched stream, charge, gradient or cadence")
        cells[stream, row["depth"]] += 1
    if cells != strata(first):
        raise ValueError("different timing strata")
    seconds = sum(r["synchronized_seconds"] for r in rows)
    rate = 360 * 4096 / seconds
    return dict(
        start=first,
        end=first + BLOCK - 1,
        seconds=seconds,
        rate=rate,
        cold=sum(r["cold"] for r in rows),
        ratio=rate / reference,
        diagnostic=rate <= reference * 0.95,
        slow=rate <= reference * 0.90,
    )


def reference(historical):
    """Use the preceding segment's single-ticket warm blocks, aligned to this exact cursor."""
    rows = historical.trail.rows
    if len(rows) != BASE - 40783 or rows[-1]["update"] != BASE:
        raise ValueError("missing reference segment")
    # Align at the actual incoming phase by walking back whole blocks from the cut.
    selected = [
        d for d in blocks(rows[len(rows) % BLOCK :], 1.0) if d["cold"] == 0 and d["start"] > 40847
    ]
    rates = [d["rate"] for d in selected]
    if len(rates) < 18:
        raise ValueError("insufficient comparable blocks")
    return dict(
        source=historical.trail.state["identity"],
        warm=len(rates),
        intervals=[[b["start"], b["end"], b["rate"]] for b in selected],
        rate=median(rates),
        block=BLOCK,
        investigate=0.95,
        stop=0.90,
        consecutive=2,
    )


def reserves(folder, repair):
    cfg = config()
    path = folder / ("unallocated" if repair else "checkpoints")
    if repair and path.exists():
        raise ValueError("invalid repair reserve")
    unit = cfg.model.summary()["state_bytes"] + disk.MIB
    growth = rotation_growth(cfg, path)
    pin = rotation_growth(cfg, path, new_pin=not (folder / "pins" / "endpoint").exists()) - growth
    original = rotation_growth(Config.load(), run_path() / "checkpoints", new_pin=True)
    if not (folder / "origin" / "pins" / "endpoint").is_dir():
        growth += unit
    return growth, original, pin, unit


def allocation(folder, repair=False):
    return disk.projection(storage(), *reserves(folder, repair))


class Guard(disk.Guard):
    def space(self):
        g, production, pin, unit = reserves(self.path, self.repair)
        usage = storage()
        policy = self.policy
        need = g + production + pin + unit + RESERVE
        if (
            policy["base"] != PROJECT_BYTES
            or policy["temporary"] != RESERVE
            or policy["physical_floor"] != FLOOR
            or policy["serialization"] != unit
            or production != policy["production"]
            or pin > policy["future_pin"]
            or not PROJECT_BYTES <= policy["reserved_ceiling"] <= disk.MAXIMUM
            or usage["available_bytes"] < FLOOR + need
            or usage["project_allocated_bytes"] + need > policy["reserved_ceiling"]
        ):
            raise LimitExceeded("insufficient room for immutable source, migration and rotation")
        self.last_storage = self.clock()
