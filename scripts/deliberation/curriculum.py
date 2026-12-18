"""Mix linked semantic worlds into the existing four by four procedural update."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache

from cahokia.iii.batch import Batch, RejectGroup
from cahokia.iii.config import fingerprint
from cahokia.iii.schedule import depth, rng
from scripts.binding import curriculum as old
from scripts.retention import curriculum as prior
from . import scenarios
from .spec import START, FINAL, VERSION

FIRST = START.event_steps - START.start_event
STOP = FINAL.event_steps - FINAL.start_event
ALIGNED = 16 * ((FIRST + 15) // 16)
BAG = (
    ("visible", "echo", "records", "conditional"),
    ("edit", "binding", "action", "time"),
    ("register", "invariance", "copy", "reduction"),
    ("echo", "records", "route", "integrated"),
)
# One unit is a complete four-presentation group. A world may span several groups.
CARRY = old.Assignment("conditional", 167, 2, 0)
WIDTHS = dict(records=6, conditional=5, time=7, reduction=2, route=1, integrated=4)


@dataclass(frozen=True)
class Slot:
    family: str
    world: int
    count: int
    part: int
    parameter: int
    legacy: bool
    carried: bool = False


@lru_cache(maxsize=1)
def plan():
    result = defaultdict(list)
    # One linked group remains from the explicit early cut. Keep its exact variant.
    if old.assignments()["conditional", 835] != CARRY or FIRST != 2091:
        raise ValueError("unexpected linked group at migration")
    for i in range(FIRST, ALIGNED):
        for f, j in prior.placements(i):
            if i == FIRST and (f, j) == ("conditional", 835):
                result[i].append(Slot(f, CARRY.world, CARRY.count, CARRY.variant, 0, False, True))
            else:
                result[i].append(Slot(f, 500000 + j, 1, 0, i % 100 // 4, True))
    positions = defaultdict(list)
    for i in range(ALIGNED, STOP):
        for f in BAG[i % 16 // 4]:
            positions[f].append(i)
    for f, stages in positions.items():
        size = WIDTHS.get(f, 1)
        full = len(stages) // size
        for w in range(full):
            order = list(range(size))
            rng(VERSION, "delivery", f, w).shuffle(order)
            # Interleave shorter work after each increase in reduction length.
            arg = 3 if f == "edit" else 0 if f == "action" else 1
            if f == "reduction":
                phase = min(3, 4 * w // full)
                arg = (3, 4, 6, 8)[phase if w % 4 or phase == 0 else (w // 4) % phase]
            for j, k in enumerate(order):
                idx = stages[w * size + j]
                result[idx].append(
                    Slot(f, w if f in WIDTHS else 600000 + w, size, k, arg, f not in WIDTHS)
                )
        for j, i in enumerate(stages[full * size :]):
            if f not in ("records", "time", "conditional"):
                raise ValueError("cannot truncate a linked world")
            result[i].append(Slot(f, 700000 + j, 1, 0, 1, True))
    if set(result) != set(range(FIRST, STOP)) or any(len(s) != 4 for s in result.values()):
        raise ValueError("missed procedural allocation")
    return {i: tuple(s) for i, s in result.items()}


def groups(seed, f, w, n, arg, legacy, retry):
    if legacy:
        return (tuple(prior.group_events(seed, f, w, arg, retry)),)
    events = scenarios.world(f, w, n, arg, retry)
    if len(events) != 4 * n or len({e.member for e in events}) != len(events):
        raise ValueError("incomplete world")
    result = []
    for i in range(n):
        root = fingerprint([events[0].root, i])
        result.append(tuple(replace(e, root=root) for e in events[4 * i : 4 * (i + 1)]))
    return tuple(result)


class Stream(old.Stream):
    def _bundle(self, f, w, n, arg, legacy):
        failures = Counter()
        for retry in range(256):
            try:
                rendered = groups(self.cfg.seed, f, w, n, arg, legacy, retry)
                part = old.admit(
                    rendered,
                    n,
                    self.tok,
                    self.engine,
                    self.cfg.training.event_length,
                    self.blocked,
                    self.forbidden,
                )
                return part, failures
            except RejectGroup as exc:
                failures[f + "/" + str(exc)] += 1
        raise ArithmeticError(f"cannot replenish {f} world {w}")

    def batch(self, index):
        if type(index) is not int or index not in plan():
            raise ValueError("outside successor allocation")
        rows, retries = [], Counter()
        for s in plan()[index]:
            if s.carried:
                parts, rejected = super()._bundle(s.family, s.world, s.count, None)
            else:
                parts, rejected = self.bundle(s.family, s.world, s.count, s.parameter, s.legacy)
            if s.part == 0:
                retries.update(rejected)
            rows.extend(parts[s.part])
        rng(self.cfg.seed, VERSION, "shuffle", index).shuffle(rows)
        return Batch(depth(self.cfg, 1, "event", index), tuple(rows), dict(retries))
