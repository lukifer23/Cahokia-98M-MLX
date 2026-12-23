"""One deterministic mixed trajectory. The committed cursor alone selects the next work."""

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from hashlib import sha256

from .corpus import NATURAL, TILE, work
from .worlds import FAMILIES, rng

MAX_TEXT = (1_100_000_000 // (TILE * NATURAL)) * TILE
DEFAULT_TEXT = (1_000_000_000 // (TILE * NATURAL)) * TILE
BOUNDS = (12, 34, 72, 89, 100)
INTERVALS = (7, 5, 4, 3, 6)
BAG = (
    (6, 6, 3, 3, 4, 3, 3, 4),
    (5, 6, 4, 3, 4, 3, 3, 4),
    (4, 5, 5, 4, 5, 3, 3, 3),
    (4, 5, 5, 4, 5, 3, 3, 3),
    (5, 5, 4, 3, 4, 3, 4, 4),
)
DEPTH = (1, 2, 2, 3)
POST_RESERVE = 26 * 3600


@lru_cache(32)
def bounds(target):
    if type(target) is not int or target % TILE or not TILE * 100 <= target <= MAX_TEXT:
        raise ValueError("invalid natural plan")
    return tuple(target * p // 100 for p in BOUNDS)


def phases(target):
    cuts = bounds(target)
    return tuple((hi - lo) // n for lo, hi, n in zip((0, *cuts[:-1]), cuts, INTERVALS, strict=True))


@lru_cache(16)
def family_bag(phase, block):
    pool = [name for name, n in zip(FAMILIES, BAG[phase], strict=True) for _ in range(n)]
    rng("families", phase, block).shuffle(pool)
    return tuple(pool)


def families(phase, index):
    bag = family_bag(phase, index // 8)
    start = 4 * (index % 8)
    return bag[start : start + 4]


def event_depth(phase, index):
    depths = list(DEPTH)
    rng("event-depth", phase, index // 4).shuffle(depths)
    return depths[index % 4]


def bucket(phase, index):
    """Reserve expensive contexts for a small fraction of integrated applications."""
    number = rng("bucket", phase, index).randrange(128)
    if phase >= 3 and number == 0:
        return 1024
    if phase >= 2 and number < 8:
        return 512
    if phase >= 1 and number < 44:
        return 256
    if phase == 0 and index >= 128 and number < 16:
        return 256
    return 128


@dataclass(frozen=True, slots=True)
class Work:
    stream: str
    phase: int
    index: int
    depth: int
    context: int
    prefix: bool = False

    @property
    def identity(self):
        return sha256(repr(tuple(asdict(self).items())).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Cursor:
    text: int = 0
    events: int = 0
    instruction: int = 0
    replay: int = 0

    @property
    def update(self):
        return self.text + self.events + self.instruction + self.replay

    @property
    def labels(self):
        return self.text * NATURAL

    @property
    def clocks(self):
        return [self.update] * 3 + [self.events + self.instruction]

    def next(self, target=DEFAULT_TEXT, *, long_context=2048, prefix=True):
        if min(asdict(self).values()) < 0 or self.instruction or self.replay or self.text > target:
            raise ValueError("not a pretraining cursor")
        last = done = 0
        for phase, (end, spacing) in enumerate(zip(bounds(target), INTERVALS, strict=True)):
            if self.text <= end:
                due = (self.text - last) // spacing
                position = self.events - done
                if (
                    position < 0
                    or position > due
                    or due - position > 1
                    or (position < due and (self.text - last) % spacing)
                ):
                    raise ValueError("misaligned event and text cursor")
                if position < due:
                    return Work(
                        "event",
                        phase,
                        position,
                        event_depth(phase, position),
                        bucket(phase, position),
                        prefix and self.text * 4 >= target and position % 4 == 2,
                    )
                if self.text < end:
                    context = 1024
                    if long_context >= 2048 and phase >= 1:
                        context = 2048
                        if (
                            phase >= 3
                            and long_context >= 4096
                            and rng("long", self.text).randrange(16) == 0
                        ):
                            context = 4096
                    return Work("text", phase, self.text, work(self.text)[2], context)
            done += (end - last) // spacing
            last = end
        if self.text != target or self.events != done:
            raise ValueError("bad full exposure")
        return None

    def advance(self, item):
        field = {
            "text": "text",
            "event": "events",
            "instruction": "instruction",
            "replay": "replay",
        }[item.stream]
        return replace(self, **{field: getattr(self, field) + 1})
