"""Counterbalanced phase-local stream, family and depth plans with independent keys."""

from dataclasses import dataclass
from random import Random

from .config import fingerprint

# Existing random streams define the longitudinal development roots.
SEED_SPACE = "iii-schedule-v1"
POLICY = "iii-schedule-v2"
INTRO = ("copy", "echo", "binding")
BASIC = ("action", "edit", "conditional", "invariance")
COMPOSE = ("register", "reduction", "records", "time")
FAMILIES = INTRO + BASIC + COMPOSE + ("integrated",)
# Each bag spans four sets of four roots at production geometry.
BAGS = (
    ("echo",) * 6 + ("copy", "binding") * 3 + ("action",) * 4,
    INTRO * 2 + BASIC * 2 + ("action", "echo"),
    INTRO + BASIC + COMPOSE * 2 + ("echo",),
    INTRO + BASIC + COMPOSE + ("integrated",) * 4 + ("echo",),
)
# Earliest permissible transition and hard stop as percentages of planned natural labels.
BANDS = ((10, 15), (30, 40), (65, 75), (100, 100))


def rng(*keys):
    return Random(int(fingerprint([SEED_SPACE, *keys]), 16))


def balanced(choices, offset, *keys):
    epoch, at = divmod(offset, len(choices))
    values = list(choices)
    rng("order", *keys, epoch).shuffle(values)
    return values[at]


def depth(config, stage, stream, index):
    if stream not in ("text", "event") or index < 0 or stage not in range(len(BAGS)):
        raise ValueError("invalid depth stratum")
    return balanced(config.training.depths, index, config.seed, "depth", stage, stream)


def placements(config, stage, batch):
    if stage not in range(len(BAGS)) or batch < 0:
        raise ValueError("invalid curriculum position")
    width = config.training.event_rows // 4
    start = (batch // 4) * width
    bag = BAGS[stage]
    slots = [(family, bag[:i].count(family)) for i, family in enumerate(bag)]
    families = [
        balanced(slots, pos, config.seed, POLICY, "families", stage)
        for pos in range(start, start + width)
    ]
    rng(config.seed, POLICY, "within", stage, batch).shuffle(families)
    return tuple(families)


def families(config, stage, batch):
    return tuple(name for name, _ in placements(config, stage, batch))


@dataclass(frozen=True)
class Cursor:
    stage: int = 0
    text_steps: int = 0
    event_steps: int = 0
    start_text: int = 0
    start_event: int = 0

    @property
    def update(self):
        return self.text_steps + self.event_steps

    @property
    def local(self):
        return self.update - self.start_text - self.start_event

    def validate(self, config, *, expected_update=None):
        if expected_update is not None and (
            type(expected_update) is not int or self.update != expected_update
        ):
            raise ValueError("optimizer step and cursor differ")
        if (
            any(type(i) is not int or i < 0 for i in vars(self).values())
            or self.stage not in range(4)
            or self.start_text > self.text_steps
            or self.start_event > self.event_steps
            or (self.stage == 0 and self.start_text + self.start_event)
            or (self.stage > 0 and not self.start_text)
            or self.local // config.training.event_intervals[self.stage]
            != self.event_steps - self.start_event
        ):
            raise ValueError("invalid procedural or natural cursor")
        return self

    def next(self, config):
        self.validate(config)
        event = (self.local + 1) % config.training.event_intervals[self.stage] == 0
        stream = "event" if event else "text"
        i = self.event_steps - self.start_event if event else self.text_steps - self.start_text
        return stream, i, depth(config, self.stage, stream, i)

    def applied(self, config):
        event = self.next(config)[0] == "event"
        return Cursor(
            self.stage,
            self.text_steps + int(not event),
            self.event_steps + int(event),
            self.start_text,
            self.start_event,
        ).validate(config)

    def transition(self, config, total):
        if self.stage == 3 or not self.in_band(config, total):
            raise ValueError("outside stage transition band")
        return Cursor(
            self.stage + 1, self.text_steps, self.event_steps, self.text_steps, self.event_steps
        ).validate(config)

    def in_band(self, config, total):
        if type(total) is not int or total < config.training.text_targets:
            raise ValueError("invalid natural budget")
        lo, hi = BANDS[self.stage]
        used = self.text_steps * config.training.text_targets
        return lo * total <= 100 * used <= hi * total

    def at_cap(self, config, total):
        _, hi = BANDS[self.stage]
        return (self.text_steps + 1) * config.training.text_targets * 100 > hi * total


def rate_fraction(config, cursor, total, *, opening=0):
    """Warm up by applied update, then cosine decay over the final token fraction."""
    import math

    cursor.validate(config)
    train = config.training
    used = cursor.text_steps * train.text_targets
    if type(total) is not int or not 0 <= used < total:
        raise ValueError("invalid planned natural target count")
    ramp = min(1.0, (opening + cursor.update + 1) / train.warmup)
    phase = max(0.0, 1.0 - (1.0 - used / total) / train.decay_fraction)
    return ramp * (0.1 + 0.9 * (1 + math.cos(math.pi * phase)) / 2)
