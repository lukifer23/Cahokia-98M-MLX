"""Preserve the actual III.2 slot allocation while rotating independent semantic contrasts."""

from collections import Counter
from functools import lru_cache

from cahokia.iii.batch import RejectGroup
from cahokia.iii.config import fingerprint
from cahokia.iii.schedule import depth, rng
from scripts.binding import curriculum as binding
from scripts.confluence.practice import safe
from scripts.deliberation import curriculum as previous
from . import practice, teacher, worlds
from .policy import VERSION

RENDER = {
    "conditional": worlds.condition,
    "time": worlds.time_questions,
    "integrated": worlds.integrated,
    "records": worlds.records,
    "route": worlds.routing,
    "reduction": worlds.reductions,
    "echo": practice.decimal,
    "copy": practice.decimal,
    "visible": practice.decimal,
    "register": practice.register,
    "edit": practice.edit,
    "action": practice.named,
    "invariance": practice.named,
    "contrast": practice.named,
    "binding": practice.binding,
}


def render(family, index, count, retry):
    w = worlds.World(family, index, retry)
    if family in ("records", "time") and count == 1:
        practice.edges(w)
    else:
        RENDER[family](w)
    if len(w.items) != count * 4 or len({q.event.member for q in w.items}) != count * 4:
        raise ValueError("incomplete linked situation")
    return w.items


@lru_cache(maxsize=1)
def plan():
    """The historical schedule supplies group counts, never a length or task parameter."""
    schedule = {}
    for i, slots in sorted(previous.plan().items()):
        schedule[i] = tuple((s.family, s.world, s.count, s.part, s.carried) for s in slots)
    return schedule


class Stream(binding.Stream):
    def __init__(self, cfg, tok, engine, reserved):
        super().__init__(cfg, tok, engine, reserved)
        self.last = {}

    def _bundle(self, f, index, size):
        rejected = Counter()
        length = self.cfg.training.event_length
        for attempt in range(1024):
            try:
                items = render(f, index, size, attempt)
                for q in items:
                    e = q.event
                    if fingerprint(e.text) in self.forbidden:
                        raise RejectGroup("prompt")
                    if not safe(e, self.blocked):
                        raise RejectGroup("reserved")
                examples = [
                    (teacher.encode(q.event, self.tok, self.engine, length), q.factors)
                    for q in items
                ]
            except RejectGroup as exc:
                rejected[f + "/" + str(exc)] += 1
                continue
            return tuple(tuple(examples[k : k + 4]) for k in range(0, len(examples), 4)), rejected
        raise ArithmeticError(f"cannot replenish {f} {index}: {rejected}")

    def batch(self, index):
        if type(index) is not int or index not in plan():
            raise ValueError("outside sealed event suffix")
        rows, retries = [], Counter()
        self.last = {}
        for f, w, n, k, carried in plan()[index]:
            if carried:
                if index != previous.FIRST or f != "conditional" or w != 167 or k != 0:
                    raise ValueError("wrong transition")
                bundle, rejected = super()._bundle(f, w, n, None)
                group = [(ex, dict(world=w, carried=True)) for ex in bundle[k]]
            else:
                bundle, rejected = self.bundle(f, w, n)
                group = bundle[k]
            if k == 0:
                retries.update(rejected)
            for example, tags in group:
                e = example.event
                self.last[e.root, e.member] = tags
                rows.append(example)
        if len(self.last) != 16 or len({ex.event.root for ex in rows}) != 4:
            raise ValueError("wrong packing")
        rng(self.cfg.seed, VERSION, "shuffle", index).shuffle(rows)
        return teacher.Batch(depth(self.cfg, 1, "event", index), tuple(rows), dict(retries))
