"""Independently allocate operation and signed result before rejection sampling."""

from collections import Counter
from functools import lru_cache

from cahokia.iii.batch import RejectGroup, arithmetic, encode
from cahokia.iii.config import fingerprint
from cahokia.iii.events import Event, number, reference
from cahokia.iii.execution import Clock
from cahokia.iii.schedule import depth, rng
from scripts.confluence.practice import DOMAINS, safe
from scripts.confluence_analysis.material import features, sign, width

VERSION = "confluence-visible-v2"
FIRST = 2096
MODES = ("split", "grow", "cancel-left", "cancel-right", "free")


def clock(r, availability):
    if availability not in range(4):
        raise ValueError("invalid availability")
    return Clock(
        r.randrange(1700000000, 1900000000) if availability & 2 else None,
        r.randint(1, 85000) if availability & 1 else None,
        r.randrange(1000),
    )


def ordinal(cfg, index):
    """Return a depth and its rank among the matched stage-zero batches."""
    if type(index) is not int or index < FIRST:
        raise ValueError("historical event address")
    d = depth(cfg, 0, "event", index)
    block, slot = divmod(index - FIRST, 4)
    occurrences = sum(
        depth(cfg, 0, "event", i) == d for i in range(index - slot, index)
    )
    return d, block * cfg.training.depths.count(d) + occurrences


@lru_cache(maxsize=256)
def assignments(seed, d, cycle, op):
    """Every 64 examples have both signs at each width and every clock state."""
    if d not in (1, 2, 3) or op not in (2, 3):
        raise ValueError("unsupported arithmetic assignment")
    r = rng(seed, VERSION, "allocation", d, cycle, op)
    cells = []
    for w in range(1, 7):
        for s in (-1, 1):
            # Four distinct states plus one extra. Its allocation is identical by operation.
            clocks = [0, 1, 2, 3, ((w - 1) * 2 + int(s == 1) + cycle + d) % 4]
            r.shuffle(clocks)
            cells.extend((w, s, c, mode) for c, mode in zip(clocks, MODES, strict=True))
    cells.extend((1, 0, c, "zero") for c in range(4))
    # Require positive and negative writer labels at every depth in every period.
    for _ in range(4096):
        r.shuffle(cells)
        if all(
            {-1, 1}.issubset({s for _, s, _, _ in cells[k : k + 4]})
            for k in range(0, 64, 4)
        ):
            return tuple(cells)
    raise ArithmeticError("no balanced writer schedule")


def split(r, w, s, mode):
    """Construct signed additive components. The caller applies the chosen opcode."""
    lo = 10 ** (w - 1)
    if s == 0:
        z = r.randint(1, 999999) * r.choice((-1, 1))
        return z, -z, 0
    if mode == "free":
        mode = r.choice(MODES[:-1])
    if mode == "grow" and w >= 2:
        magnitude = r.randint(lo, 2 * lo - 2)
        left = r.randint(magnitude - lo + 1, lo - 1)
        right = magnitude - left
    else:
        kind = r.choice(("ordinary", "repeat", "internal", "trailing", "boundary"))
        magnitude = number(r, w, kind)
        if mode in ("grow", "split"):
            left = r.randint(1, magnitude - 1) if magnitude > 1 else r.randrange(2)
            right = magnitude - left
        else:
            # For short results include true width decreases. Keep inputs within six digits.
            maximum = min(10 ** (w + 1) - 1, 999999 - magnitude)
            if maximum < 1:
                raise RejectGroup("operand-width")
            offset = r.randint(10 * lo if w < 6 and r.randrange(2) else 1, maximum)
            left, right = magnitude + offset, -offset
            if mode == "cancel-left":
                left, right = right, left
    return s * left, s * right, s * magnitude


def generate(cfg, index, op, attempt):
    d, j = ordinal(cfg, index)
    cycle, slot = divmod(j, 64)
    w, s, c, mode = assignments(cfg.seed, d, cycle, op)[slot]
    r = rng(cfg.seed, VERSION, "values", index, op, attempt)
    a, addend, target = split(r, w, s, mode)
    b = addend if op == 2 else -addend
    if reference(op, a, b) != target or width(target) != w:
        raise ArithmeticError("arithmetic assignment changed")
    # Presentation and clock draws do not change when a pair is rejected.
    display = rng(cfg.seed, VERSION, "layout", d, cycle, op, slot // 2)
    reverse = bool((slot + display.randrange(2)) % 2)
    style = rng(cfg.seed, VERSION, "style", index, op)
    if reverse:
        phrase = f"Given {b}, add it to {a}." if op == 2 else f"Subtract {b} from {a}."
    else:
        verb = style.choice(("Find", "Give"))
        phrase = f"{verb} {a} {'plus' if op==2 else 'minus'} {b}."
    context = style.randrange(4)
    if context == 1:
        phrase = f"For {style.choice(DOMAINS)}, " + phrase[0].lower() + phrase[1:]
    if context == 2:
        phrase = "Use signed integers and give only the result. " + phrase
    if context == 3:
        phrase = phrase + " Give the signed result as one integer."
    return Event(
        fingerprint([VERSION, cfg.seed, index, op, attempt]),
        "visible",
        mode,
        phrase,
        clock(rng(cfg.seed, VERSION, "time", index, op), c),
        str(target),
        ((op, int(reverse), int(not reverse)),),
    )


def accepted(cfg, tok, engine, index, op, blocked, forbidden, retries):
    """Never replace a missing stratum by a different operation, width, sign or clock."""
    for attempt in range(256):
        try:
            e = generate(cfg, index, op, attempt)
            if not safe(e, blocked) or fingerprint(e.text) in forbidden:
                raise RejectGroup("reserved")
            return encode(e, tok, engine, cfg.training.event_length)
        except RejectGroup as exc:
            retries["visible/" + str(exc)] += 1
    raise ValueError("no admissible example for a fixed arithmetic cell")


class Coverage:
    """Measure resolved, accepted instructions, independently of the allocator."""

    def __init__(self):
        self.cells = Counter()
        self.signs = Counter()
        self.order = Counter()
        self.operations = Counter()
        self.traits = Counter()
        self.clocks = Counter()
        self.joint = Counter()

    def add(self, e, d):
        if e.family != "visible" or not e.required or len(e.program) != 1:
            raise ValueError("not an arithmetic presentation")
        ((op, a, b),) = arithmetic(e)
        v = int(e.answer)
        _, x, y = e.program[0]
        if {x, y} != {0, 1} or op not in (2, 3):
            raise ValueError("invalid visible operands")
        self.cells[op, d, sign(v), width(v)] += 1
        self.operations[op, sign(v)] += 1
        self.clocks[op, d, e.clock.availability] += 1
        self.joint[op, d, e.clock.availability, sign(v), width(v)] += 1
        self.signs[op, sign(a), sign(b)] += 1
        self.order[op, d, x] += 1
        for k in features(op, a, b):
            self.traits[op, k] += 1

    def verify(self):
        expected = Counter()
        for op in (2, 3):
            for d, k in ((1, 1), (2, 2), (3, 1)):
                for s in ("pos", "neg"):
                    for w in range(1, 7):
                        expected[op, d, s, w] = 5 * k
                expected[op, d, "zero", 1] = 4 * k
                if any(self.order[op, d, z] != 32 * k for z in (0, 1)) or any(
                    self.clocks[op, d, c] != 16 * k for c in range(4)
                ):
                    raise ValueError("unbalanced visible layout or time")
            if any(
                self.signs[op, a, b] == 0
                for a in ("neg", "pos")
                for b in ("neg", "pos")
            ) or any(
                self.traits[op, t] == 0 for t in ("grow", "shrink", "carry", "borrow")
            ):
                raise ValueError("missing operand or decimal case")
        for _, d, s, w in expected:
            for c in range(4):
                if (
                    not self.joint[2, d, c, s, w]
                    or self.joint[2, d, c, s, w] != self.joint[3, d, c, s, w]
                ):
                    raise ValueError("operation predicts a signed width or clock cell")
        if self.cells != expected:
            raise ValueError("accepted signed width quotas changed")

        def export(counts):
            return {"/".join(map(str, k)): v for k, v in counts.items()}

        return {k: export(c) for k, c in vars(self).items()}
