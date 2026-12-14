"""Four-member counterfactual roots. References are independent of WASM and the decoder."""

from dataclasses import dataclass, replace

from .config import fingerprint
from .execution import Clock
from .schedule import FAMILIES, balanced, rng

SCHEMA = "iii-scenarios-v1"
NAMES = {
    "train": ("ash", "elm", "bay", "oak", "fir", "ivy"),
    "development": ("red", "lime", "blue", "teal", "tan", "pink"),
    "transfer": ("birch", "alder", "cedar", "maple", "pine", "larch"),
}
DOMAINS = {
    "train": ("box", "lot", "kit"),
    "development": ("crate", "cart", "pallet"),
    "transfer": ("sample", "parcel", "vial"),
}
SIGNS = ("plus", "minus", "times", "compare", "minimum", "maximum")


@dataclass(frozen=True)
class Event:
    root: str
    family: str
    member: str
    text: str
    clock: Clock
    answer: str
    program: tuple = ()
    supplied: tuple = ()

    @property
    def required(self):
        return bool(self.program) and not self.supplied


def withheld(n):
    """Training never requests these absolute results or uses them as operands."""
    n = abs(n)
    return 70000 <= n < 80000 or (n >= 100 and n % 100 in (57, 58))


def decomposition(a, b):
    # Hold out both permutations of the visible operand pair for action tests.
    bucket = int(fingerprint(["iii-actions", sorted((a, b))])[:12], 16) % 10
    return "transfer" if bucket == 0 else "development" if bucket == 1 else "train"


def reference(op, a, b):
    return (a + b, a - b, a * b, int(a > b) - int(a < b), min(a, b), max(a, b))[op - 2]


def statement(op, a, b):
    if op == 5:
        return f"compare {a} with {b}; give sign of first minus second"
    if op in (6, 7):
        return f"{SIGNS[op-2]} of {a} and {b}"
    return f"{a} {SIGNS[op-2]} {b}"


def number(r, width, kind):
    lo = 10 ** (width - 1)
    ordinary = r.randrange(lo, 10 * lo)
    repeated = int(str(r.randint(1, 8)) * width)
    internal = (ordinary // 100) * 100 + ordinary % 10
    return {
        "ordinary": ordinary,
        "boundary": 10 * lo - 1,
        "repeat": repeated,
        "internal": internal if width >= 3 else ordinary,
        "zero": 0,
        "trailing": (ordinary // 10) * 10 if width > 1 else ordinary,
    }[kind]


def scenario(seed, split, family, index, *, stage=3, retry=0):
    if (
        split not in NAMES
        or family not in FAMILIES
        or stage not in range(4)
        or any(type(i) is not int or i < 0 for i in (index, retry))
    ):
        raise ValueError("unknown scenario identity")
    keys = (seed, SCHEMA, split, family, stage)

    def random(field):
        return rng(*keys, index, field, retry)

    def pick(field, items):
        return balanced(items, index, *keys, field)

    root = fingerprint([*keys, index, retry])
    numbers = random("numbers")
    for _ in range(256):
        a, b, c = numbers.sample(range(-83, 84), 3)
        if family != "action" or decomposition(a, b) == split:
            break
    else:
        raise RuntimeError("exhausted split-specific operand sampler")
    name, other, third = random("entity").sample(NAMES[split], 3)
    r = random("times")
    utc, age, event = r.randrange(1700000000, 1900000000), r.randint(1, 85000), r.randrange(1000)
    clocks = [
        Clock(utc if state & 2 else None, age if state & 1 else None, event) for state in range(4)
    ]
    clock = clocks[pick("availability", range(4))]
    style = pick("template", range(2))
    intro = {
        "train": ("Give", "Find"),
        "development": ("State", "Return"),
        "transfer": ("Report", "Write"),
    }[split][style]

    def row(member, text, value, program=(), time=clock, *, hidden=()):
        return Event(root, family, member, text, time, str(value), program, hidden)

    if family in ("echo", "copy"):
        width = pick("digits", range(1, (3, 4, 5, 5)[stage] + 1))
        kind = pick(
            "pattern", ("ordinary",) * 5 + ("boundary", "repeat", "internal", "zero", "trailing")
        )
        m = number(random("magnitude"), width, kind)
        if split == "transfer":
            m = (
                70000 + random("reserved").randrange(9998)
                if index % 2
                else 100 * random("unseen").randrange(1, 690) + 57
            )
        values = (m, m + 1, -m, -m - 1) if m else (0, 1, -1, -2)
        op = pick("operation", (2, 3))
        rows = []
        for j, n in enumerate(values):
            if family == "copy":
                text = f"{intro} the exact integer on {name}: {n}."
                rows.append(row(str(j), text, n))
            else:
                # A hidden, independently executable operand decomposition. No marker or
                # field label: the neutral prompt is deliberately uninformative.
                first = random(f"operand{j}").randint(-9999, 9999)
                second = n - first if op == 2 else first - n
                text = f"{intro} the verified result for {name}."
                rows.append(row(str(j), text, n, ((op, 0, 1),), hidden=(first, second)))
        return tuple(rows)

    rotate = pick("record order", (False, True))
    records = [(name, a), (other, b)]
    if rotate:
        records.reverse()
    ka, kb = int(rotate), int(not rotate)
    facts = "; ".join(f"{key}={value}" for key, value in records)
    if family == "binding":
        return tuple(
            row(str(j), f"{facts}; {third}={c}. {intro} {key}.", value)
            for j, (key, value) in enumerate(((name, a), (other, b), (third, c)))
        ) + (
            row("revision", f"{facts}; now {name}={c}. {intro} current {name}.", c),
        )
    if family == "action":
        op = pick("math", (2, 3, 4))
        rows = []
        for i, (k, v, l, w, ik, il) in enumerate(
            ((name, a, other, b, ka, kb), (other, b, name, a, kb, ka))
        ):
            operation = op if i == 0 else (3 if op != 3 else 2)
            prefix = f"{facts}. {intro} " if style else f"{intro} from {facts}; "
            rows.extend(
                (
                    row("get" + str(i), prefix + k + ".", v),
                    row(
                        "use" + str(i),
                        prefix + statement(operation, k, l) + ".",
                        reference(operation, v, w),
                        ((operation, ik, il),),
                    ),
                )
            )
        return tuple(rows)
    if family == "edit":
        op = pick("op", range(2, 8))
        alt = pick("alternate", tuple(x for x in range(2, 8) if x != op))
        if 5 in (op, alt) and pick("equality", range(3)) == 0:
            b = a
        return tuple(
            row(member, f"{intro} {statement(code,x,y)}.", reference(code, x, y), ((code, 0, 1),))
            for member, code, x, y in (
                ("base", op, a, b),
                ("edit", alt, a, b),
                ("reverse", op, b, a) if a != b else ("unequal", op, c, a),
                ("replace", alt, c, a),
            )
        )
    if family == "conditional":
        return tuple(
            row(
                str(i),
                f"{facts}. If {third} is {p} pick {name} else {other}. "
                f"{third}={flag}. {intro} value.",
                a if (flag > 0) == (p == "positive") else b,
            )
            for i, (p, flag) in enumerate(
                (("positive", 1), ("positive", -1), ("negative", 1), ("negative", -1))
            )
        )
    if family == "invariance":
        op = pick("op", (2, 3, 4, None))
        text = f"{facts}. {intro} " + (name if op is None else statement(op, name, other)) + "."
        ans = a if op is None else reference(op, a, b)
        return tuple(
            row(str(i), text, ans, () if op is None else ((op, ka, kb),), time=t)
            for i, t in enumerate(clocks)
        )

    if family == "register":
        op = pick("op", (2, 3, 4))
        alt = 3 if op != 3 else 2
        last = pick("last", (2, 3, 4, 6, 7))
        rows = []
        for member, code, x, y, tail in (
            ("base", op, a, b, last),
            ("edit", alt, a, b, last),
            ("reverse", op, b, a, last),
            ("constant", op, a, b, 4),
        ):
            value = reference(code, x, y)
            if member == "constant":
                z, addr, expression = 2, 35, "double it"
            else:
                z, addr, expression = c, 2, statement(tail, "it", c)
            text = f"{intro} {statement(code,x,y)}; then {expression}."
            tape = ((code, 0, 1), (tail, 32, addr))
            rows.append(row(member, text, reference(tail, value, z), tape))
        return tuple(rows)
    if family == "reduction":
        ns = (a, b, c, *random("extras").sample(range(-70, 71), pick("length", range(3))))
        rows = []
        for member, op, label, fn in (
            ("base", 6, "minimum", min),
            ("edit", 7, "maximum", max),
            ("sum", 2, "sum", sum),
            ("span", 3, "maximum minus minimum", None),
        ):
            if member == "span":
                # Separate chains fit within eight writes for at most four inputs.
                items = ns[:4]
                n = len(items)
                tape = [(6, 0, 1)] + [(6, 30 + i, i) for i in range(2, n)]
                tape += [(7, 0, 1)] + [(7, 29 + n + i, i) for i in range(2, n)]
                tape.append((3, 32 + 2 * n - 3, 32 + n - 2))
                target = max(items) - min(items)
            else:
                items = ns
                tape = [(op, 0, 1)] + [(op, 30 + i, i) for i in range(2, len(items))]
                target = fn(items)
            rows.append(
                row(
                    member,
                    f"{intro} {label} of " + "; ".join(map(str, items)) + ".",
                    target,
                    tuple(tape),
                )
            )
        return tuple(rows)
    if family == "records":
        return (
            row("base", f"{facts}. {name} is now {c}. {intro} latest {name}.", c),
            row("edit", f"{facts}. {other} is now {c}. {intro} latest {name}.", a),
            row("sum", f"{facts}. {name} is now {c}. {intro} current sum.", c + b, ((2, 2, kb),)),
            row(
                "difference",
                f"{facts}. {other} is now {c}. {intro} current {name} minus {other}.",
                a - c,
                ((3, ka, 2),),
            ),
        )

    bound = pick("threshold", (5, 30, 60, 600, 3600, 43200)) + r.randrange(5)
    direction = pick("direction", ("below", "at least"))
    times = [Clock(clock.utc, elapsed, event) for elapsed in (bound - 1, bound, bound + 1, None)]
    rows = []
    if family == "time":
        text = f"{intro} yes if elapsed seconds are {direction} {bound}, no otherwise; unknown if missing."
    else:
        domain = pick("domain", DOMAINS[split])
        amount = random("quantity").randint(2, 12)
        text = (
            f"{domain} rates {facts}; now {name}={c}. Use {name} if age (s) {direction} {bound} "
            f"else {other}. Total for {amount}; missing age means unknown."
        )
    for member, t in zip(("before", "equal", "after", "missing"), times, strict=True):
        if t.elapsed is None:
            rows.append(row(member, text, "unknown", time=t))
            continue
        match = (t.elapsed < bound) == (direction == "below")
        if family == "time":
            rows.append(row(member, text, "yes" if match else "no", time=t))
        else:
            rows.append(
                row(
                    member,
                    text,
                    (c if match else b) * amount,
                    ((4, 2 if match else kb, 4),),
                    time=t,
                )
            )
    return tuple(rows)
