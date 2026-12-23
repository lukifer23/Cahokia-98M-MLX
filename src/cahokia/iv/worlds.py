"""Linked IV worlds. Semantic assignments and requested roles are used to check and label data only."""

from dataclasses import dataclass, replace
from hashlib import sha256
import random

from cahokia.compute import MIN_I32, MAX_I32
from cahokia.iii.execution import Clock

FAMILIES = (
    "operations",
    "revision",
    "reduction",
    "register",
    "temporal",
    "comparison",
    "commerce",
    "reading",
)
NAMES = {
    "train": "Elm Ash Holly Oak Rose Lake Sky Mars Grove Dawn Spring Kite Silver Rio North East West South Copper Zinc Blue Green Gold Pine Violet River Birch Jay Robin Fox Fern Mint Maple Lina Joel Max Iris Tim Bea Eve Owen Mira Sage Ruby Dana Evan Jess Reed Sam Quinn Ana".split(),
    "dev": "Cedar Lark Dell Harbor Bay Lane Delta DeltaX Echo Gem Jade Palm IrisX Plum Peach Luna Pearl Noel Juno Ariel Devon Ari SageX".split(),
    "blind": "Alder Mesa Cove Quay Coral Glen Moor Opal Onyx Linen Sable Teal Taupe RiverX Rook Wren Amber Cora Niko Teo Edda Ira Lila Uma".split(),
    "calibrate": "Hawk Pond Red Canyon Cotton Wool GoldX Tan PineX Hazel Gina Ellen Pablo Meg Clem Eden Jean Dale Isla Ivan".split(),
}
INTRO = (
    "",
    "Check this record. ",
    "Here is the latest report. ",
    "Use these figures. ",
    "A note from the team. ",
    "Read the following entry. ",
    "For today's review, ",
    "For this request, ",
)
DIRECTIVES = (
    "Give only",
    "Return",
    "Find",
    "Report",
    "What is",
    "Please give",
    "Give",
    "Show only",
    "I need",
    "Provide",
)
METADATA = (
    "",
    "",
    "The folder is marked ‘total’. ",
    "The log includes a sum column. ",
    "Ignore the note about differences. ",
    "The product label is unrelated. ",
    "This is a same-day report. ",
    "This page is from the archive. ",
)
NWORDS = "zero one two three four five six seven eight nine ten".split()
HELD = "dev", "blind"


@dataclass(frozen=True, slots=True)
class Case:
    family: str
    text: str
    values: tuple
    entities: tuple
    clock: Clock
    answer: str
    tape: tuple = ()
    direct: int = -1
    relation: tuple = ()
    supplied: tuple = ()
    wording: str = ""
    opening: str = ""
    changed: bool = False

    @property
    def required(self):
        return bool(self.tape) and not self.supplied


class Retry(ValueError):
    """Whole world is resampled on a bounded overflow or length rejection."""


def rng(*key):
    return random.Random(
        int.from_bytes(sha256(repr(("assembly-world-1", key)).encode()).digest()[:16], "little")
    )


def draw(r, *, positive=False, reading=False):
    if reading and r.random() < 0.14:
        return r.choice([0, 1, -1, 10, -10, MIN_I32, MAX_I32])
    limit = r.choice(
        (9, 99, 99, 999, 9999, 99999, 999999, MAX_I32)
        if reading
        else (9, 20, 50, 80, 99, 99, 120, 250, 400, 999, 2500)
    )
    x = r.randint(0, limit)
    return -x if not positive and r.random() < 0.29 else x


def show(x, r, *, currency=False):
    digits = f"{abs(x):,}" if abs(x) >= 1000 and r.random() < 0.35 else str(abs(x))
    sign = (
        r.choice(("-", "-", "−")) if x < 0 else ("+" if not currency and r.random() < 0.08 else "")
    )
    return sign + ("$" if currency else "") + digits


def irrelevant(r):
    return Clock(
        r.randint(1450000000, 1980000000) if r.getrandbits(1) else None,
        r.choice((0, r.randint(1, 98765))) if r.getrandbits(1) else None,
    )


def calculate(op, x, y):
    if op == 2:
        return x + y
    if op == 3:
        return x - y
    if op == 4:
        return x * y
    if op == 5:
        return (x > y) - (x < y)
    if op == 6:
        return min(x, y)
    if op == 7:
        return max(x, y)
    raise ValueError("nonbinary operation")


def expression(op, a, b, style, split):
    # New wording changes the dependency between grammatical and numerical order.
    choices = {
        2: (
            f"the sum of {a} and {b}",
            f"{a} plus {b}",
            f"{a} increased by {b}",
            f"the combined amount for {b} and {a}",
            f"the balance when {b} is added to {a}",
            f"the total across {a} and {b}",
            f"the resulting figure after crediting {b} to {a}",
        ),
        3: (
            f"{a} minus {b}",
            f"the remainder after deducting {b} from {a}",
            f"the ordered difference, {a} less {b}",
            f"{a} decreased by {b}",
            f"the balance when {b} is taken away from {a}",
            f"the result with {b} deducted from {a}",
            f"what remains of {a} once {b} has been debited",
        ),
        4: (
            f"the product of {a} and {b}",
            f"{a} multiplied by {b}",
            f"the total for {a} lots with {b} per lot",
            f"{b} times {a}",
            f"the cost of {a} units at {b} each",
            f"the yield of {b} batches, each producing {a}",
            f"the full output at {a} per run over {b} runs",
        ),
        5: (
            f"the sign of {a} minus {b}",
            f"the comparison sign for {a} versus {b}",
            f"the sign of the difference from {b} to {a}",
            f"the signed comparison of {a} with {b}",
            f"the sign after subtracting {b} from {a}",
            f"the sign of the change from {b} to {a}",
            f"the direction of the move from {b} to {a} as a sign",
        ),
        6: (
            f"the smaller of {a} and {b}",
            f"the minimum of {a} and {b}",
            f"the lesser value between {b} and {a}",
            f"the lower figure for the pair {a} and {b}",
            f"whichever is lower, {b} or {a}",
            f"the bottom value across {a} and {b}",
            f"the low end of the pair {a} and {b}",
        ),
        7: (
            f"the larger of {a} and {b}",
            f"the maximum of {a} and {b}",
            f"the greater value between {b} and {a}",
            f"the higher figure for the pair {a} and {b}",
            f"whichever is higher, {b} or {a}",
            f"the top value across {a} and {b}",
            f"the high end of the pair {a} and {b}",
        ),
    }
    index = {"dev": 5, "blind": 6}.get(split, style % 5)
    return choices[op][index], f"op{op}.{index}"


def phrase(directive, subject):
    if subject.startswith("what") and directive == "What is":
        return subject[0].upper() + subject[1:] + "?"
    return directive + " " + subject + ("?" if directive.startswith(("What", "Which")) else ".")


class World:
    def __init__(self, split, key, family, phase, long=0):
        self.split = split
        self.key = (split, key)
        self.family = family
        self.phase = phase
        self.long = long
        self.clock = irrelevant(self.r("clock"))
        self.opening = self.r("intro").choice(INTRO)
        self.directive = self.r("directive").choice(DIRECTIVES)
        self.note = self.r("note").choice(METADATA)
        self.names = self.r("names").sample(NAMES[split], 12)
        if self.r("identifiers").random() < 0.27:
            self.names = [f"{n}{self.r('id', i).randint(1, 99)}" for i, n in enumerate(self.names)]
        self.values = []
        self.entities = []
        self.facts = []
        self.currency = self.r("money").random() < 0.13
        self.changed = False

    def r(self, *key):
        return rng(self.key, key)

    def mention(self, key, value, *, money=None):
        pos = len(self.values)
        self.values.append(value)
        self.entities.append(key)
        return show(
            value, self.r("display", pos), currency=self.currency if money is None else money
        )

    def position(self, key, first=False):
        places = [i for i, k in enumerate(self.entities) if k == key]
        return places[0] if first else places[-1]

    def describe(self, key, first=False):
        n = self.names[key]
        if first:
            return f"the original value of {n}"
        if self.changed:
            return f"the current value of {n}"
        return n

    def case(
        self,
        subject,
        answer,
        *,
        tape=(),
        direct=-1,
        clock=None,
        relation=(),
        supplied=(),
        wording="",
        preamble="",
    ):
        facts = list(self.facts)
        if self.note:
            facts.insert(self.r("note-position").randrange(len(facts) + 1), self.note.strip())
        if self.long:
            fillers = (
                "The archived paperwork was filed by the evening staff after the handover.",
                "A copy went to the coordinator, who will check the record against the original invoice.",
                "The delivery team uses the same labels for the morning and afternoon shifts.",
                "Some entries were written in pencil while the permanent register was being prepared.",
                "The figures below the divider refer to a separate shipment and are filed elsewhere.",
                "The supervisor asked for a concise reply for the running worksheet.",
                "The printed log and the desk copy follow the same naming convention.",
                "An assistant checked the spelling of each account before circulating this note.",
                "The names in this report are labels for entries in the working ledger.",
                "The instructions apply to the figures in this report even when a heading is repeated.",
                "A later reconciliation will be handled by the office once this request is complete.",
                "We keep the affected records together in the same folder for easy reference.",
            )
            order = self.r("context").sample(fillers, len(fillers))
            if self.long > len(order):
                places = (
                    "annex",
                    "warehouse",
                    "workshop",
                    "tool room",
                    "reception desk",
                    "delivery bay",
                    "main office",
                    "east wing",
                    "central depot",
                    "assembly room",
                    "supply counter",
                    "store room",
                )
                tasks = (
                    "prepared a separate delivery note",
                    "checked each label against the packing list",
                    "forwarded a copy to the central office",
                    "left a signed sheet in the tray",
                    "copied the paperwork for the next shift",
                    "kept the old receipts in storage",
                )
                for place in self.r("places").sample(places, len(places))[: self.long - len(order)]:
                    a, b = self.r("tasks", place).sample(tasks, 2)
                    order.append(f"At the {place}, the staff {a} before closing. They also {b}.")
            for line in order[: min(self.long, len(order))]:
                facts.insert(self.r("insert", line).randrange(len(facts) + 1), line)
        lead = self.opening + (" ".join(facts) + " " if facts else "")
        text = lead + preamble + phrase(self.directive, subject)
        if type(answer) is int and not MIN_I32 <= answer <= MAX_I32:
            raise Retry("overflow")
        return Case(
            self.family,
            text,
            tuple(self.values),
            tuple(self.entities),
            clock if clock is not None else self.clock,
            str(answer),
            tuple(tape),
            direct,
            relation,
            supplied,
            wording,
            self.opening + "|" + self.directive,
            self.changed,
        )

    def facts_for(self, count, changes, positive=False):
        self.changed = bool(changes)
        r = self.r("values")
        values = [draw(r, positive=positive) for _ in range(count)]
        if self.r("tie").random() < 0.13:
            values[1] = values[0]
        base = list(range(count))
        self.r("fact-order").shuffle(base)
        entries = [(k, False) for k in base]
        for key in changes:
            lo = max(i for i, (n, _) in enumerate(entries) if n == key) + 1
            entries.insert(
                self.r("correction-position", len(entries)).randint(lo, len(entries)), (key, True)
            )
        for j, (key, change) in enumerate(entries):
            name = self.names[key]
            value = values[key]
            if change:
                prior = value
                while value == prior:
                    value = draw(r, positive=positive)
                values[key] = value
            literal = self.mention(key, value)
            if change:
                choices = (
                    f"{name} was then corrected to {literal}.",
                    f"Update {name} to {literal}.",
                    f"The revised figure for {name} is {literal}.",
                    f"{name} now shows {literal}.",
                    f"A correction puts {name} at {literal}.",
                    f"Use {literal} in place of the earlier {name} entry.",
                )
                if self.split in HELD:
                    choices = (f"The replacement entry for {name} reads {literal}.",)
            else:
                choices = (
                    f"{name} started at {literal}.",
                    f"{name}: {literal}.",
                    f"Record {literal} for {name}.",
                    f"The first entry for {name} is {literal}.",
                    f"{name} was listed as {literal}.",
                )
            self.facts.append(self.r("fact-wording", j).choice(choices))

    def record(self):
        revised = self.family == "revision"
        op = self.r("op").choice((2, 2, 3, 3, 3, 4, 5, 6, 7))
        contrast = self.r("contrast").choice([v for v in (2, 3, 4, 5, 6, 7) if v != op])
        count = self.r("distractors").randint(3 if revised else 2, 4 if self.phase == 0 else 6)
        changes = (
            self.r("changes").choice(((0,), (1,), (2,), (0, 1), (1, 0), (0, 0))) if revised else ()
        )
        self.facts_for(count, changes, positive=self.r("nonnegative").random() < 0.4)
        # Untouched, updated and irrelevant versions all occur on either side.
        focus = self.r("focus").choice((0, 1, changes[0] if revised else 0))
        rows = []
        for i in range(2):
            key = focus if revised or not i else 1 - focus
            original = bool(i) if revised else False
            pos = self.position(key, original)
            rows.append(
                self.case(
                    self.describe(key, original),
                    self.values[pos],
                    direct=pos,
                    wording="original" if original else "current",
                )
            )
        a, b = self.r("direction").sample([0, 1], 2)
        if self.r("repeat").random() < 0.09:
            b = a
        historical = self.r("version").choice((None, None, None, 0, 1)) if revised else None
        for i in range(2):
            second = i and self.r("second").getrandbits(1)
            active = contrast if second else op
            left, right = (a, b) if not i or second else (b, a)
            oldleft = left == historical
            oldright = right == historical
            if a == b and revised and i:
                oldright = not oldleft
            lhs = self.position(left, oldleft)
            rhs = self.position(right, oldright)
            subject, wording = expression(
                active,
                self.describe(left, oldleft),
                self.describe(right, oldright),
                self.r("grammar", i).randrange(5),
                self.split,
            )
            value = calculate(active, self.values[lhs], self.values[rhs])
            rows.append(
                self.case(
                    subject,
                    value,
                    tape=((active, lhs, rhs),),
                    wording=wording,
                    relation=(lhs, rhs) if active >= 5 else (),
                )
            )
        return rows

    def reduction(self):
        r = self.r("shape")
        # All lengths in every phase. Vary full versus subset reductions independently.
        writes = r.choice((1, 1, 2, 2, 3, 4, 5, 6, 7, 8)) if self.phase == 0 else r.randint(1, 8)
        count = writes + 1
        extra = r.randint(0, min(3, 10 - count))
        values = [draw(self.r("number", i)) for i in range(count + extra)]
        if self.r("repeat").random() < 0.15:
            values[-1] = values[0]
        data = [self.mention(i, x) for i, x in enumerate(values)]
        noun = self.r("list").choice(("readings", "measurements", "balances", "figures", "results"))
        self.facts.append(f"The {noun}, in order, are " + ", ".join(data) + ".")
        last = len(values) - 1
        rows = [
            self.case(
                f"the {order} individual reading", values[pos], direct=pos, wording="list-copy"
            )
            for order, pos in (("first", 0), ("last", last))
        ]
        ops = self.r("ops").sample((2, 6, 7), 2)
        for j, op in enumerate(ops):
            adjust = writes >= 2 and self.r("adjust", j).random() < 0.45
            n = count - int(adjust)
            phrase_set = {
                2: ("total", "sum", "combined value"),
                6: ("minimum", "lowest value", "smallest entry"),
                7: ("maximum", "highest value", "largest entry"),
            }
            kind = self.r("reduce-word", j).choice(phrase_set[op])
            a = list(range(n))
            tape = []
            balanced = self.r("tree", j).getrandbits(1)
            # Different trees can disagree at a checked intermediate overflow.
            # Make their order observable instead of sampling incompatible labels.
            reverse_order = self.split == "blind" or self.r("reverse", j).random() < 0.15
            if reverse_order:
                a.reverse()
            while len(a) > 1:
                if balanced:
                    new = []
                    for i in range(0, len(a) - 1, 2):
                        new.append(32 + len(tape))
                        tape.append((op, a[i], a[i + 1]))
                    if len(a) % 2:
                        new.append(a[-1])
                    a = new
                else:
                    idx = 32 + len(tape)
                    tape.append((op, a[0], a[1]))
                    a = [idx, *a[2:]]
            reference = {2: sum, 6: min, 7: max}[op](values[:n])
            which = f"the first {NWORDS[n]}" if n < len(values) else "all"
            subject = f"the {kind} of {which} {noun}"
            if self.split in HELD:
                subject = f"the {kind} across {which} {noun}"
            if n > 2:
                if balanced:
                    direction = "right" if reverse_order else "left"
                    subject += f" (combine adjacent pairs in rounds starting at the {direction})"
                elif reverse_order:
                    subject += " (work from right to left)"
                elif self.r("explicit", j).getrandbits(1):
                    subject += " (work from left to right)"
            if adjust:
                tape.append((3, a[0], n))
                subject += ", minus the reading immediately after those"
                reference -= values[n]
            rows.append(
                self.case(subject, reference, tape=tape, wording=f"list-{op}-{int(adjust)}")
            )
        return rows

    def register(self):
        self.facts_for(self.r("count").randint(3, 5), (), positive=True)
        x, y, z = [self.position(i) for i in range(3)]
        a, b, c = self.names[:3]
        u, v, w = (self.values[i] for i in (x, y, z))
        options = (
            (f"the result of loading {a}, then subtracting {b}", ((1, x, 32), (3, 32, y)), u - v),
            (f"the sum of {a} and {b}, multiplied by {c}", ((2, x, y), (4, 32, z)), (u + v) * w),
            (
                f"the cost of {a} items at {b} each, minus a discount of {c}",
                ((4, x, y), (3, 32, z)),
                u * v - w,
            ),
            (
                f"the sum of {a} and {b} plus their product",
                ((2, x, y), (4, x, y), (2, 32, 33)),
                u + v + u * v,
            ),
            (f"the smaller of {a} and {b}, doubled", ((6, x, y), (4, 32, 35)), 2 * min(u, v)),
            (
                f"the balance after doubling {a} and removing {c}",
                ((4, x, 35), (3, 32, z)),
                2 * u - w,
            ),
            (f"one more than the difference {a} minus {b}", ((3, x, y), (2, 32, 33)), u - v + 1),
            (f"the sum of {a} and {b}, squared", ((2, x, y), (4, 32, 32)), (u + v) ** 2),
            (
                f"the difference between the larger and smaller of {b} and {c}",
                ((7, y, z), (6, y, z), (3, 32, 33)),
                abs(v - w),
            ),
            (f"the result of loading {b} into the calculator", ((1, y, 32),), v),
            (
                f"the product of {b} and {c} less their sum",
                ((4, y, z), (2, y, z), (3, 32, 33)),
                v * w - v - w,
            ),
            (
                f"the result of doubling {a}, adding {b}, then adding the doubled amount again",
                ((4, x, 35), (2, 32, y), (2, 33, 32)),
                4 * u + v,
            ),
        )
        # A reference to an earlier nonfinal register must contribute, even after intervening writes.
        held = (
            (
                f"the cost of {a} batches at {b} each with {c} added for shipping",
                ((4, x, y), (2, 32, z)),
                u * v + w,
            ),
            (
                f"the result of subtracting {a} from twice the sum of {b} and {c}",
                ((2, y, z), (4, 32, 35), (3, 33, x)),
                2 * (v + w) - u,
            ),
            (
                f"the larger of {a} and {c} times the smaller, plus the smaller value",
                ((7, x, z), (6, x, z), (4, 32, 33), (2, 34, 33)),
                u * w + min(u, w),
            ),
            (
                f"the sum of {a} and {c} minus their product",
                ((2, x, z), (4, x, z), (3, 32, 33)),
                u + w - u * w,
            ),
        )
        rows = [
            self.case(f"the recorded value of {name}", number, direct=pos, wording="register-copy")
            for name, number, pos in ((a, u, x), (b, v, y))
        ]
        for subject, tape, value in self.r("program").sample(
            held if self.split in HELD else options, 2
        ):
            rows.append(self.case(subject, value, tape=tape, wording="register"))
        return rows

    def condition(self):
        time = self.family == "temporal"
        r = self.r("numeric")
        threshold = (
            r.choice((1, 10, 60, 3600, 86300, r.randrange(5, 50000)))
            if time
            else r.randrange(-500, 500)
        )
        scale = self.r("scale").choice(("elapsed", "epoch", "day")) if time else "value"
        if scale == "epoch":
            threshold += 1700000000
        if scale == "day":
            threshold = min(86200, threshold)
        switch = self.r("changed").random() < 0.32
        self.facts_for(
            self.r("distractors").choice((3, 3, 4)),
            (self.r("side").choice((0, 1)),) if switch else (),
            positive=True,
        )
        a, b, c = [self.position(i) for i in range(3)]
        left, right = self.r("branches").sample([0, 1], 2)
        predicate = self.r("predicate").choice((">=", ">", "<", "<=", "=="))
        words = {">=": "at least", ">": "above", "<": "below", "<=": "at most", "==": "equal to"}[
            predicate
        ]
        if self.split in HELD:
            words = {
                ">=": "no less than",
                ">": "greater than",
                "<": "less than",
                "<=": "no more than",
                "==": "exactly",
            }[predicate]
        # Pair the boundary with a neighboring case that switches the true branch.
        delta = self.r("offset").choice((1, 1, 1, 2, 5, 10, 60, 300))
        signed = -1 if predicate in (">=", "<", "==") else 1
        delta = min(delta, max(1, threshold)) if time and signed < 0 else delta
        if scale == "day" and signed > 0:
            delta = min(delta, 86399 - threshold)
        points = [threshold, threshold + signed * delta]
        if self.r("order").getrandbits(1):
            points.reverse()
        missing = time and self.r("missing").random() < 0.22
        unavailable = self.r("default").random() < 0.5
        if missing:
            points[self.r("missing-side").getrandbits(1)] = None
        label = dict(
            elapsed="elapsed time in seconds",
            day="UTC seconds since midnight",
            epoch="the Unix timestamp in seconds",
            value="the test reading",
        )[scale]
        op = self.r("operation").choice((2, 3, 4, 4, 6, 7))
        quantities = self.values.copy()
        subject, wording = expression(
            op, "the selected value", self.describe(2), self.r("phrase").randrange(5), self.split
        )
        if self.r("reverse-operands").random() < 0.5:
            subject, wording = expression(
                op,
                self.describe(2),
                "the selected value",
                self.r("phrase").randrange(5),
                self.split,
            )
            reverse = True
        else:
            reverse = False
        if self.split == "blind" and time and op == 4:
            subject = f"the output over {self.describe(2)} runs at the selected value per run"
            wording = "time-rate"
        rows = []
        for point in points:
            del self.values[len(quantities) :]
            del self.entities[len(quantities) :]
            intro = ""
            if time:
                taddr = len(quantities)
                source = {"elapsed": 32, "epoch": 33, "day": 34}[scale]
                if scale == "elapsed":
                    clock = replace(self.clock, elapsed=point)
                elif scale == "epoch":
                    clock = replace(self.clock, utc=point)
                else:
                    clock = replace(
                        self.clock, utc=None if point is None else 19000 * 86400 + point
                    )
            else:
                clock = self.clock
                source = len(quantities)
                intro = "The test reading is " + self.mention(50, point, money=False) + ". "
                taddr = source + 1
            cut = self.mention(51, threshold, money=False)
            condition = f"if {label} is {words} {cut}"
            yes, no = self.describe(left), self.describe(right)
            if self.r("syntax").getrandbits(1):
                intro += f"Select {yes} {condition}. Otherwise select {no}. "
            else:
                intro += f"Use {no} unless {label} is {words} {cut}, in which case use {yes}. "
            if missing:
                intro += (
                    "If the clock is missing, "
                    + ("report unknown." if unavailable else f"use {no}.")
                    + " "
                )
            if point is None and unavailable:
                rows.extend(
                    [
                        self.case(
                            goal,
                            "unknown",
                            relation=(source, taddr),
                            clock=clock,
                            preamble=intro,
                            wording="missing",
                        )
                        for goal in ("the selected value", subject)
                    ]
                )
                continue
            ok = (
                False
                if point is None
                else {
                    ">=": point >= threshold,
                    ">": point > threshold,
                    "<": point < threshold,
                    "<=": point <= threshold,
                    "==": point == threshold,
                }[predicate]
            )
            pick = self.position(left if ok else right)
            lhs, rhs = (c, pick) if reverse else (pick, c)
            rows.append(
                self.case(
                    "the selected value",
                    self.values[pick],
                    direct=pick,
                    clock=clock,
                    relation=(source, taddr),
                    wording="selection",
                    preamble=intro,
                )
            )
            rows.append(
                self.case(
                    subject,
                    calculate(op, self.values[lhs], self.values[rhs]),
                    tape=((op, lhs, rhs),),
                    clock=clock,
                    relation=(source, taddr),
                    wording=wording,
                    preamble=intro,
                )
            )
        return rows

    def commerce(self):
        """A concrete inventory or rate problem, with two retrieval controls."""
        item = self.r("item").choice(
            ("boxes", "bottles", "parts", "books", "buttons", "seats", "plates")
        )
        r = self.r("inventory")
        unit = r.randint(2, 250)
        quantity = r.randint(2, 300)
        sold = r.randint(1, quantity)
        other = r.randint(1, 90)
        a, b = self.r("people").sample(("We", "The shop", "The team", "The depot"), 2)
        style = self.r("receipt").randrange(5)
        if self.split in HELD:
            item = self.r("unit").choice(
                ("tickets", "vouchers", "samples", "bookshelves", "crates")
            )
        if style == 0:
            x, y, z = (
                self.mention(i, v, money=False) for i, v in enumerate((quantity, sold, other))
            )
            self.facts.extend(
                (
                    f"{a} had {x} {item}.",
                    f"A customer bought {y} of them.",
                    f"Later, a truck delivered {z} more {item}.",
                )
            )
            choices = (
                ("the number in stock just after the sale", ((3, 0, 1),), quantity - sold),
                (
                    "the amount on hand after both changes",
                    ((3, 0, 1), (2, 32, 2)),
                    quantity - sold + other,
                ),
            )
            direct = ("the starting stock", "the number sold")
            reverse = (0, 1)
        elif style == 1:
            x, y, z = (
                self.mention(i, v, money=False) for i, v in enumerate((quantity, unit, sold))
            )
            self.facts.extend(
                (
                    f"{a} packed {x} cases with {y} {item} per case.",
                    f"{b} picked up {z} full cases.",
                )
            )
            choices = (
                (f"the full number of {item} packed", ((4, 0, 1),), quantity * unit),
                (f"the number of {item} picked up", ((4, 2, 1),), sold * unit),
            )
            direct = ("the number of cases packed", "the quantity per case")
            reverse = (0, 1)
        elif style == 3:
            correction = self.r("amendment").randint(1, 40)
            original = quantity + correction
            x = self.mention(0, original, money=False)
            y = self.mention(0, quantity, money=False)
            z = self.mention(1, sold, money=False)
            self.changed = True
            source = self.r("edit").choice(
                (
                    f"{a} reported {x} {item}, revised to {y}.",
                    f"The count of {item} changed from {x} to {y}.",
                    f"The shipment contained {x} {item}. The corrected count is {y}.",
                )
            )
            if self.split in HELD:
                source = f"An audit replaced the initial tally of {x} {item} with {y}."
            self.facts.extend((source, f"The shop sold {z} {item}."))
            direct = ("the first reported count", "the corrected count before the sale")
            reverse = (0, 1)
            choices = (
                ("the quantity remaining after the sale", ((3, 1, 2),), quantity - sold),
                ("the amount by which the original tally was too high", ((3, 0, 1),), correction),
            )
        elif style == 4:
            x = self.mention(0, quantity, money=False)
            y = self.mention(1, sold, money=False)
            self.facts.append(f"{a} had {x} {item} and sold {y}.")
            direct = ("the starting quantity", "the number that sold")
            reverse = (0, 1)
            choices = (
                ("what’s left", ((3, 0, 1),), quantity - sold),
                (
                    "the stock if the same number had been received instead",
                    ((2, 0, 1),),
                    quantity + sold,
                ),
            )
            if self.split in HELD:
                choices = (
                    ("the unsold stock", ((3, 0, 1),), quantity - sold),
                    (
                        "the total if the sale had been a delivery instead",
                        ((2, 0, 1),),
                        quantity + sold,
                    ),
                )
        else:
            total = unit * quantity
            a1 = self.mention(0, total, money=True)
            a2 = self.mention(1, unit, money=True)
            a3 = self.mention(2, other, money=True)
            self.facts.extend(
                (
                    f"The account held {a1}.",
                    f"A payment of {a2} went out.",
                    f"The customer then deposited {a3}.",
                )
            )
            choices = (
                ("the balance after the debit but before the deposit", ((3, 0, 1),), total - unit),
                ("the closing balance", ((3, 0, 1), (2, 32, 2)), total - unit + other),
            )
            direct = ("the opening balance", "the amount paid out")
            reverse = (0, 1)
        rows = [
            self.case(label, self.values[i], direct=i, wording="receipt-copy")
            for label, i in zip(direct, reverse, strict=True)
        ]
        for label, tape, value in choices:
            rows.append(self.case(label, value, tape=tape, wording="transaction"))
        return rows

    def reading(self):
        self.facts.append(f"This reply is for {self.names[0]}.")
        goals = ("the supplied result", "the returned number", "the value sent by the calculator")
        if self.split in HELD:
            goals = ("the integer received from the tool",) * 3
        rows = []
        for j, goal in enumerate(goals):
            value = draw(self.r("returned", j), reading=True)
            rows.append(
                self.case(goal, value, tape=((1, 0, 32),), supplied=(value,), wording="given")
            )
        rows.append(
            self.case("the missing figure, or say unknown if absent", "unknown", wording="absent")
        )
        return rows

    def render(self):
        fn = dict(
            operations=self.record,
            revision=self.record,
            reading=self.reading,
            commerce=self.commerce,
            reduction=self.reduction,
            register=self.register,
            temporal=self.condition,
            comparison=self.condition,
        )[self.family]
        rows = fn()
        if len(rows) != 4:
            raise ValueError("broken linked world")
        self.r("presentation-order").shuffle(rows)
        return tuple(rows)


def draw_world(split, root, family, phase=0, trial=0, *, long=0):
    if split not in NAMES or family not in FAMILIES or phase not in range(5):
        raise ValueError("unknown world specification")
    return World(split, (root, trial), family, phase, long).render()
