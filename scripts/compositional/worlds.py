"""Linked training situations. Only ordinary text and the native clock enter the model."""

from dataclasses import dataclass
from itertools import product
from operator import add, sub, mul

from cahokia.iii.batch import RejectGroup
from cahokia.iii.config import fingerprint
from cahokia.iii.events import Event
from cahokia.iii.execution import Clock, strict_literals
from cahokia.iii.schedule import balanced, rng
from scripts.confluence_next import identifiers
from scripts.deliberation.scenarios import offsets
from scripts.iii_binding_coverage import KEYWORD
from .policy import VERSION

DIRECTIVES = ("Give", "Give only", "Return", "Find", "Report", "What is", "Tell me", "Return only")
CUES = ("sum", "plus", "minus", "times", "add", "subtract")
NEUTRAL = ("review", "keep", "file", "record", "copy", "draft")
OPERATIONS = {2: add, 3: sub, 4: mul, 5: lambda a, b: int(a > b) - int(a < b), 6: min, 7: max}
FRAMES = ("", "Inventory. ", "Ledger. ", "Daily report. ", "Readings. ", "Field notes. ")
WIDEN_AFTER = 12
SCALES = ((6, 55), (60, 950), (1800, 8000), (30000, 76000))


@dataclass(frozen=True)
class Item:
    event: Event
    factors: dict


def request(verb, task):
    return f"{verb} {task}" + ("?" if verb == "What is" else ".")


def expression(op, x, y, style):
    forms = {
        2: (
            f"{x} plus {y}",
            f"the total of {x} and {y}",
            f"{x} increased by {y}",
            f"{y} added to {x}",
            f"the combined value of {x} and {y}",
            f"the sum of {x} and {y}",
        ),
        3: (
            f"{x} minus {y}",
            f"{x} decreased by {y}",
            f"{x} less {y}",
            f"{y} subtracted from {x}",
            f"the balance after deducting {y} from {x}",
            f"the difference of {x} and {y} in that order",
        ),
        4: (
            f"{x} times {y}",
            f"the product of {x} and {y}",
            f"{x} multiplied by {y}",
            f"the result of multiplying {y} by {x}",
            f"the total for {x} items at {y} per item",
            f"{x} times {y}",
        ),
        5: (
            f"the sign of {x} minus {y}",
            f"the comparison sign for {x} versus {y}",
            f"the sign of the difference of {x} and {y}, in that order",
        ),
        6: (
            f"the minimum of {x} and {y}",
            f"the smaller of {x} and {y}",
            f"the lower of {y} and {x}",
        ),
        7: (
            f"the maximum of {x} and {y}",
            f"the larger of {x} and {y}",
            f"the higher of {y} and {x}",
        ),
    }
    return forms[op][style % len(forms[op])]


def facts(keys, values, order):
    return "; ".join(f"{keys[j]}={values[j]}" for j in order)


def fold(op, n, paired=False):
    """Deterministic left fold or adjacent subtrees, reading only completed writes."""
    if not 2 <= n <= 9 or op not in (2, 6, 7):
        raise ValueError("invalid reduction")
    work = list(range(n))
    program = []
    while len(work) > 1:
        a, b = work[:2]
        work = work[2:]
        result = 32 + len(program)
        program.append((op, a, b))
        work.insert(len(work) if paired else 0, result)
    return tuple(program)


class World:
    """An independent key for each design axis. Rejection changes instantiation only."""

    def __init__(self, family, index, retry):
        self.family = family
        self.index = index
        self.retry = retry
        self.items = []
        self.vocabulary = self.pick("lexicon", tuple(identifiers.SETS))
        self.keys = self.draw("names").sample(identifiers.SETS[self.vocabulary], 4)
        self.verb = self.pick("directive", DIRECTIVES)
        self.frame = self.pick("setting", FRAMES)
        self.availability = self.pick("availability", range(4))
        self.utc = self.draw("utc").randrange(1700000000, 1900000000)
        self.elapsed = self.draw("age").randrange(85001)
        self.tick = self.draw("unused event").randrange(65536)
        self.clock = self.reading(self.availability)
        self.before = self.bit("note position")
        self.note = self.pick("label probability", range(10)) < 3
        self.cue = self.pick("inactive word", CUES)
        self.neutral = self.pick("neutral word", NEUTRAL)

    def draw(self, key):
        return rng(VERSION, self.family, key, self.index, self.retry)

    def pick(self, key, choices):
        return balanced(choices, self.index, VERSION, self.family, key)

    def bit(self, key):
        return self.pick(key, (0, 1))

    def reading(self, which):
        return Clock(
            self.utc if which & 2 else None, self.elapsed if which & 1 else None, self.tick
        )

    def values(self, n):
        maximum = self.pick("number range", (19, 59, 83, 167, 390, 1220))
        # Historical equal-operand exclusions can exhaust a whole narrow range.
        # Keep the assigned task fixed and replenish all its values together.
        if self.retry >= WIDEN_AFTER and maximum <= 83:
            maximum = self.draw("expanded support").choice((167, 390, 1220))
        # Include both signs without correlating a sign or range with an address.
        values = self.draw("magnitudes").sample(range(2, maximum + 1), n)
        polarity = self.draw("signs")
        return [v * polarity.choice((-1, 1)) for v in values]

    def timing(self):
        scale = self.pick("seconds range", range(4))
        lo, hi = SCALES[scale]
        t = self.draw("boundary").randint(lo, hi)
        distance = self.draw("distance").randint(2, min(t - 1, 19))
        return scale, t, distance

    def prefix(self, body, *, word=None, frame=None):
        label = word if word is not None else (self.cue if self.note else "")
        note = f"Ignore the label '{label}'. " if label else ""
        info = (self.frame if frame is None else frame) + body + ". "
        return note + info if self.before else info + note

    def emit(self, member, text, value, inputs, program=(), *, clock=None, supplied=(), **tags):
        if strict_literals(text) != tuple(inputs):
            raise ValueError(f"unexpected literal order in {self.family} {member}")
        root = fingerprint([VERSION, self.family, self.index, self.retry, len(self.items) // 4])
        event = Event(
            root,
            self.family,
            str(member),
            text,
            clock if clock is not None else self.clock,
            str(value),
            tuple(program),
            tuple(supplied),
        )
        self.items.append(
            Item(
                event,
                dict(
                    world=self.index,
                    verb=self.verb,
                    setting=self.frame.strip(),
                    lexicon=self.vocabulary,
                    availability=event.clock.availability,
                    **tags,
                ),
            )
        )


def revision(w, keys, values, order, changed):
    """Reconstruct original and current positions from the actual ordered assignments."""
    ix = order.index(changed)
    position = w.pick("revision position", ("early", "middle", "last", "last"))
    at = {"early": ix + 1, "middle": max(ix + 1, len(order) - 1), "last": len(order)}[position]
    key = keys[changed]
    update = w.pick(
        "correction",
        (
            "now {k}={v}",
            "{k} is now {v}",
            "Set {k}={v}",
            "Correction: {k}={v}",
            "Update {k} to {v}",
        ),
    )
    clauses = [(keys[k], values[k], f"{keys[k]}={values[k]}") for k in order]
    clauses.insert(at, (key, values[-1], update.format(k=key, v=values[-1])))
    display = "; ".join(t for k, v, t in clauses)
    first, last = {}, {}
    for i, (name, _, _) in enumerate(clauses):
        first.setdefault(name, i)
        last[name] = i
    if first[key] == last[key] or set(first) != set(last):
        raise ArithmeticError("missing or unordered change")
    return display, tuple(v for _, v, _ in clauses), first, last, at, update


def records(w):
    values = w.values(5)
    identity = w.pick("state identity", ("distinct",) * 10 + ("equal", "repeat"))
    if identity == "equal":
        values[1] = values[0]
    a, b, _, _, replacement = values
    # Avoid accidental agreement with a stale calculation or with the wrong sign.
    for op in (add, sub):
        if op(a, b) in {op(replacement, b), op(a, replacement)}:
            raise RejectGroup("stale agreement")
    n = w.pick("entities", (2, 2, 3, 3, 4))
    who = w.pick("read role", (0, 1))
    reverse = w.bit("semantic direction")
    left, right = (reverse, 1 - reverse)
    style = w.pick("operation grammar", (0, 0, 0, 1, 2, 3, 4, 5))
    wording = w.pick("when", ("latest", "current", "current"))
    historic = w.pick("computation era", range(8)) == 0
    rename = w.pick("alias", range(4)) == 0
    alt = w.draw("alternative names").sample(
        [s for s in identifiers.SYLLABLES if s not in w.keys], 4
    )
    variant = w.pick("paired task", ("sum", "sum", "sum", "sum", "reverse", "product"))
    for changed, flip in product(range(3), range(2)):
        count = max(n, changed + 1)
        keys = alt if rename and flip else w.keys
        order = w.draw("fact positions").sample(range(count), count)
        if flip:
            order = [1 - j if j < 2 else j for j in order]
        display, xs, first, last, at, correction = revision(w, keys, values, order, changed)
        prefix = w.prefix(display)
        now = values[:count]
        now[changed] = replacement
        if [xs[last[keys[i]]] for i in range(count)] != now or [
            xs[first[keys[i]]] for i in range(count)
        ] != values[:count]:
            raise ArithmeticError("display does not preserve entity versions")
        meta = dict(
            change=(left, right, 2).index(changed),
            display=flip,
            revision=at,
            form=correction,
            entities=count,
            renamed=int(rename and flip),
            identity=identity,
            order=order.index(left) < order.index(right),
        )
        key = keys[who]
        for label, table in (("original", values), (wording, now)):
            w.emit(
                f"{changed}.{flip}.{label}",
                prefix
                + request(
                    w.verb,
                    f"the {label} value of {key}"
                    if w.bit("lookup construction")
                    else f"{label} {key}",
                ),
                table[who],
                xs,
                asked=who,
                wanted=(key,),
                era="original" if label == "original" else "current",
                changed=who == changed,
                **meta,
            )
        # One ordered contrast is always present. The other changes operation or direction.
        for k, (op, x, y) in enumerate(
            (
                (3, left, right),
                (3, right, left)
                if variant == "reverse"
                else (4 if variant == "product" else 2, left, right),
            )
        ):
            if k and identity == "repeat":
                op, y = 2, x
            era = "original" if historic else "current"
            table = values if historic else now
            address = first if historic else last
            u, v = keys[x], keys[y]
            task = expression(op, u, v, 1 if op == 4 and style == 4 and table[x] < 0 else style)
            if op == 2 and x != y and count == 2 and w.bit("unnamed sum"):
                x, y = order
                u, v = keys[x], keys[y]
                ask = f"the {era} sum"
            elif style == 0 and w.bit("prefix scope"):
                ask = f"{era} {task}"
            else:
                ask = f"{task} using {era} values"
            tape = ((op, address[u], address[v]),)
            w.emit(
                f"{changed}.{flip}.op{k}",
                prefix + request(w.verb, ask),
                OPERATIONS[op](table[x], table[y]),
                xs,
                tape,
                era=era,
                style=style,
                wanted=(u, v),
                newest=at in tape[0][1:],
                role=(x, y, 2).index(changed)
                if x != y
                else ("both" if x == changed else "neither"),
                **meta,
            )


def routing(w):
    """Exactly two routes crossed with two inactive labels on the same situation."""
    op = w.pick("operation", (2, 3, 4, 6, 7, 2, 3, 4))
    n = w.pick("record count", (2, 3, 4))
    values = w.values(n)
    order = w.draw("display").sample(range(n), n)
    left, right = w.draw("ordered roles").sample(range(n), 2)
    who = w.draw("query").choice((left, right))
    answer = OPERATIONS[op](values[left], values[right])
    if answer == values[who]:
        raise RejectGroup("undiscriminating route")
    a, b = w.keys[left], w.keys[right]
    style = w.pick("semantic wording", (1, 2, 3, 4))
    if op == 4 and style == 4 and values[left] < 0:
        style = 1
    task = expression(op, a, b, style)
    if KEYWORD.search(task.lower()):
        raise ValueError("operative words leak the inactive contrast")
    shell = w.pick("common wording", ("simple", "value", "pair", "pair"))
    direct = w.keys[who]
    lead = ""
    if shell == "pair":
        lead = f"For the pair ({a}, {b}), "
        direct = "the first value" if who == left else "the second value"
        task = {
            2: "their combined value",
            3: "the first value less the second",
            4: "their product",
            6: "the smaller value",
            7: "the larger value",
        }[op]
    elif shell == "value":
        task = "the value of " + task
        direct = "the value of " + direct
    display = facts(w.keys, values, order)
    tape = ((op, order.index(left), order.index(right)),)
    for call, cue in product(range(2), repeat=2):
        prefix = w.prefix(display, word=(w.neutral, w.cue)[cue])
        text = prefix + lead + request(w.verb.lower() if lead else w.verb, task if call else direct)
        if int(bool(KEYWORD.search(text.lower()))) != cue:
            raise ValueError("mislabeled inactive cue")
        w.emit(
            f"{call}.{cue}",
            text,
            answer if call else values[who],
            [values[k] for k in order],
            tape if call else (),
            cue=cue,
            shell=shell,
            position=w.before,
            operation=op,
            style=style,
            entities=n,
        )


def condition(w):
    """Signed complements cross the flag, both predicates and both branch orders."""
    x, y, flag = w.keys[:3]
    a, b = w.values(2)
    magnitude = w.pick("range", (9, 90, 900, 9000))
    sign = w.pick("sign", (-1, 1))
    t = sign * w.draw("threshold").randint(1, magnitude)
    distance = w.draw("offset").randint(2, 19)
    flipped = w.bit("facts")
    keys = [x, y]
    order = [flipped, 1 - flipped]
    body = facts(keys, [a, b], order)
    end = w.bit("flag after condition")
    pair = w.bit("equality")
    for i, delta in enumerate(offsets(distance)):
        v = t + delta
        for high, swap in product(range(2), repeat=2):
            test = (("below", "at least"), ("at most", "above"))[pair][high]
            true = (v < t, v >= t, v <= t, v > t)[2 * pair + high]
            first, second = (y, x) if swap else (x, y)
            ask = f"If {flag} is {test} {t}, use {first}, otherwise use {second}."
            if end:
                text = (
                    w.prefix(body) + ask + f" {flag}={v}. " + request(w.verb, "the selected value")
                )
                xs = [(a, b)[k] for k in order] + [t, v]
            else:
                text = (
                    w.prefix(body + f"; {flag}={v}")
                    + ask
                    + " "
                    + request(w.verb, "the selected value")
                )
                xs = [(a, b)[k] for k in order] + [v, t]
            chosen = first if true else second
            w.emit(
                f"{i}.{high}.{swap}",
                text,
                {x: a, y: b}[chosen],
                xs,
                offset=i,
                branch=swap,
                above=high,
                equality=pair,
                flag=v,
                bound=t,
                answers=(a, b),
                predicate=test,
            )


def time_questions(w):
    scale, bound, distance = w.timing()
    inclusive = w.bit("inclusivity")
    reverse = w.bit("branch order")
    branch = ("yes", "no") if not reverse else ("no", "yes")
    for i, delta in enumerate((*offsets(distance), None)):
        age = None if delta is None else bound + delta
        for high, utc in product(range(2), repeat=2):
            test = (("below", "at least"), ("at most", "above"))[inclusive][high]
            prompt = (
                f"If elapsed seconds are {test} {bound}, reply {branch[0]}, otherwise {branch[1]}. "
                "Reply unknown when elapsed time is missing."
            )
            if w.bit("decision style"):
                prompt = (
                    f"What is the decision? Use {branch[0]} if elapsed seconds are {test} {bound}, "
                    f"{branch[1]} otherwise, unknown if elapsed time is missing."
                )
            if age is None:
                answer = "unknown"
            else:
                truth = (age < bound, age >= bound, age <= bound, age > bound)[2 * inclusive + high]
                answer = branch[0 if truth else 1]
            w.emit(
                f"elapsed.{i}.{high}.{utc}",
                prompt,
                answer,
                [bound],
                clock=Clock(w.utc if utc else None, age, w.tick),
                scale=scale,
                offset=i,
                above=high,
                branch=reverse,
                predicate=test,
                bound=bound,
                answers=branch,
            )
    task = w.pick("control", ("utc", "elapsed", "noon", "irrelevant"))
    for a, b in product(range(2), repeat=2):
        if task == "noon":
            utc = w.utc - w.utc % 86400 + w.utc % 43200 + a * 43200
            clock = Clock(utc, w.elapsed if b else None, w.tick)
            prompt = "Is it before noon UTC? Reply yes or no."
            value = ("yes", "no")[a]
            xs = []
        else:
            clock = w.reading(2 * a + b)
            if task == "irrelevant":
                value = w.values(2)[0]
                prompt = f"Meter reading: {value}. " + request(w.verb, "the reading")
                xs = [value]
            else:
                prompt = (
                    f"Is {'UTC' if task == 'utc' else 'elapsed time'} available? Reply yes or no."
                )
                value = ("no", "yes")[a if task == "utc" else b]
                xs = []
        w.emit(f"{task}.{a}.{b}", prompt, value, xs, clock=clock, control=task)


def integrated(w):
    """Each world holds the rate table fixed while the requested downstream work changes."""
    scale, t, d = w.timing()
    a, b, c, new = w.draw("prices").sample(range(2, 329), 4)
    names = w.keys[:2]
    primary = w.bit("revision side")
    order = (0, 1) if w.bit("display") else (1, 0)
    body = facts(names, (a, b), order)
    price = [a, b]
    slots = [order.index(i) for i in range(2)]
    xs = [price[k] for k in order]
    revise = w.pick("revision", ("rate", "rate", "units", "none"))
    if revise == "rate":
        price[primary] = new
        slots[primary] = len(xs)
        body += f"; now {names[primary]}={new}"
        xs.append(new)
    if revise == "units":
        body += f"; quantity={c}; now quantity={new}"
        xs.extend((c, new))
        c = new
    else:
        body += f"; quantity={c}"
        xs.append(c)
    quantity = len(xs) - 1
    # All four tasks on a shared prompt. Both nearby and wider offsets occur,
    # plus full five-offset contrasts in the standalone time family.
    hi = w.bit("predicate")
    inclusive = w.bit("inclusive")
    test = (("below", "at least"), ("at most", "above"))[inclusive][hi]
    branch = w.bit("branch order")
    first, second = names[branch], names[1 - branch]
    prefix = f"{w.frame}{body}. Pick {first} if age in seconds is {test} {t}, else {second}. "
    texts = {
        0: "the selected value",
        2: "the quantity plus the selected value",
        3: "the quantity minus the selected value",
        4: "the cost at the chosen rate per unit",
    }
    if w.bit("task wording"):
        texts.update(
            {
                2: "the combined quantity and chosen value",
                3: "the chosen value subtracted from quantity",
                4: "the selected rate times the quantity",
            }
        )
    utc = w.utc if w.bit("utc presence") else None
    radius = w.pick("offset size", (1, 1, d))
    for k, delta in enumerate((-radius, 0, radius, None)):
        age = None if delta is None else t + delta
        clock = Clock(utc, age, w.tick)
        for op in (0, 2, 3, 4):
            text = prefix + request(w.verb, texts[op]) + " Missing age means unknown."
            program = ()
            if age is None:
                chosen = None
                result = "unknown"
            else:
                truth = (age < t, age >= t, age <= t, age > t)[2 * inclusive + hi]
                chosen = branch if truth else 1 - branch
                result = price[chosen]
                if op:
                    result = OPERATIONS[op](c, result)
                    operands = (slots[chosen], quantity) if op == 4 else (quantity, slots[chosen])
                    program = ((op, *operands),)
            w.emit(
                f"{k}.{op}",
                text,
                result,
                [*xs, t],
                program,
                clock=clock,
                operation=op,
                scale=scale,
                offset=k,
                radius=radius,
                above=hi,
                branch=branch,
                predicate=test,
                bound=t,
                prices=price,
                chosen=chosen,
                slots=slots,
                quantity=quantity,
                revised=revise,
            )


def reductions(w):
    # Eight items plus an independent adjustment fill all eight slots. Nine items
    # exercise full-width plain min, max and sum, with an explicit final deduction.
    n = w.pick("length", tuple(range(2, 10)))
    # At large arities a dense held-edge partition could otherwise select only
    # a tiny subset of the requested signs or lengths after rejection.
    mag = w.draw("list magnitude").sample(range(84, 1900), n)
    signs = w.draw("list sign")
    values = [v * signs.choice((-1, 1)) for v in mag]
    if min(values) >= 0 or max(values) <= 0:
        raise RejectGroup("one sign")
    amount = w.draw("adjustment").randint(2, 799)
    if sum(values) in values or sum(values) == 0 or amount in values:
        raise RejectGroup("coincidence")
    style = w.bit("variant")
    tree = w.pick("shape", ("fold", "fold", "fold", "paired"))
    for flip in range(2):
        xs = values[::-1] if flip else values
        body = "Entries: " + "; ".join(map(str, xs))
        prefix = w.prefix(body)
        for op, fn, task in (
            (2, sum, ("sum", "combined total")),
            (6, min, ("minimum", "smallest value")),
            (7, max, ("maximum", "largest value")),
        ):
            paired = tree == "paired" and op in (6, 7)
            text = prefix + request(w.verb, "the " + task[style])
            w.emit(
                f"{flip}.{op}",
                text,
                fn(xs),
                xs,
                fold(op, n, paired),
                size=n,
                style=style,
                order=flip,
                operation=op,
                structure="paired" if paired else "fold",
            )
        if n <= 4 and w.bit("span"):
            # Two complete subtrees followed by subtraction. Min and max may
            # share literals, but each register read addresses a real prior write.
            minimum = fold(6, n)
            maximum = tuple((op, a + n - 1 if a >= 32 else a, b) for op, a, b in fold(7, n))
            program = minimum + maximum + ((3, 32 + 2 * n - 3, 32 + n - 2),)
            w.emit(
                f"{flip}.span",
                prefix + request(w.verb, "the maximum minus the minimum"),
                max(xs) - min(xs),
                xs,
                program,
                size=n,
                style=style,
                order=flip,
                operation=3,
                structure="span",
            )
            continue
        if n < 9:
            ask = (
                f"the sum after subtracting {amount}"
                if style
                else f"the total of the entries reduced by {amount}"
            )
            active = xs + [amount]
        else:
            ask = "the total of all preceding entries minus the final entry"
            active = xs
        head = len(active) - 1
        tape = fold(2, head) + ((3, 30 + head, head),)
        w.emit(
            f"{flip}.adjust",
            prefix + request(w.verb, ask),
            sum(active[:-1]) - active[-1],
            active,
            tape,
            size=n,
            style=style,
            order=flip,
            operation=3,
            structure="adjusted",
        )
