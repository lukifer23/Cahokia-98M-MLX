"""Validated semantic worlds. Only the renderer sees ground truth, never model code."""

from itertools import product

from cahokia.iii.batch import RejectGroup
from cahokia.iii.config import fingerprint
from cahokia.iii.events import Event, reference, statement
from cahokia.iii.execution import Clock, strict_literals
from cahokia.iii.schedule import rng
from scripts.confluence_next import identifiers, visible
from scripts.retention.curriculum import facts
from .spec import VERSION, SEED


def chain(op, n):
    """A left fold. Each additional instruction reads the preceding result."""
    if op not in (2, 6, 7) or n not in (3, 4, 6, 8):
        raise ValueError("unregistered reduction")
    return ((op, 0, 1),) + tuple((op, 30 + i, i) for i in range(2, n))


def offsets(d):
    if not 2 <= d <= 19:
        raise ValueError("invalid threshold distance")
    return -d, -1, 0, 1, d


def duration(r, i):
    low, high = ((5, 52), (60, 950), (1800, 8000), (30000, 76000))[i % 4]
    threshold = r.randint(low, high)
    return threshold, r.randint(2, min(threshold - 1, 19))


def distinct(xs):
    """Avoid a correct answer from a coincidentally unchanged or sign-reversed value."""
    if not all(xs) or len({abs(x) for x in xs}) != len(xs):
        raise RejectGroup("indistinct")
    a, b, _, v = xs
    for op in (2, 3):
        answers = {reference(op, x, y) for x, y in ((a, b), (v, b), (a, v))}
        if len(answers) != 3 or 0 in answers or answers.intersection(xs):
            raise RejectGroup("ambiguous")


def state(w, keys, values, emit):
    a, b, _ = keys
    change = values[3]
    distinct(values)
    label = ("Inventory", "Distance log", "Order", "Supply counts", "Balances", "Schedule")[w % 6]
    for j, (changed, flip) in enumerate(product(range(3), range(2))):
        order = [flip, 1 - flip]
        if w % 4 != 0 or changed == 2:
            order.insert((w // 4) % 3, 2)
        name = keys[changed]
        head = facts(keys, values, order)
        update = (
            f"Set {name}={change}",
            f"{name} is now {change}",
            f"now {name}={change}",
            f"Correction for {name}: {change}",
        )[w % 4]
        prefix = f"{head}. {update}. " if w % 3 else f"{label}: {head}. {update}. "
        prompt = prefix + ("Find ", "Give ", "Report ", "What is ")[w % 4]
        if strict_literals(prefix) != tuple(values[x] for x in order) + (change,):
            raise ValueError("revision does not bind the rendered facts")
        live, address = list(values[:3]), {x: order.index(x) for x in order}
        live[changed], address[changed] = change, len(order)
        query = (w // 5 + w // 11) % 2
        for when, who, source in (("original", query, values), ("current", 1 - query, live)):
            yield emit(f"{j}.{when}", f"{prompt}{when} {keys[who]}.", source[who])
        for op in (2, 3):
            if len(order) == 2 and op == 2:
                task = "their current sum"
            elif w % 5 == 2:
                task = (
                    f"the combined current quantity for {a} and {b}"
                    if op == 2
                    else f"the remainder after taking current {b} from current {a}"
                )
            elif w % 5 == 3:
                task = f"{statement(op, a, b)} using current values"
            else:
                task = f"current {statement(op, a, b)}"
            yield emit(
                f"{j}.{op}",
                prompt + task + ".",
                reference(op, *live[:2]),
                ((op, address[0], address[1]),),
            )


def threshold(w, r, keys, values, emit):
    a, b, flag = keys
    threshold = r.randrange((1, 10, 100, 1000)[w % 4] * 8) * (1 if (w // 4) % 2 else -1)
    base = facts(keys, values, (w % 2, 1 - w % 2))
    for k, delta in enumerate(offsets(r.randint(2, 19))):
        for high, swap in product(range(2), repeat=2):
            first, second = (b, a) if swap else (a, b)
            cond = ("below", "at least")[high]
            text = f"{base}; {flag}={threshold + delta}. "
            if w % 3:
                text += f"If {flag} is {cond} {threshold}, give {first}; otherwise give {second}."
            else:
                text += f"Report {first} when {flag} is {cond} {threshold}, else {second}."
            which = swap if (delta >= 0) == high else 1 - swap
            yield emit(f"{k}.{high}.{swap}", text, values[which])


def timing(w, r, clock, emit):
    threshold, d = duration(r, w)
    utc = r.randrange(1700000000, 1900000000)
    for i, delta in enumerate((*offsets(d), None)):
        for high, present in product(range(2), repeat=2):
            age = None if delta is None else threshold + delta
            cond = ("below", "at least")[high]
            answer = "unknown" if age is None else ("yes" if (age >= threshold) == high else "no")
            tail = ("unknown if missing", "unknown without a clock", "unknown if absent")[w % 3]
            text = (
                f"Give yes if elapsed seconds are {cond} {threshold}, no otherwise; {tail}."
                if w % 2
                else f"Are elapsed seconds {cond} {threshold}? Report yes or no; {tail}."
            )
            yield emit(
                f"{i}.{high}.{present}",
                text,
                answer,
                c=Clock(utc if present else None, age, clock.event),
            )

    # These four share the elapsed-time world. UTC itself is now the cue, and
    # crossing the elapsed channel prevents it from standing in for UTC.
    day = utc - utc % 86400
    first_half = r.randrange(43200)
    for present, extra in product(range(2), repeat=2):
        if w % 2:
            time = None if not present else utc
            request = "Is a UTC reading available? Give yes or no."
            label = "yes" if present else "no"
        else:
            time = day + first_half + 43200 * present
            request = "Is it before noon UTC? Give yes or no."
            label = "no" if present else "yes"
        yield emit(
            f"utc.{present}.{extra}",
            request,
            label,
            c=Clock(time, threshold if extra else None, clock.event),
        )


def routing(w, keys, values, emit):
    a, b, _ = keys
    op = (2, 3, 4, 6, 7, 2)[w % 6]
    reduction = w % 6 >= 3
    n = 3 if reduction else 2
    order = [w // 6 % 2, 1 - w // 6 % 2] + ([2] if reduction else [])
    head = facts(keys, values, order)
    task = (
        f"the total of {a} and {b}",
        f"{a} less {b}",
        f"the product of {a} and {b}",
        "the smallest entry",
        "the largest entry",
        "the total of all entries",
    )[w % 6]
    answer = reference(op, *values[:2])
    if reduction:
        answer = reference(op, answer, values[2])
    which = (w // 12) % n
    if answer == values[which] and op not in (6, 7):
        raise RejectGroup("unrevealing")
    tape = chain(op, n) if reduction else ((op, order.index(0), order.index(1)),)
    for call, cue in product(range(2), repeat=2):
        word = (
            ("plus", "minus", "sum", "times", "add", "subtract")[w // 3 % 6]
            if cue
            else ("review", "hold", "copy", "value")[w % 4]
        )
        note = f"Ignore the old note '{word}'. "
        request = f"Give {task if call else 'only ' + keys[which]}."
        text = note + head + ". " + request if w % 2 else head + ". " + note + request
        yield emit(f"{call}.{cue}", text, answer if call else values[which], tape if call else ())


def reductions(w, r, n, emit):
    xs = r.sample(range(-980, 981), n)
    if min(xs) >= 0 or max(xs) <= 0:
        raise RejectGroup("one sign")
    fee = r.randint(1, 900)
    label = ("Deliveries", "Resources", "Distances", "Account changes")[w % 4]
    for reverse in range(2):
        order = xs[::-1] if reverse else xs
        head = label + ": " + "; ".join(map(str, order)) + ". "
        for op, task, fn in ((6, "minimum", min), (7, "maximum", max), (2, "sum", sum)):
            prompt = (
                f"Give the {task}."
                if w % 2
                else "Report the "
                + {6: "smallest value", 7: "largest value", 2: "combined total"}[op]
                + "."
            )
            yield emit(f"{reverse}.{op}", head + prompt, fn(order), chain(op, n))
        if n < 8:
            text = head + f"Find their total, then subtract {fee}."
            score, tape = sum(order) - fee, chain(2, n) + ((3, 30 + n, n),)
        else:
            # Teacher fields require an explicit halt. Seven writes are the upper limit.
            text = head + "From the total of all but the last, subtract the last."
            score = sum(order[:-1]) - order[-1]
            tape = chain(2, n)[:-1] + ((3, 29 + n, n - 1),)
        yield emit(f"{reverse}.adjust", text, score, tape)


def integrated(w, r, clock, values, emit):
    threshold, d = duration(r, w)
    a, b, c, v = values
    situation, first, second, item = (
        ("Shipping fees", "regular", "express", "price"),
        ("Parking fees", "standard", "discounted", "toll"),
        ("Delivery log", "small", "large", "inventory"),
        ("Sales bonuses", "low", "high", "salary"),
        ("Journey distances", "short", "long", "base"),
    )[w % 5]
    for high, predicate in enumerate(("below", "at least")):
        head = f"{situation}: {first}={a}; {second}={b}. {item.capitalize()}={c}. "
        text = (
            head
            + (
                f"If elapsed seconds are {predicate} {threshold}, use {second}, else {first}. "
                f"Give {item} plus the chosen amount; unknown if time is absent.",
                f"Add {second} to {item} when elapsed seconds are {predicate} {threshold}. "
                f"Otherwise add {first}. Reply unknown without the time.",
                f"Give {item} plus {second} if elapsed seconds are {predicate} {threshold}, "
                f"or {item} plus {first} otherwise. Use unknown for missing time.",
            )[w % 3]
        )
        for j, delta in enumerate((*offsets(d), None)):
            t = None if delta is None else threshold + delta
            index = int(t is not None and (t >= threshold) == high)
            cost = c + values[index] if t is not None else "unknown"
            tape = ((2, 2, index),) if t is not None else ()
            yield emit(f"{high}.{j}", text, cost, tape, c=Clock(clock.utc, t, clock.event))
    yield emit(
        "receive",
        f"Stock={a}; delivery={b}; cancellations={c}. Give stock plus delivery minus cancellations.",
        a + b - c,
        ((2, 0, 1), (3, 32, 2)),
    )
    yield emit(
        "correct",
        f"Budget={a}; cost={b}; refund={c}. Cost is now {v}. Give current budget minus cost plus refund.",
        a - v + c,
        ((3, 0, 3), (2, 32, 2)),
    )
    yield emit(
        "reuse",
        f"Purchases={a}; cancellations={b}. Give the net squared.",
        (a - b) ** 2,
        ((3, 0, 1), (4, 32, 32)),
    )
    k = v - r.choice(offsets(r.randint(2, 19)))
    yield emit(
        "choose",
        f"Bank={a}; small={b}; large={c}; flag={v}. If flag is below {k}, add small to bank, else add large.",
        a + (b if v < k else c),
        ((2, 0, 1 if v < k else 2),),
    )


def world(family, w, size, parameter, retry):
    r = rng(VERSION, SEED, family, w, "world", retry)
    keys = r.sample(identifiers.vocabulary(SEED, family, w), 3)
    bound = (15, 83, 330, 2432)[(w // 2) % 4]
    values = r.sample(range(-bound, bound + 1), 4)
    if family == "integrated":
        values = r.sample(range(1, 560), 4)
    clock = visible.clock(r, w % 4)
    root = fingerprint([VERSION, SEED, family, w, size, parameter, retry])

    def emit(member, text, answer, program=(), *, c=clock):
        return Event(root, family, member, text, c, str(answer), program)

    if family == "records":
        events = state(w, keys, values, emit)
    elif family == "conditional":
        events = threshold(w, r, keys, values, emit)
    elif family == "time":
        events = timing(w, r, clock, emit)
    elif family == "route":
        events = routing(w, keys, values, emit)
    elif family == "reduction":
        events = reductions(w, r, parameter, emit)
    elif family == "integrated":
        events = integrated(w, r, clock, values, emit)
    else:
        raise ValueError("unknown linked family")
    return tuple(events)
