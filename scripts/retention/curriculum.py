"""Whole semantic groups for elementary training. No inference-time dependencies."""

from collections import Counter
from functools import lru_cache

from cahokia.iii.batch import Batch, RejectGroup, encode
from cahokia.iii.config import fingerprint
from cahokia.iii.events import Event, number, reference, scenario, statement
from cahokia.iii.execution import Clock
from cahokia.iii.schedule import balanced, depth, rng
from scripts.confluence.practice import safe
from scripts.confluence_next import identifiers, visible

VERSION = "elementary-retention-v1"
MIX = dict(
    action=11,
    visible=4,
    binding=12,
    conditional=10,
    edit=10,
    copy=7,
    echo=12,
    invariance=8,
    records=10,
    time=6,
    register=5,
    contrast=5,
)


# Each row below describes four groups for four consecutive batches. The native
# schedule shuffles 1,2,2,3 within exactly those four steps. Keep the 16-step
# supervision check intact even across the 100-step cycle boundary.
@lru_cache(maxsize=1)
def cycle():
    columns = (
        dict(edit=(1, 3, 6, 8, 11, 13, 16, 18, 21, 23), visible=(2, 9, 14, 22)),
        dict(
            invariance=(1, 4, 7, 10, 13, 16, 19, 22), register=(3, 6, 12, 18, 21), contrast=(9, 15)
        ),
        dict(echo=tuple(range(0, 24, 2)), time=(24,)),
        dict(copy=(0, 4, 8, 12, 15, 18, 21), time=(2, 7, 11, 16, 20), contrast=(5, 13, 23)),
    )
    cells = []
    seen = Counter()
    for q in range(25):
        row = []
        for col, default in zip(
            columns, ("action", "records", "binding", "conditional"), strict=True
        ):
            family = next((k for k, places in col.items() if q in places), default)
            row.append((family, seen[family]))
            seen[family] += 1
        cells.append(tuple(row))
    if seen != MIX:
        raise ValueError("unbalanced superperiod")
    return tuple(cells)


def placements(index):
    if type(index) is not int or index < 0:
        raise ValueError("invalid local event index")
    block, at = divmod(index, 100)
    q, within = divmod(at, 4)
    return tuple((f, 4 * (block * MIX[f] + rank) + within) for f, rank in cycle()[q])


def phrase(r, op, x, y, style):
    # Vary the mention order independently of the displayed address order.
    forms = {
        2: (
            "{x} plus {y}",
            "the sum of {x} and {y}",
            "the total for {x} and {y}",
            "{x} increased by {y}",
            "{y} added to {x}",
        ),
        3: (
            "{x} minus {y}",
            "{x} less {y}",
            "{x} after a drop of {y}",
            "{y} removed from {x}",
            "the result of taking {y} from {x}",
            "what remains of {x} after subtracting {y}",
            "the balance after removing {y} from {x}",
            "the amount left when you take {y} out of {x}",
            "the difference of {x} and {y} in that order",
        ),
        4: ("{x} times {y}", "the product of {x} and {y}", "{x} multiplied by {y}"),
    }
    return (forms[op][0] if style == 0 else r.choice(forms[op])).format(x=x, y=y)


def facts(keys, values, order):
    return "; ".join(f"{keys[i]}={values[i]}" for i in order)


def signed_width(seed, f, j):
    # Rejection changes the numbers, never the size or zero assignment.
    slot = balanced(range(16), j, seed, VERSION, f, "width")
    return (1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6)[slot], slot == 0


def numbers(seed, f, j, r, row, verb, clock):
    w, zero = signed_width(seed, f, j)
    if f == "visible":
        a, b, n = visible.split(r, w, int(not zero), r.choice(visible.MODES))
        for i, (op, k) in enumerate(((2, 1), (2, -1), (3, 1), (3, -1))):
            x, y = k * a, k * b * (1 if op == 2 else -1)
            reverse = bool(r.randrange(4) == 0)
            if reverse:
                text = f"Take {y} out of {x}." if op == 3 else f"Start with {y}, then add {x}."
            else:
                text = f"{verb} {statement(op,x,y)}."
            yield row(str(i), text, k * n, ((op, int(reverse), int(not reverse)),))
        return
    m = (
        0
        if zero
        else number(
            r, w, r.choice(("ordinary",) * 4 + ("repeat", "internal", "trailing", "boundary"))
        )
    )
    adjacent = m + 1 if m < 10**w - 1 else m - 1
    name = r.choice(identifiers.vocabulary(seed, f, j))
    for i, n in enumerate((m, adjacent, -m, -adjacent) if m else (0, 1, 0, -1)):
        if f == "copy":
            yield row(str(i), f"{verb} the exact integer on {name}: {n}.", n)
        else:
            op = 2 + (j + i % 2) % 2
            a = r.randint(-9999, 9999)
            b = n - a if op == 2 else a - n
            yield row(
                str(i), f"{verb} the verified result for {name}.", n, ((op, 0, 1),), supplied=(a, b)
            )


def state_questions(seed, f, j, r, row, verb, keys, values, order):
    """Cross query and revision. A historical request always uses the original slot."""
    a, b, c = keys
    layout = balanced(range(10), j, seed, VERSION, f, "layout")
    n = 3 if (f == "binding" and layout < 5) or (f == "records" and layout < 2) else 2
    order = [k for k in order if k < n]
    initial = facts(keys, values, order)
    if f == "binding" and layout < 3:
        for k in range(3):
            yield row("read" + str(k), f"{initial}. {verb} {keys[k]}.", values[k])
        yield row("permuted", f"{facts(keys,values,order[1:]+order[:1])}. {verb} {a}.", values[0])
        return
    updated = values[3]

    def revision(key):
        k = keys[key]
        if j % 4 == 0:
            return f"{initial}; now {k}={updated}. {verb} "
        if j % 4 == 1:
            return f"{initial}. Set {k}={updated}. {verb} "
        return f"{initial}. {k} is now {updated}. {verb} "

    current = r.choice(("latest", "current"))
    if f == "binding":
        if layout in (4, 7, 9):
            change, other = r.sample(range(n), 2)
            for ident, key in (("changed", change), ("other", other)):
                for former in (False, True):
                    label = "original" if former else current
                    val = values[key] if former or key != change else updated
                    yield row(
                        ("past-" if former else "now-") + ident,
                        revision(change) + f"{label} {keys[key]}.",
                        val,
                    )
        else:
            x, y = r.sample(range(n), 2)
            for change in (x, y):
                for key in (x, y):
                    yield row(
                        f"now-{change}-{key}",
                        revision(change) + f"{current} {keys[key]}.",
                        updated if change == key else values[key],
                    )
        return

    # The direct pair holds its query constant while changing exactly the revision.
    # Independently assign operation, changed key and requested direction.
    x, y = r.sample(range(2), 2)
    irrelevant = n == 3 and layout == 0
    other = 2 if irrelevant else y
    for member, change in (("updated", x), ("unchanged", other)):
        yield row(
            member,
            revision(change) + f"{current} {keys[x]}.",
            updated if x == change else values[x],
        )
    directions = r.sample((x, y), 2)
    for k, op in enumerate(r.sample((2, 3), 2)):
        change = (x, other)[k]
        left, right = directions if r.randrange(2) else directions[::-1]
        lhs = n if change == left else order.index(left)
        rhs = n if change == right else order.index(right)
        if op == 2 and n == 2 and r.randrange(4):
            text = "current sum"
            # A commutative unnamed aggregate has one unambiguous teacher
            # convention, ordered by the original display, skipping stale slots.
            if order.index(left) > order.index(right):
                lhs, rhs = rhs, lhs
        else:
            alt = r.randrange(3) == 0
            expr = phrase(r, op, keys[left], keys[right], alt)
            text = expr + " using current values" if alt else "current " + expr
        table = [values[t] for t in order] + [updated]
        yield row(
            "sum" if op == 2 else "difference",
            revision(change) + text + ".",
            reference(op, table[lhs], table[rhs]),
            ((op, lhs, rhs),),
        )


def named(seed, f, j, q, r, row, verb, keys, values, order):
    n = 2 if j % 4 == 3 or f == "contrast" else 3
    if j % 19 == 8 and n == 3:
        values[1] = values[0]
    order = [k for k in order if k < n]
    display = facts(keys, values, order)
    context = (
        r.choice(("", "", "", "For inventory, ", "For the cache, ", "On this invoice, "))
        if j % 3 == 0
        else ""
    )
    prefix = context + (f"{verb} from {display}; " if r.randrange(2) else f"{display}. {verb} ")
    if f == "contrast":
        x, y = keys[:2]
        op = r.choice((2, 3, 4))
        quote = statement(op, x, y)
        yield row(
            "compute",
            prefix + quote + ".",
            reference(op, *values[:2]),
            ((op, order.index(0), order.index(1)),),
        )
        yield row("ignore", f"{display}. Ignore '{quote}'. {verb} only {y}.", values[1])
        yield row("read", prefix + x + ".", values[0])
        yield row("reference", f"{display}. Which key occurs first in the expression '{quote}'?", x)
        return
    ops = [3, 4 if q in (0, 10, 20) else r.choice((2, 3, 3))]
    r.shuffle(ops)
    style = r.choice((0, 0, 1, 1))
    for k, (lhs, rhs) in enumerate(((0, 1), (1, 0))):
        key = keys[lhs]
        request = r.choice((key, key, key, "the value of " + key, "only " + key))
        yield row("get" + str(k), prefix + request + ".", values[lhs])
        op = ops[k]
        if k and j % 13 == 1 and op == 3:
            rhs = lhs
        text = phrase(r, op, key, keys[rhs], style)
        yield row(
            "use" + str(k),
            prefix + text + ".",
            reference(op, values[lhs], values[rhs]),
            ((op, order.index(lhs), order.index(rhs)),),
        )


def group_events(seed, f, j, q, retry):
    r = rng(seed, VERSION, f, j, "content", retry)
    root = fingerprint([VERSION, seed, f, j, retry])
    c = visible.clock(
        rng(seed, VERSION, f, j, "clock"), balanced(range(4), j, seed, VERSION, f, "availability")
    )
    verb = r.choice(("Find", "Give"))

    def row(member, text, answer, program=(), *, supplied=(), time=c):
        return Event(root, f, member, text, time, str(answer), program, supplied)

    if f in ("visible", "echo", "copy"):
        yield from numbers(seed, f, j, r, row, verb, c)
        return
    if f in ("register", "conditional"):
        # The native register grammar and exact conditional branch controls.
        native = scenario(seed, "train", f, 3_000_000 + j, stage=1, retry=retry)
        if f == "conditional":
            native = identifiers.rename(seed, f, j, native)
        for e in native:
            yield row(e.member, e.text, e.answer, e.program)
        return
    if f == "time":
        coord = rng(seed, VERSION, "timing", j)
        period, slot = divmod(j, 25)
        if slot >= 23:
            query = "UTC" if slot == 23 else "elapsed"
            text = f"{verb} yes if {query} time is available, no otherwise."
            utc, elapsed = coord.randrange(1700000000, 1900000000), coord.randrange(1, 85000)
            for state in range(4):
                time = Clock(utc if state & 2 else None, elapsed if state & 1 else None, c.event)
                yield row(
                    query + str(state),
                    text,
                    "yes" if state & (2 if slot == 23 else 1) else "no",
                    time=time,
                )
            return
        rank = 23 * period + slot
        threshold = balanced(
            (5, 30, 60, 600, 3600, 43200), rank, seed, VERSION, "threshold"
        ) + coord.randrange(5)
        below = bool(balanced((False, True), rank, seed, VERSION, "comparison"))
        direction = "below" if below else "at least"
        tail = r.choice(
            (
                "unknown if missing",
                "unknown if absent",
                "unknown for missing time",
                "unknown without a clock",
            )
        )
        text = f"{verb} yes if elapsed seconds are {direction} {threshold}, no otherwise; {tail}."
        for k, age in zip(
            ("before", "equal", "after", "missing"),
            (threshold - 1, threshold, threshold + 1, None),
            strict=True,
        ):
            answer = "unknown" if age is None else ("yes" if (age < threshold) == below else "no")
            yield row(k, text, answer, time=Clock(c.utc, age, c.event))
        return
    if f == "edit":
        # Preserve all six native opcodes. Fix a multiplication contrast in each
        # rolling span of four quartets even after rejection or replenishment.
        codes = (
            [4, r.choice((2, 3, 5, 6, 7))] if q in (3, 6, 13, 16, 23) else r.sample(range(2, 8), 2)
        )
        r.shuffle(codes)
        op, other = codes
        a, b, d = r.sample(range(-83, 84), 3)
        for k, code, x, y in (
            ("base", op, a, b),
            ("edit", other, a, b),
            ("reverse", op, b, a),
            ("replace", other, d, a),
        ):
            yield row(k, f"{verb} {statement(code,x,y)}.", reference(code, x, y), ((code, 0, 1),))
        return
    keys = r.sample(identifiers.vocabulary(seed, f, j), 3)
    values = r.sample(range(-83, 84), 4)
    order = r.sample(range(3), 3)
    if f in ("binding", "records"):
        yield from state_questions(seed, f, j, r, row, verb, keys, values, order)
    elif f in ("action", "contrast"):
        yield from named(seed, f, j, q, r, row, verb, keys, values, order)
    elif f == "invariance":
        order = [k for k in order if k < 2]
        display = facts(keys, values, order)
        op = balanced((2, 3, 4, None, None, None), j, seed, VERSION, "invariant")
        query = statement(op, *keys[:2]) if op else keys[0]
        answer = reference(op, *values[:2]) if op else values[0]
        program = ((op, order.index(0), order.index(1)),) if op else ()
        times = rng(seed, VERSION, "invariant", j)
        utc = times.randrange(1700000000, 1900000000)
        elapsed = times.randint(1, 85000)
        for state in range(4):
            clock = Clock(utc if state & 2 else None, elapsed if state & 1 else None, c.event)
            yield row(str(state), f"{display}. {verb} {query}.", answer, program, time=clock)
    else:
        raise ValueError("unknown retention family")


def examples(cfg, tok, engine, index, blocked, forbidden):
    rows = []
    retries = Counter()
    for f, j in placements(index):
        for retry in range(256):
            try:
                items = tuple(group_events(cfg.seed, f, j, index % 100 // 4, retry))
                if (
                    len(items) != 4
                    or len({e.member for e in items}) != 4
                    or len({e.root for e in items}) != 1
                ):
                    raise ValueError("broken counterfactual group")
                for e in items:
                    if fingerprint(e.text) in forbidden:
                        raise RejectGroup("prompt")
                    if not safe(e, blocked):
                        raise RejectGroup("reserved")
                part = tuple(encode(e, tok, engine, cfg.training.event_length) for e in items)
            except RejectGroup as exc:
                retries[f + "/" + str(exc)] += 1
                continue
            rows.extend(part)
            break
        else:
            raise RuntimeError(f"cannot replenish {f} at {index}/{j}")
    rng(cfg.seed, VERSION, "shuffle", index).shuffle(rows)
    return Batch(depth(cfg, 1, "event", index), tuple(rows), dict(retries))
