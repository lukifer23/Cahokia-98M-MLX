"""Elementary rehearsal preserving explicit short arithmetic and long decimal returns."""

from functools import lru_cache

from cahokia.iii.events import number, statement
from cahokia.iii.schedule import rng
from scripts.confluence_next import visible
from scripts.deliberation import curriculum as prior
from .policy import VERSION
from .worlds import OPERATIONS, WIDEN_AFTER, facts, request, expression, revision


@lru_cache(maxsize=2)
def allocation(family):
    """Restore the *total* route counts despite adding lookup tasks to temporal worlds."""
    slots = sorted(
        s.world for groups in prior.plan().values() for s in groups if s.family == family
    )
    if family == "action":
        counts = [2] * 180 + [3] * 155 + [4] * 345
    elif family == "invariance":
        counts = [4] * 340 + [0] * 341
    else:
        raise ValueError("unknown quota")
    rng(VERSION, "route totals", family).shuffle(counts)
    return dict(zip(slots, counts, strict=True))


def decimal(w):
    f = w.family
    r = w.draw("components")
    width = w.pick("width", (1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6))
    zero = width == 1 and w.bit("zero")
    if f == "visible":
        a, b, v = visible.split(r, width, int(not zero), r.choice(visible.MODES))
        for i, (op, sign) in enumerate(((2, 1), (2, -1), (3, 1), (3, -1))):
            left, right = sign * a, sign * b * (1 if op == 2 else -1)
            reverse = w.draw(("order", i)).randrange(4) == 0
            if reverse:
                text = (
                    f"Take {right} out of {left}."
                    if op == 3
                    else f"Start with {right}, then add {left}."
                )
            else:
                style = w.pick(("visible form", i), (0, 0, 0, 0, 1, 2))
                text = request(w.verb, expression(op, left, right, style))
            values = (right, left) if reverse else (left, right)
            w.emit(
                i,
                text,
                sign * v,
                values,
                ((op, int(reverse), int(not reverse)),),
                width=width,
                order=reverse,
            )
        return
    m = (
        0
        if zero
        else number(
            r,
            width,
            w.pick("pattern", ("ordinary",) * 4 + ("repeat", "internal", "trailing", "boundary")),
        )
    )
    other = m + 1 if m < 10**width - 1 else m - 1
    for i, v in enumerate((m, other, -m, -other) if m else (0, 1, -2, -1)):
        if f == "copy":
            ask = request(w.verb, f"the exact integer on {w.keys[0]}: {v}")
            if w.note:
                ask = f"The label '{w.cue}' is inactive. " + ask
            w.emit(i, ask, v, [v], width=width)
        else:
            op = w.pick(("hidden operation", i), (2, 3))
            a = r.randint(-9999, 9999)
            b = v - a if op == 2 else a - v
            w.emit(
                i,
                request(w.verb, f"the verified result for {w.keys[0]}"),
                v,
                [],
                ((op, 0, 1),),
                supplied=(a, b),
                width=width,
            )


def edit(w):
    """Every depth sees multiplication, with independent comparator and mention order."""
    a, b, c = w.values(3)
    alt = w.pick("other opcode", (2, 3, 5, 6, 7))
    if alt == 5 and w.bit("equality"):
        b = a
    op, other = (4, alt) if w.bit("base operation") else (alt, 4)
    for i, (code, x, y) in enumerate(
        ((op, a, b), (other, a, b), (op, b if a != b else c, a), (other, c, a))
    ):
        verb = w.verb
        if code == 5:
            ask = (
                request(verb, expression(code, x, y, 0))
                if verb == "What is"
                else statement(code, x, y).capitalize() + "."
            )
        else:
            ask = request(verb, statement(code, x, y))
        w.emit(
            i, ask, OPERATIONS[code](x, y), [x, y], ((code, 0, 1),), operation=code, equal=a == b
        )


def register(w):
    # A square may require an admissible repeated intermediate. Even 166**4
    # stays in signed i32 for the product followed by reuse.
    bound = 82 if w.retry < WIDEN_AFTER else 166
    a, b, c = w.draw("short values").sample(range(-bound, bound + 1), 3)
    op = w.pick("base", (2, 3, 4))
    other = w.draw("alternate").choice(tuple(k for k in (2, 3, 4) if k != op))
    tail = w.pick("tail", (2, 3, 4, 6, 7))
    for k, (code, x, y) in enumerate(((op, a, b), (other, a, b), (op, b, a), (op, a, b))):
        value = OPERATIONS[code](x, y)
        xs = [x, y]
        if k == 3:
            if w.bit("reuse"):
                last, idx, v, label = 4, 32, value, "square it"
            else:
                last, idx, v, label = 4, 35, 2, "double it"
        else:
            last, idx, v, label = tail, 2, c, statement(tail, "it", c)
            xs.append(c)
        verb = w.verb if w.verb != "What is" else "Find"
        text = f"{verb} {statement(code, x, y)}; then {label}."
        w.emit(
            k,
            text,
            OPERATIONS[last](value, v),
            xs,
            ((code, 0, 1), (last, 32, idx)),
            reuse=int(idx == 32),
        )


def binding(w):
    """Untouched retrieval, changed retrieval, and matched counterfactual edits."""
    n = w.pick("entities", (2, 3, 3, 4))
    keys = w.keys
    values = w.values(n + 1)
    order = w.draw("display").sample(range(n), n)
    mode = w.pick("task", ("simple", "simple", "revision", "revision", "counterfactual"))
    if mode == "simple":
        if n == 2:
            order.append(2)
            n = 3
        for i in range(4):
            shown = order if i < 3 else order[::-1]
            idx = i if i < 3 else 0
            prefix = w.prefix(facts(keys, values, shown))
            w.emit(
                i,
                prefix + request(w.verb, keys[idx]),
                values[idx],
                [values[j] for j in shown],
                entities=n,
                task=mode,
            )
        return
    for k, who in enumerate((0, 1)):
        change = 0 if mode == "revision" else k
        target = who if mode == "revision" else 0
        body, xs, first, last, at, correction = revision(w, keys, values, order, change)
        for era, table in (("current", last), ("original", first)):
            value = values[-1] if era == "current" and change == target else values[target]
            if xs[table[keys[target]]] != value:
                raise ValueError("incorrect original or current binding")
            ask = request(w.verb, f"{era} {keys[target]}")
            w.emit(
                f"{k}.{era}",
                w.prefix(body) + ask,
                value,
                xs,
                era=era,
                asked=target,
                wanted=(keys[target],),
                changed=change == target,
                revision=at,
                form=correction,
                task=mode,
                entities=n,
            )


def named(w):
    """The scheduled call quota is independent of naming, operation and grammar."""
    f = w.family
    n = w.pick("records", (2, 2, 3, 4))
    call_count = 2 if f == "contrast" else allocation(f)[w.index]
    order = w.draw("display").sample(range(n), n)
    values = w.values(n)
    special = w.pick("identities", ("distinct",) * 6 + ("equal", "repeat"))
    if special == "equal":
        values[1] = values[0]
    a, b = w.draw("roles").sample((0, 1), 2)
    keys = w.keys
    xs = [values[j] for j in order]
    body = facts(keys, values, order)
    prefix = w.prefix(body)
    if f == "invariance":
        op = w.pick("invariant operation", (2, 3, 4))
        style = w.pick("invariant expression", (0, 0, 0, 1, 2, 3, 5))
        ask = expression(op, keys[a], keys[b], style) if call_count else keys[a]
        answer = OPERATIONS[op](values[a], values[b]) if call_count else values[a]
        program = ((op, order.index(a), order.index(b)),) if call_count else ()
        for j in range(4):
            w.emit(
                j,
                prefix + request(w.verb, ask),
                answer,
                xs,
                program,
                clock=w.reading(j),
                entities=n,
            )
        return
    for i in range(4 - call_count):
        target = (a, b)[i]
        desc = w.pick(("lookup", i), ("{}", "the value of {}", "the entry for {}"))
        w.emit(
            f"read{i}",
            prefix + request(w.verb, desc.format(keys[target])),
            values[target],
            xs,
            entities=n,
            identity=special,
        )
    alt = w.pick("contrast opcode", (2, 2, 2, 4, 5, 6, 7))
    other = 4 if alt != 4 else 2
    tasks = [(3, a, b), (alt, a, b), (3, b, a), (other, b, a)]
    if special == "repeat":
        tasks[1] = (w.pick("repeat opcode", (2, 3, 4)), b, b)
    for i, (op, left, right) in enumerate(tasks[:call_count]):
        style = w.pick(("form", i), (0, 0, 0, 1, 2, 3, 4, 5))
        if op == 4 and style == 4 and values[left] < 0:
            style = 1
        phrase = expression(op, keys[left], keys[right], style)
        w.emit(
            f"use{i}",
            prefix + request(w.verb, phrase),
            OPERATIONS[op](values[left], values[right]),
            xs,
            ((op, order.index(left), order.index(right)),),
            entities=n,
            style=style,
            operation=op,
            identity=special,
            order=order.index(left) < order.index(right),
        )


def edges(w):
    """Five independent tetrads in the two partial periods, outside the linked allocation."""
    if w.family == "time":
        for j in range(4):
            w.emit(
                j,
                "Is elapsed time available? Reply yes or no.",
                "yes" if j & 1 else "no",
                [],
                clock=w.reading(j),
                control="elapsed",
            )
        return
    values = w.values(3)
    keys = w.keys
    order = w.draw("display").sample((0, 1), 2)
    changed = w.bit("side")
    body, xs, first, last, at, form = revision(w, keys, values, order, changed)
    prefix = w.prefix(body)
    for k, table in (("original", first), ("current", last)):
        w.emit(
            k,
            prefix + request(w.verb, f"{k} {keys[0]}"),
            xs[table[keys[0]]],
            xs,
            revision=at,
            form=form,
            changed=changed == 0,
            era=k,
            asked=0,
            wanted=(keys[0],),
        )
    for op in (2, 3):
        a, b = keys[:2]
        u, v = last[a], last[b]
        w.emit(
            op,
            prefix + request(w.verb, "current " + expression(op, a, b, 0)),
            OPERATIONS[op](xs[u], xs[v]),
            xs,
            ((op, u, v),),
            role=changed,
            wanted=(a, b),
            revision=at,
            form=form,
            era="current",
        )
