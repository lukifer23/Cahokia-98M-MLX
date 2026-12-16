"""An auditable transition mix for the last matched foundation interval."""

from collections import Counter
from dataclasses import replace
from itertools import permutations
from cahokia.iii.config import fingerprint
from cahokia.iii.events import Event, NAMES, withheld, number
from cahokia.iii.batch import (
    operands,
    arithmetic,
    encode,
    protected,
    group,
    Batch,
    RejectGroup,
    event_batch,
)
from cahokia.iii.schedule import rng, depth
from cahokia.iii.execution import Clock
from scripts.iii_analysis.pointer import ends
from scripts.iii_probe.data import edge

VERSION = "confluence-events-v1"
LEXICON = NAMES["train"] + (
    "maplewood",
    "cobalt",
    "aluminum",
    "mercury",
    "ironwood",
    "granite",
    "silica",
    "brass",
)
RELATIONS = (
    "{a} minus {b}",
    "{b} subtracted from {a}",
    "{a} less {b}",
    "the difference of {a} and {b} in that order",
    "the result of taking {b} from {a}",
    "{a} minus the value of {b}",
    "{a} reduced by {b}",
    "what remains of {a} after subtracting {b}",
)
DOMAINS = ("parts", "kits", "orders", "loads", "units", "boxes", "samples", "days")


def named(seed, j, attempt):
    # Paired displays on identical assignments. Independently permute the identities
    # before allocating the first three and complementary three directed queries.
    r = rng(seed, VERSION, "named", j // 2, attempt)
    n = 2 if (j // 2) % 3 == 0 else 3
    keys = r.sample(LEXICON if j // 8 % 2 else NAMES["train"], n)
    values = r.sample(range(-83, 84), n)
    if j // 2 % 19 == 0:
        values[1] = values[0]
    root = fingerprint([VERSION, "named", j // 2, attempt])
    order = r.sample(range(n), n)
    clock = Clock(None, r.randint(1, 85000) if r.randrange(2) else None, r.randrange(4096))
    if j % 2:
        order.reverse()
    prefix = "; ".join(f"{keys[i]}={values[i]}" for i in order)
    prefix = prefix + ". Find " if r.randrange(2) else "Give from " + prefix + "; "
    pairs = list(permutations(range(n), 2))
    if n == 3:
        pairs = [(0, 1), (1, 0), (0, 2)] if j % 2 == 0 else [(2, 0), (1, 2), (2, 1)]
    else:
        pairs.append((j % 2, j % 2))
    for k, (a, b) in enumerate(pairs):
        phrase = RELATIONS[(j // 2 + 3 * k) % len(RELATIONS)]
        yield Event(
            root,
            "action",
            f"compute-{j%2}-{k}",
            prefix + phrase.format(a=keys[a], b=keys[b]) + ".",
            clock,
            str(values[a] - values[b]),
            ((3, order.index(a), order.index(b)),),
        )
    yield Event(
        root, "action", f"read-{j%2}", prefix + keys[j % 2] + ".", clock, str(values[j % 2])
    )


def visible(seed, j, k, attempt):
    r = rng(seed, VERSION, "visible", j, k, attempt)
    widths = (1, 2, 3) if j < 64 else (1, 2, 3, 3, 4) if j < 128 else (1, 2, 3, 3, 4, 5, 6)
    width = widths[j % len(widths)]
    kind = r.choice(("ordinary", "boundary", "repeat", "internal", "trailing"))
    target = number(r, width, kind)
    if j % 41 == 0:
        target = 0
    target *= 1 if k == 0 else -1
    op = 2 if k == 0 else 3
    a = r.randint(-(10**width), 10**width)
    b = target - a if op == 2 else a - target
    label = r.choice(DOMAINS)
    relation = "plus" if op == 2 else "minus"
    text = (
        f"Find {a} {relation} {b}."
        if j % 3
        else f"Change in {label}: {a} {relation} {b}. Give the net change."
    )
    return Event(
        fingerprint([VERSION, j, k, attempt]),
        "visible",
        kind,
        text,
        Clock(event=r.randrange(4096)),
        str(target),
        ((op, 0, 1),),
    )


def contrasts(seed, j, attempt):
    r = rng(seed, VERSION, "route", j, attempt)
    a, b = r.sample(range(-82, 83), 2)
    x, y = r.sample(LEXICON, 2)
    root = fingerprint([VERSION, "route", j, attempt])
    facts = f"{x}={a}; {y}={b}. "
    clock = Clock(None, None, r.randrange(4096))
    q = r.choice(
        (
            f"How much larger is {x} than {y}? Give the signed difference.",
            f"Find {x} minus {y}.",
            f"Subtract {y} from {x}.",
            f"Give the result of reducing {x} by {y}.",
        )
    )
    direct, ans = r.choice(
        (
            (f"Do not subtract {y} from {x}. Give only {x}.", str(a)),
            (f"The label says '{x} minus {y}'. Return the stored value of {y}.", str(b)),
            (f"Give {x}.", str(a)),
            (f"Which key is mentioned first in '{x} plus {y}'?", x),
            (f"Does Python use the plus operator for addition? Answer yes or no.", "yes"),
        )
    )
    yield Event(root, "contrast", "compute", facts + q, clock, str(a - b), ((3, 0, 1),))
    yield Event(root, "contrast", "direct", facts + direct, clock, ans)


def safe(e, blocked):
    return (
        not protected(e)
        and not any(withheld(v) for v in operands(e))
        and not (e.answer.lstrip("-").isdigit() and withheld(int(e.answer)))
        and all(edge(a, b) not in blocked for _, a, b in arithmetic(e))
    )


def examples(cfg, tok, engine, index, blocked):
    j = index - 2096
    if j < 0:
        raise ValueError("no historical replay")
    retries = Counter()
    output = []
    for family in ("copy", "echo", "binding"):
        parts, replaced = group(cfg, tok, engine, "train", family, 1000000 + index, 0)
        retries.update(replaced)
        output.extend((parts[j % 2], parts[2 + (j // 2) % 2]))

    def take(render):
        for attempt in range(256):
            events = tuple(render(attempt))
            if not all(safe(e, blocked) for e in events):
                retries["reserved"] += 1
                continue
            return tuple(encode(e, tok, engine, cfg.training.event_length) for e in events)
        raise ValueError("could not replenish whole contrast")

    both = take(lambda a: [e for i in (j // 2 * 2, j // 2 * 2 + 1) for e in named(cfg.seed, i, a)])
    output.extend(both[(j % 2) * 4 : (j % 2 + 1) * 4])
    for k in range(2):
        output.extend(take(lambda a: [visible(cfg.seed, j, k, a)]))
    output.extend(take(lambda a: contrasts(cfg.seed, j, a)))
    family = ("edit", "records", "edit", "records", "register", "time", "records", "conditional")[
        j // 4 % 8
    ]
    for retry in range(128):
        parts, replaced = group(cfg, tok, engine, "train", family, 2000000 + index * 128 + retry)
        retries.update(replaced)
        if all(safe(p.event, blocked) for p in parts):
            break
    else:
        raise ValueError("state rehearsal exhausted")
    if family == "records" and j % 4 == 3:
        event = parts[3].event
        _, i, _ = event.program[0]
        v = operands(event)
        old = replace(
            event,
            member="previous",
            text=event.text.replace(" current ", " original "),
            answer=str(v[i] - v[1 - i]),
            program=((3, i, 1 - i),),
        )
        if safe(old, blocked):
            output.extend([parts[3], encode(old, tok, engine, cfg.training.event_length)])
        else:
            output.extend(parts[2:])
    elif family == "records":
        output.extend([parts[j % 2], parts[2 + (j // 2) % 2]])
    else:
        output.extend(parts[:2] if j % 2 else parts[2:])
    rng(VERSION, index, "order").shuffle(output)
    return Batch(depth(cfg, 0, "event", index), tuple(output), dict(retries))


def audit_batch(batch, tok, forbidden):
    c = Counter()
    if len(batch.examples) != 16:
        raise ValueError("wrong geometry")
    for ex in batch.examples:
        e = ex.event
        if fingerprint(e.text) in forbidden or protected(e):
            raise ValueError("reserved input")
        c["rows/" + e.family] += 1
        if e.required:
            positions = ends(tok, e.text)
            if len(positions) != len(operands(e)) or max(positions) >= ex.position - 2:
                raise ValueError("misaligned visible literals")
            v = e.answer.lstrip("-")
            c[
                "visible/"
                + str(len(v))
                + "/"
                + ("neg" if e.answer.startswith("-") else "zero" if v == "0" else "pos")
            ] += 1
            c["internal"] += int("0" in v[1:-1])
            c["repeat_digit"] += int(len(set(v)) < len(v))
            c["boundary"] += int(int(v) in (10 ** len(v) - 1, 10 ** (len(v) - 1)))
            c["same_operand"] += int(e.program[0][1] == e.program[0][2])
            for _, a, b in arithmetic(e):
                c["smaller"] += int(len(v) < min(len(str(abs(a))), len(str(abs(b)))))
                c["larger"] += int(len(v) > max(len(str(abs(a))), len(str(abs(b)))))
                c["carry"] += int(
                    abs(a) % 10 + abs(b) % 10 >= 10 and abs(int(e.answer)) == abs(a) + abs(b)
                )
                c["borrow"] += int(
                    max(abs(a), abs(b)) % 10 < min(abs(a), abs(b)) % 10
                    and abs(int(e.answer)) == abs(abs(a) - abs(b))
                )
    return c
