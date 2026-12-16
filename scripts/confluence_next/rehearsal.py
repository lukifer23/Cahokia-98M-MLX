"""Direct and arithmetic instructions share facts, roles, clock and display."""

from collections import Counter
from cahokia.iii.batch import Batch, encode, group, RejectGroup
from cahokia.iii.events import Event, NAMES, reference
from cahokia.iii.config import fingerprint
from cahokia.iii.schedule import rng
from scripts.confluence.practice import RELATIONS, safe
from . import identifiers, visible

VERSION = "confluence-rehearsal-v3"


def named(seed, j, retry):
    """Six directed queries on a triple in three layouts, then a separate two-record group."""
    group_id, part = divmod(j, 4)
    n = 2 if part == 3 else 3
    r = rng(seed, VERSION, "named", group_id, n, retry)
    root = fingerprint([seed, VERSION, "named", group_id, n, retry])
    keys = identifiers.roles(seed, group_id)[:n]
    values = r.sample(range(-99, 100), n)
    if n == 3 and group_id % 16 == 5:
        values[1] = values[0]
    order = r.sample(range(n), n)
    if n == 3:
        order = order[part:] + order[:part]
        a, b = part, (part + 1) % 3
    else:
        a, b = 0, 1
    style = rng(seed, VERSION, "syntax", j)
    facts = "; ".join(f"{keys[i]}={values[i]}" for i in order)
    verb = style.choice(("Give", "Find"))
    prefix = f"{verb} from {facts}; " if style.randrange(2) else f"{facts}. {verb} "
    c = visible.clock(
        rng(seed, VERSION, "named-time", j),
        rng(seed, VERSION, "clock-cell", group_id).sample(range(4), 4)[part],
    )
    ops = rng(seed, VERSION, "operations", group_id, n)
    # Each triple has one or two additions. Choose their roles separately from the clock.
    additions = (
        set(ops.sample(range(6), 1 + group_id % 2)) if n == 3 else {ops.randrange(2)}
    )
    expanded = style.randrange(2)
    for k, (lhs, rhs) in enumerate(((a, b), (b, a))):
        request = keys[lhs]
        if k == expanded:
            request = style.choice(
                (
                    f"the value of {request}",
                    f"the stored value of {request}",
                    f"only {request}",
                    request,
                )
            )
        yield Event(
            root,
            "action",
            f"read-{part}-{k}",
            prefix + request + ".",
            c,
            str(values[lhs]),
        )
        op = 3
        if n == 2 and k == 1 and group_id % 2 == 0:
            rhs = lhs
        elif (part * 2 + k if n == 3 else k) in additions:
            op = 2
        relation = style.choice(RELATIONS) if op == 3 else "{a} plus {b}"
        text = prefix + relation.format(a=keys[lhs], b=keys[rhs]) + "."
        yield Event(
            root,
            "action",
            f"work-{part}-{k}",
            text,
            c,
            str(reference(op, values[lhs], values[rhs])),
            ((op, order.index(lhs), order.index(rhs)),),
        )


def conditioned(seed, j, retry):
    """Counterfactual branch retrieval. Changing the sign or the test changes the active record."""
    r = rng(seed, VERSION, "conditional", j, retry)
    root = fingerprint([seed, VERSION, "conditional", j, retry])
    x, y, z = r.sample(identifiers.vocabulary(seed, "branch", j), 3)
    a, b = r.sample([v for v in range(-83, 84) if abs(v) > 1], 2)
    facts = [f"{x}={a}", f"{y}={b}"]
    r.shuffle(facts)
    directive = r.choice(("Give", "Find"))
    clock = visible.clock(
        rng(seed, VERSION, "conditional-time", j),
        rng(seed, VERSION, "extra-cell", j).randrange(4),
    )
    reverse = r.randrange(3)
    for i in range(2):
        positive = (j % 2 == 0) if j % 4 < 2 else (i == 0)
        flag = (1 if i == 0 else -1) if j % 4 < 2 else (1 if j % 2 == 0 else -1)
        phrase = "positive" if positive else "negative"
        choice = f"If {z} is {phrase} pick {x} else {y}."
        test = f"{z}={flag}."
        body = (test + " " + choice) if reverse else (choice + " " + test)
        if reverse == 2:
            text = "; ".join(facts) + f"; {test} Pick {x} if {z} is {phrase} else {y}."
        else:
            text = "; ".join(facts) + f". {body} {directive} value."
        yield Event(
            root,
            "conditional",
            str(i),
            text,
            clock,
            str(a if (flag > 0) == positive else b),
        )


def distractors(seed, j, retry):
    """The quoted operation is inactive. Each request retrieves one of the two values."""
    r = rng(seed, VERSION, "unused", j, retry)
    keys = r.sample(identifiers.vocabulary(seed, "contrast", j // 16 * 4 + j % 4), 2)
    values = r.sample(range(-83, 84), 2)
    root = fingerprint([seed, VERSION, "unused", j, retry])
    order = r.sample(range(2), 2)
    facts = "; ".join(f"{keys[i]}={values[i]}" for i in order)
    c = visible.clock(
        rng(seed, VERSION, "unused-time", j),
        rng(seed, VERSION, "extra-cell", j).randrange(4),
    )
    op = r.choice(("minus", "plus"))
    for i in range(2):
        phrase = f"{keys[0]} {op} {keys[1]}"
        text = r.choice(
            (
                f"{facts}. Ignore '{phrase}'. Give only {keys[i]}.",
                f"{facts}. Find {keys[i]} without computing {phrase}.",
            )
        )
        yield Event(root, "contrast", str(i), text, c, str(values[i]))


def long_echo(seed, j, retry):
    """Two opposite returns to the same neutral request. No writer or route label."""
    r = rng(seed, VERSION, "long", j, retry)
    root = fingerprint([seed, VERSION, "long", j, retry])
    w = 5 + j % 2
    n = r.randrange(10 ** (w - 1), 10**w)
    c = visible.clock(rng(seed, VERSION, "long-time", j), j // 2 % 4)
    op = 2 + j // 8 % 2
    text = f"{r.choice(('Give','Find'))} the verified result for {r.choice(NAMES['train'])}."
    for i, v in enumerate((n, -n)):
        a = r.randint(-9999, 9999)
        b = v - a if op == 2 else a - v
        yield Event(root, "echo", str(i), text, c, str(v), ((op, 0, 1),), (a, b))


STATE = (
    "edit",
    "records",
    "edit",
    "records",
    "register",
    "time",
    "records",
    "conditional",
)
EXTRA = ("conditional", "contrast", "conditional", "long")
EXTRA_GENERATORS = {
    "conditional": conditioned,
    "contrast": distractors,
    "long": long_echo,
}


def form(seed, j, choices):
    """Each group of four contains one depth-one, two depth-two and one depth-three batch."""
    block, at = divmod(j // 4, len(choices))
    return rng(seed, VERSION, "assignment", len(choices), block).sample(
        choices, len(choices)
    )[at]


def examples(cfg, tok, engine, index, blocked, forbidden):
    j = index - visible.FIRST
    if j < 0:
        raise ValueError("matched successor only")
    retries = Counter()
    output = []

    def admit(e):
        return fingerprint(e.text) not in forbidden and safe(e, blocked)

    def generated(make):
        for attempt in range(256):
            events = tuple(make(attempt))
            if not all(admit(e) for e in events):
                retries["reserved"] += 1
                continue
            try:
                return tuple(
                    encode(e, tok, engine, cfg.training.event_length) for e in events
                )
            except RejectGroup as exc:
                retries[str(exc)] += 1
        raise ValueError("unavailable complete practice group")

    def native(family, base, stage):
        for attempt in range(128):
            chosen, replaced = group(
                cfg,
                tok,
                engine,
                "train",
                family,
                base + attempt * 10000000,
                stage,
                forbidden=forbidden,
            )
            retries.update(replaced)
            if family in ("records", "binding", "conditional"):
                events = tuple(
                    identifiers.rename(cfg.seed, family, j, [ex.event for ex in chosen])
                )
                try:
                    chosen = tuple(
                        encode(e, tok, engine, cfg.training.event_length)
                        for e in events
                    )
                except RejectGroup as exc:
                    retries[str(exc)] += 1
                    continue
            if all(admit(ex.event) for ex in chosen):
                return chosen
            retries["reserved"] += 1
        raise ValueError("could not replenish state group")

    for f in ("copy", "echo", "binding"):
        ex = native(f, 1000000 + index, 0)
        output.extend((ex[j % 2], ex[2 + (j // 2) % 2]))

    # Replenish the entire triple and all its displays together, even across batches.
    group_id, part = divmod(j, 4)
    if part < 3:
        triple = generated(
            lambda a: (
                e for n in range(3) for e in named(cfg.seed, group_id * 4 + n, a)
            )
        )
        output.extend(triple[part * 4 : part * 4 + 4])
    else:
        output.extend(generated(lambda a: named(cfg.seed, j, a)))
    for op in (2, 3):
        output.append(
            visible.accepted(cfg, tok, engine, index, op, blocked, forbidden, retries)
        )

    extra = form(cfg.seed, j, EXTRA)
    pos = (j // 16 * 4 + j % 4) if extra == "long" else j
    output.extend(generated(lambda a: EXTRA_GENERATORS[extra](cfg.seed, pos, a)))

    family = form(cfg.seed, j, STATE)
    parts = native(family, 2000000 + index * 128, 3)
    if family == "records":
        # Keep one direct decision and one calculation on the exact same updated state.
        q = j % 2
        output.extend((parts[q], parts[q + 2]))
    else:
        output.extend(parts[:2] if j % 2 else parts[2:])
    if (
        len(output) != cfg.training.event_rows
        or len({(ex.event.root, ex.event.member) for ex in output}) != 16
    ):
        raise ValueError("inconsistent routing practice geometry")
    rng(cfg.seed, VERSION, index, "order").shuffle(output)
    d, _ = visible.ordinal(cfg, index)
    return Batch(d, tuple(output), dict(retries))
