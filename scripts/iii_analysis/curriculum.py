"""Prospective practice only. Nothing here is imported by the worker or its scheduler."""

from collections import Counter
from dataclasses import asdict

from cahokia.iii.batch import arithmetic, encode, operands, protected, RejectGroup
from cahokia.iii.config import fingerprint
from cahokia.iii.events import Event, reference, statement, withheld
from cahokia.iii.execution import Clock
from cahokia.iii.schedule import balanced, rng

VERSION = "iii-semantic-practice-v1"
FAMILIES = ("choice", "visible", "order")
KEYS = {
    "practice": ("coal", "brass", "pearl", "zinc", "tin", "steel"),
    "probe": ("iron", "ruby", "copper", "slate", "gold", "silver"),
}


def choice(r, i, keys, facts, held):
    """Invert the instruction while preserving words, observed facts and punctuation."""
    a, b = keys[:2]
    xs = list(facts.items())
    r.shuffle(xs)
    display = "; ".join(f"{k}={v}" for k, v in xs)
    op = (2, 3, 4, 6, 7)[i % 5]
    direct = (
        ("the reading for ", "the value of ", "the entry named ")
        if not held
        else ("the listed amount for ", "the recorded value for ")
    )
    # One of each combination of action order and decision. Same cue in both classes.
    x, y = r.sample([a, b], 2)
    u, v = [next(j for j, (k, _) in enumerate(xs) if k == key) for key in (x, y)]
    if i // 5 % 2:
        task = statement(op, x, y)
    else:
        terms = {
            2: (f"the sum of {x} and {y}", f"{x} increased by {y}"),
            3: (f"{x} reduced by {y}", f"the result of subtracting {y} from {x}"),
            4: (f"the product of {x} and {y}", f"{x} multiplied by {y}"),
            6: (f"the lower of {x} and {y}", f"the smaller of {x} and {y}"),
            7: (f"the higher of {x} and {y}", f"the larger of {x} and {y}"),
        }
        task = terms[op][int(held)]
    answer = reference(op, facts[x], facts[y])
    direct_keys = [
        k
        for k in (x, y)
        if (len(str(facts[k])), facts[k] < 0) == (len(str(answer)), answer < 0)
    ]
    if not direct_keys:
        raise RejectGroup("response shape")
    z = r.choice(direct_keys)
    direct_task = r.choice(direct) + z
    styles = (
        (("Use", "Skip"), ("Return", "Ignore"), ("I need", "I do not need"))
        if not held
        else (("Report", "Disregard"), ("Keep", "Leave out"))
    )
    take, drop = r.choice(styles)
    for turn, (first, last) in enumerate(((task, direct_task), (direct_task, task))):
        for call in (False, True):
            left, right = (take, drop) if call != bool(turn) else (drop, take)
            text = f"{display}. {left} {first}. {right} {last}."
            tape = ((op, u, v),) if call else ()
            answer = reference(op, facts[x], facts[y]) if call else facts[z]
            yield text, answer, tape


def visible(r, i, keys, held):
    """Two independent decompositions, two wordings per value, without answer literals."""
    width = 1 + i % 4
    sign = (-1, 1)[(i // 4) % 2]
    lo = 10 ** (width - 1)
    kind = (i // 8) % 6
    target = (
        sign
        * (
            lo,
            10 * lo - 1,
            int(str(r.randint(1, 9)) * width),
            r.randint(1, 9) * lo + r.randint(1, 9) if width > 2 else r.randrange(lo, 10 * lo),
            r.randrange(lo, 10 * lo),
            r.randrange(lo, 10 * lo),
        )[kind]
    )
    x, y = keys[:2]
    for op in (2, 3):
        t = r.randint(1, max(83, lo * 6)) * r.choice((-1, 1))
        s = target - t if op == 2 else target + t
        if len({abs(s), abs(t), abs(target), 0}) != 4:
            raise RejectGroup("literal")
        paraphrase_first = r.choice((True, False))
        for reverse in (False, True):
            items = [(x, s), (y, t)]
            if reverse:
                items.reverse()
            display = "; ".join(f"{k}={v}" for k, v in items)
            j = int(reverse)
            if reverse != paraphrase_first:
                task = f"the sum of {x} and {y}" if op == 2 else f"{x} reduced by {y}"
                if held:
                    task = (
                        f"{x} increased by {y}"
                        if op == 2
                        else f"subtracting {y} from {x} gives what"
                    )
            else:
                task = statement(op, x, y)
            text = f"{'Weights' if held else 'Balances'}: {display}. {task}?"
            yield text, target, ((op, j, 1 - j),)


def order(r, i, keys, facts, held):
    """Both displays and both directions. On half the roots the third fact is required."""
    a, b, c = keys
    multi = bool(i % 2)
    tail = (2, 3, 4)[i // 2 % 3]
    if multi and tail == 4 and facts[c] == 0:
        raise RejectGroup("degenerate edit")
    place = r.randrange(3)
    for forward in (True, False):
        names = [a, b] if forward else [b, a]
        names.insert(place, c)
        display = "; ".join(f"{k}={facts[k]}" for k in names)
        for x, y in ((a, b), (b, a)):
            tape = ((3, names.index(x), names.index(y)),)
            answer = facts[x] - facts[y]
            task = f"{x} minus {y}" if not held else f"{x} reduced by {y}"
            if multi:
                task += "; then " + statement(tail, "that", c)
                answer = reference(tail, answer, facts[c])
                tape += ((tail, 32, place),)
            yield f"{display}. {'Compute' if held else 'Work out'} {task}.", answer, tape


def identities(events):
    return {tuple(sorted((x, y))) for event in events for _, x, y in arithmetic(event)}


def examples(cfg, tok, engine, family, split, index, *, blocked=frozenset(), seen=frozenset()):
    if family not in FAMILIES or split not in KEYS or not isinstance(index, int) or index < 0:
        raise ValueError("unknown prospective condition")
    key = (VERSION, cfg.seed, split, family, index)
    at = balanced(range(4), index, VERSION, cfg.seed, split, family, "time")
    rc = rng(*key, "clock")
    clock = Clock(
        rc.randrange(86400) if at & 2 else None,
        rc.randrange(600) if at & 1 else None,
        rc.randrange(1 << 24),
    )
    size = {"choice": 10, "visible": 48, "order": 6}[family]
    cell = balanced(range(size), index, *key[:-1], "strata")
    depth = balanced((1, 2, 2, 3), index, *key[:-1], "depth")
    rejected = Counter()
    held = split == "probe"
    for attempt in range(256):
        r = rng(*key, attempt)
        names = r.sample(KEYS[split], 3)
        facts = dict(zip(names, r.sample(range(-83, 84), 3)))
        if family == "choice" and cell % 5 == 2:
            factor = r.randint(2, 8)
            a, b = r.sample(
                (factor * r.choice((-1, 1)), r.randint(10, 99 // factor) * r.choice((-1, 1))), 2
            )
            if facts[names[-1]] in (a, b):
                rejected["same value"] += 1
                continue
            facts[names[0]], facts[names[1]] = a, b
        if family == "choice" and r.randrange(2):
            del facts[names[-1]]
        try:
            if family == "choice":
                data = choice(r, cell, names, facts, held)
            elif family == "order":
                data = order(r, cell, names, facts, held)
            else:
                data = visible(r, cell, names, held)
            events = tuple(
                Event(
                    fingerprint((*key, attempt)), family, str(k), text, clock, str(value), tape
                )
                for k, (text, value, tape) in enumerate(data)
            )
            if len(events) != 4 or len({e.text for e in events}) != 4:
                raise ArithmeticError("incomplete prospective root")
            if any(fingerprint(e.text) in seen for e in events):
                raise RejectGroup("duplicate")
            if any(withheld(v) for e in events for v in (*operands(e), int(e.answer))):
                raise RejectGroup("reserved")
            if any(protected(e) for e in events):
                raise RejectGroup("arithmetic")
            if blocked.intersection(identities(events)):
                raise RejectGroup("prospective holdout")
            rows = tuple(encode(e, tok, engine, cfg.training.event_length) for e in events)
            if family == "choice":
                for left, right in zip(rows[::2], rows[1::2], strict=True):
                    if sorted(left.event.text.split()) != sorted(right.event.text.split()):
                        raise ArithmeticError("unbalanced vocabulary")
                    if left.decision != right.decision:
                        raise RejectGroup("prompt length")
            return depth, rows, rejected
        except RejectGroup as exc:
            rejected[str(exc)] += 1
    raise RuntimeError(
        f"prospective replenishment exhausted: {family} {split} {index} {cell} {rejected}"
    )


def traits(e):
    x = int(e.answer)
    digits = str(abs(x))
    mode = "call" if e.required else "direct"
    c = Counter()
    c[f"{mode}/width/{len(digits)}"] += 1
    c[f"{mode}/sign/" + ("negative" if x < 0 else "positive" if x > 0 else "zero")] += 1
    if e.program:
        c.update(
            repeat=len(set(digits)) < len(digits),
            internal="0" in digits[1:-1],
            boundary=abs(x) in {10**k + t for t in (-1, 0, 1) for k in range(1, 5)},
        )
        for op, lhs, rhs in arithmetic(e):
            # Signed add/sub reduce to a sum or absolute difference of magnitudes.
            if op in (2, 3):
                a, b = sorted((abs(lhs), abs(rhs)), reverse=True)
                added = (lhs >= 0) == ((rhs if op == 2 else -rhs) >= 0)
                if added:
                    c["carry"] += any((a % p + b % p) >= p for p in (10, 100, 1000, 10000))
                else:
                    c["borrow"] += any((a % p) < (b % p) for p in (10, 100, 1000, 10000))
        c["length/" + str(len(e.program))] += 1
    return c


def prepare(cfg, tok, engine, guard, practice=960, probe=240, *, collect=None):
    from .routing import Audit

    if min(probe, practice) <= 0 or practice % 240 or probe % 240:
        raise ValueError("incomplete factorial blocks")
    from cahokia.iii.protocol import Review, panel

    excluded = set()
    for source in ("development", "transfer"):
        guard()
        for p in panel(cfg, tok, engine, Review(split=source)):
            excluded.update(identities(p.events))
    by_split = {}
    seen = set()
    blocks = {}
    routing = Audit()
    for split, n in (("probe", probe), ("practice", practice)):
        blocked = excluded | blocks.get("probe", set())
        cases = {}
        keys = set()
        for family in FAMILIES:
            totals = Counter()
            rejected = Counter()
            order_ids = []
            values = Counter()
            for i in range(n):
                if i % 16 == 0:
                    guard()
                d, rows, retry = examples(
                    cfg,
                    tok,
                    engine,
                    family,
                    split,
                    i,
                    blocked=blocked,
                    seen=seen,
                )
                if split == "probe" and collect is not None:
                    collect(family, i, rows)
                rejected.update(retry)
                events = [r.event for r in rows]
                seen.update(fingerprint(e.text) for e in events)
                keys.update(identities(events))
                order_ids.append(fingerprint((d, [asdict(r) for r in rows])))
                totals[f"depth/{d}"] += 1
                totals[f"clock/{rows[0].event.clock.availability}"] += 1
                for row in rows:
                    totals.update(traits(row.event))
                    totals.update(row.counts)
                    values[row.event.answer] += 1
                    if family == "choice" and split == "practice":
                        routing.observe(row, True)
            if (
                totals["rows"] != 4 * n
                or totals["depth/2"] != n // 2
                or any(totals[f"depth/{d}"] != n // 4 for d in (1, 3))
            ):
                raise ArithmeticError("candidate lost a root or depth")
            cases[family] = dict(
                roots=n,
                order=fingerprint(order_ids),
                exposure=totals,
                retry=rejected,
                distinct_answers=len(values),
                max_frequency=max(values.values()),
            )
        blocks[split] = keys
        by_split[split] = dict(families=cases, pairs=len(keys))
    if blocks["probe"] & blocks["practice"] or len(seen) != (probe + practice) * 4 * len(
        FAMILIES
    ):
        raise ValueError("prospective split collision")
    # Replay the frozen probe; the probe never trains a lexical predictor.
    checked = set()
    ids = []
    for i in range(probe):
        if i % 16 == 0:
            guard()
        d, rows, _ = examples(
            cfg, tok, engine, "choice", "probe", i, seen=checked, blocked=excluded
        )
        ids.append(fingerprint((d, [asdict(r) for r in rows])))
        for row in rows:
            checked.add(fingerprint(row.event.text))
            routing.observe(row, False)
    if fingerprint(ids) != by_split["probe"]["families"]["choice"]["order"]:
        raise ArithmeticError("routing probe replay changed")
    return dict(
        version=VERSION,
        realized=by_split,
        prompts=len(seen),
        overlap=len(blocks["probe"] & blocks["practice"]),
        excluded=len(excluded),
        registered_overlap=len(excluded & (blocks["probe"] | blocks["practice"])),
        choice=routing.result(),
    )
