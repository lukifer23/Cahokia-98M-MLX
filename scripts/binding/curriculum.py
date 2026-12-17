"""Change whole semantic contrasts inside the original elementary event slots."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

from cahokia.iii.batch import Batch, RejectGroup, encode
from cahokia.iii.config import fingerprint
from cahokia.iii.events import Event, reference, statement
from cahokia.iii.execution import Clock
from cahokia.iii.schedule import balanced, depth, rng
from scripts.confluence.practice import safe
from scripts.confluence_next import identifiers, visible
from scripts.retention import curriculum as prior

VERSION = "elementary-binding-v1"
FIRST, STOP = 1253, 4812
UNCHANGED = ("edit", "copy", "echo", "register", "visible")


@dataclass(frozen=True)
class Assignment:
    family: str
    world: int
    count: int
    variant: int


@lru_cache(maxsize=1)
def assignments():
    """Allocate *complete* worlds. Omitted slots retain the exact control generator."""
    available = defaultdict(list)
    multiply = set()
    for i in range(FIRST, STOP):
        for f, j in prior.placements(i):
            available[f].append(j)
            if f == "action" and i % 100 // 4 in (0, 10, 20):
                multiply.add(j)
    result = {}

    def assign(f, sizes, slots):
        if sum(sizes) != len(slots) or len(set(slots)) != len(slots):
            raise ValueError("partial world")
        at = 0
        for w, size in enumerate(sizes):
            # Group order is independent of the shuffled depth, never of the examples.
            order = list(range(size))
            rng(VERSION, f, "presentation", w).shuffle(order)
            for variant in order:
                result[f, slots[at]] = Assignment(f, w, size, variant)
                at += 1

    # Each 60 slots hold eight 2-key worlds, two with both directions and
    # one 3-key world with an irrelevant revision. The final 48 omit the triad.
    pair = [4] * 8 + [8, 8]
    assign("records", (pair + [12]) * 23 + pair, available["records"])
    assign("conditional", [2] * 712, available["conditional"])
    thresholds = [j for j in available["time"] if j % 25 < 23]
    assign("time", [2] * 394, thresholds)
    for f, size in (("binding", 3), ("action", 2), ("invariance", 2), ("contrast", 2)):
        slots = available[f]
        chosen = []
        for at in range(0, len(slots) - size + 1, size):
            part = slots[at : at + size]
            # Keep a broad sample of the old phrasing, every old same-key and
            # equal-value action, and every scheduled multiplication guarantee.
            if at // size % (4 if f == "binding" else 3) == 2:
                continue
            if f == "action" and any(j in multiply or j % 13 == 1 or j % 19 == 8 for j in part):
                continue
            chosen.extend(part)
        assign(f, [size] * (len(chosen) // size), chosen)
    return result


def records(w, size, keys, values, emit, verb):
    """Two permutations crossed with each possible revision and ordered queries."""
    n = 3 if size == 12 else 2
    a, b = keys[:2]
    new = values[-1]
    for j in range(size):
        mode, q = divmod(j, n * 2)
        change, swap = divmod(q, 2)
        order = [swap, 1 - swap]
        if n == 3:
            order.insert(w % 3, 2)
        changed = keys[change]
        initial = prior.facts(keys, values, order)
        edit = (
            f". {changed} is now {new}",
            f"; now {changed}={new}",
            f". Set {changed}={new}",
            f". {changed} is now {new}",
        )[w % 4]
        prefix = f"{initial}{edit}. {verb} "
        originals = dict(zip(keys[:n], values[:n], strict=True))
        live = dict(originals, **{changed: new})
        slots = {keys[t]: i for i, t in enumerate(order)}
        slots[changed] = n
        group = []
        for i, key in enumerate((a, b)):
            label = "original" if mode else ("latest" if w % 3 else "current")
            group.append(
                emit(
                    j,
                    "read" + str(i),
                    prefix + label + " " + key + ".",
                    (originals if mode else live)[key],
                )
            )
        for op, member in ((2, "sum"), (3, "difference")):
            reverse = mode ^ ((w >> (op - 2)) & 1)
            left, right = (b, a) if reverse else (a, b)
            if op == 2 and n == 2 and not mode and w % 5 != 4:
                # Unnamed sums follow the order of the two original declarations.
                # A display reversal swaps the order, *never* the two semantic inputs.
                left, right = (keys[t] for t in order)
                request = "current sum"
            else:
                expression = statement(op, left, right)
                request = (
                    f"current {expression}" if w % 4 != 2 else f"{expression} using current values"
                )
            group.append(
                emit(
                    j,
                    member,
                    prefix + request + ".",
                    reference(op, live[left], live[right]),
                    ((op, slots[left], slots[right]),),
                )
            )
        yield tuple(group)


def binding(w, keys, values, emit, verb):
    a, b, _ = keys
    new = values[3]
    for j in range(3):
        order = [(i + j) % 3 for i in range(3)]
        display = prior.facts(keys, values, order)
        if w % 3 != 2:
            group = [
                emit(j, str(k), f"{display}. {verb} {key}.", values[k])
                for k, key in enumerate(keys)
            ]
            change = w % 2
            key = change if j == 0 else (change + j) % 3
            prefix = f"{display}; now {keys[change]}={new}. {verb}"
            group.append(
                emit(
                    j,
                    "revision",
                    f"{prefix} current {keys[key]}.",
                    new if key == change else values[key],
                )
            )
        else:
            # Ask exactly the same four questions when the revision becomes irrelevant.
            display = prior.facts(keys, values, (0, 1, 2))
            prefix = f"{display}. {keys[j]} is now {new}. {verb}"
            group = [
                emit(
                    j,
                    f"{which}-{k}",
                    f"{prefix} {which} {key}.",
                    new if which == "current" and k == j else values[k],
                )
                for which in ("current", "original")
                for k, key in enumerate((a, b))
            ]
        yield tuple(group)


def conditional(w, r, keys, values, emit, verb):
    """Cross predicate polarity and branch order, then change just the flag."""
    x, y, flag = keys
    order = (w % 2, 1 - w % 2)
    facts = prior.facts(keys, values, order)
    if w % 5 == 0:
        facts += f"; memo {values[3]}"
    if w % 4 == 3:
        threshold = r.randint(-9, 9)
        comparisons = ((f"below {threshold}", False), (f"at least {threshold}", True))
        flags = (threshold - 1, threshold)
    else:
        threshold = 0
        comparisons = (("negative", False), ("positive", True))
        v = 1 if w % 4 != 2 else r.randrange(2, 10)
        flags = (-v, v)
    if w % 3 == 0:
        flags = flags[::-1]
    for j, value in enumerate(flags):
        group = []
        for k, (test, high) in enumerate(comparisons):
            for swap in (0, 1):
                yes, no = (y, x) if swap else (x, y)
                winner = swap if ((value >= threshold) == high) else 1 - swap
                text = (
                    f"{facts}. If {flag} is {test} pick {yes} else {no}. "
                    f"{flag}={value}. {verb} value."
                )
                group.append(emit(j, f"{k}-{swap}", text, values[winner]))
        yield tuple(group)


def routes(f, w, r, keys, values, emit, verb, c):
    """Keep the same operands for retrieval, calculation and inactive arithmetic."""
    n = 2 if f == "invariance" or w % 3 else 3
    order = r.sample(range(n), n)
    display = prior.facts(keys, values, order)
    a, b = keys[:2]
    code = balanced((2, 3, 4), w, VERSION, f, "operation")
    if f == "invariance":
        utc, age = r.randrange(1700000000, 1900000000), r.randint(1, 85000)
        for j in range(2):
            query = statement(code, a, b) if j else a
            answer = reference(code, *values[:2]) if j else values[0]
            tape = ((code, order.index(0), order.index(1)),) if j else ()
            yield tuple(
                emit(
                    j,
                    str(t),
                    f"{display}. {verb} {query}.",
                    answer,
                    tape,
                    time=Clock(utc if t & 2 else None, age if t & 1 else None, c.event),
                )
                for t in range(4)
            )
        return
    for j in range(2):
        if f == "contrast":
            # Both quote the expression. The request selects its value or an input.
            lhs, rhs = j, 1 - j
            quote = statement(code, keys[lhs], keys[rhs])
            stem = f"{display}. For '{quote}', {verb.lower()} "
            v = reference(code, values[lhs], values[rhs])
            calc, read = stem + "the result.", stem + f"only {keys[lhs]}."
            if w % 2:
                calc = f"{display}. Ignore '{keys[lhs]}'. {verb} {quote}."
                read = f"{display}. Ignore '{quote}'. {verb} {keys[lhs]}."
            yield (
                emit(j, "compute", calc, v, ((code, order.index(lhs), order.index(rhs)),)),
                emit(j, "input", read, values[lhs]),
                emit(j, "ignore", f"{display}. Ignore '{quote}'. {verb} {keys[rhs]}.", values[rhs]),
                emit(j, "mention", stem + "the first key.", keys[lhs]),
            )
            continue
        shown = order if not j else order[::-1]
        prefix = prior.facts(keys, values, shown) + f". {verb} "
        group = []
        for k, op in enumerate((3, 4 if w % 3 == 0 else 2)):
            x, y = keys[k], keys[1 - k]
            expr = statement(op, x, y)
            read = x if w % 4 else f"only {x} from '{expr}'"
            group.append(emit(j, "get" + str(k), prefix + read + ".", values[k]))
            group.append(
                emit(
                    j,
                    "use" + str(k),
                    prefix + expr + ".",
                    reference(op, values[k], values[1 - k]),
                    ((op, shown.index(k), shown.index(1 - k)),),
                )
            )
        yield tuple(group)


def render(seed, family, world, size, attempt):
    f, w = family, world
    r = rng(seed, VERSION, f, w, attempt)
    keys = r.sample(identifiers.vocabulary(seed, f, w), 3)
    values = r.sample(range(-83, 84), 4)
    verb = r.choice(("Give", "Find"))
    c = visible.clock(
        rng(seed, VERSION, "clock", f, w), balanced(range(4), w, seed, VERSION, "available", f)
    )
    roots = [fingerprint([VERSION, seed, f, w, attempt, j]) for j in range(size)]

    def emit(j, name, text, value, tape=(), *, time=c):
        return Event(roots[j], f, name, text, time, str(value), tape)

    if f == "records":
        return tuple(records(w, size, keys, values, emit, verb))
    if f == "binding":
        return tuple(binding(w, keys, values, emit, verb))
    if f == "conditional":
        return tuple(conditional(w, r, keys, values, emit, verb))
    if f == "time":
        threshold = balanced((5, 30, 60, 600, 3600, 43200), w, seed, VERSION, "age") + r.randrange(
            5
        )
        names = ("before", "equal", "after", "missing")
        times = (threshold - 1, threshold, threshold + 1, None)
        return tuple(
            tuple(
                emit(
                    j,
                    name,
                    f"{verb} yes if elapsed seconds are {direction} {threshold}, no otherwise; unknown if missing.",
                    "unknown"
                    if age is None
                    else ("yes" if (age < threshold) == (j == 0) else "no"),
                    time=Clock(c.utc, age, c.event),
                )
                for name, age in zip(names, times, strict=True)
            )
            for j, direction in enumerate(("below", "at least"))
        )
    return tuple(routes(f, w, r, keys, values, emit, verb, c))


def admit(groups, size, tok, engine, length, blocked, forbidden):
    if len(groups) != size or len({e.root for g in groups for e in g}) != size:
        raise ValueError("incomplete set of contrasts")
    for g in groups:
        if len(g) != 4 or len({e.member for e in g}) != 4 or len({e.root for e in g}) != 1:
            raise ValueError("invalid four-member contrast")
        for e in g:
            if fingerprint(e.text) in forbidden:
                raise RejectGroup("prompt")
            if not safe(e, blocked):
                raise RejectGroup("reserved")
    return tuple(tuple(encode(e, tok, engine, length) for e in g) for g in groups)


class Stream:
    """One bounded deterministic cache per corpus and exclusion set."""

    def __init__(self, cfg, tokenizer, engine, reserved):
        self.cfg, self.tok, self.engine = cfg, tokenizer, engine
        self.blocked = set(map(tuple, reserved["blocked"]))
        self.forbidden = set(reserved["forbidden"])
        self.bundle = lru_cache(maxsize=48)(self._bundle)

    def _bundle(self, f, w, n, q):
        failures = Counter()
        for retry in range(256):
            try:
                if n == 1:
                    groups = (tuple(prior.group_events(self.cfg.seed, f, w, q, retry)),)
                else:
                    groups = render(self.cfg.seed, f, w, n, retry)
                part = admit(
                    groups,
                    n,
                    self.tok,
                    self.engine,
                    self.cfg.training.event_length,
                    self.blocked,
                    self.forbidden,
                )
                return part, failures
            except RejectGroup as exc:
                failures[f + "/" + str(exc)] += 1
        raise ArithmeticError(f"cannot replenish {f} world {w}")

    def batch(self, index):
        if not FIRST <= index < STOP:
            raise ValueError("outside matched event schedule")
        rows = []
        retries = Counter()
        for f, j in prior.placements(index):
            spec = assignments().get((f, j))
            if spec is None:
                parts, rejects = self.bundle(f, j, 1, index % 100 // 4)
                k = 0
            else:
                parts, rejects = self.bundle(f, spec.world, spec.count, None)
                k = spec.variant
            # Charge one rejected world once across all of its scheduled contrasts.
            if k == 0:
                retries.update(rejects)
            rows.extend(parts[k])
        rng(self.cfg.seed, prior.VERSION, "shuffle", index).shuffle(rows)
        return Batch(depth(self.cfg, 1, "event", index), tuple(rows), dict(retries))
