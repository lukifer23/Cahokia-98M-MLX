"""Cross queries with display permutations, never select rows using model predictions."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations, permutations, product
import re

from cahokia.iii.batch import encode, operands, protected
from cahokia.iii.config import CALL, TURN, canonical, fingerprint
from cahokia.iii.events import Event, NAMES, decomposition, withheld
from cahokia.iii.execution import Clock
from cahokia.iii.schedule import rng
from cahokia.iii.tokenizer import prompt_ids
from scripts.iii_foundation.binding import _available, panel, verify_action
from scripts.iii_analysis.curriculum import identities
from scripts.iii_analysis.pointer import ends

VERSION = "iii-operand-probe-v1"
NEW = ("coral", "quartz", "sable", "wren", "pearl", "slate", "dawn", "brook")
FIT = ("haze", "clay", "mist", "lake", "opal", "fernwood", "cloud", "flint")


# Roles refer to identities in an unordered fact group, not the displayed positions.
@dataclass(frozen=True)
class Row:
    event: Event
    order: tuple
    roles: tuple

    @property
    def n(self):
        return len(self.order)

    @property
    def labels(self):
        return tuple(self.order.index(i) for i in self.roles)


def edge(a, b):
    return min(a, b), max(a, b)


def eligible(v):
    return len({a - b for a, b in permutations(v, 2)}) == len(v) * (len(v) - 1) and all(
        a
        and b
        and a != -b
        and a != 2 * b
        and b != 2 * a
        and not withheld(a + b)
        and not withheld(a - b)
        for a, b in combinations(v, 2)
    )


def draw(pool, n, count, r, *, lower=0, upper=83):
    """Edge-disjoint arithmetic. No independent units share even a reversed target pair."""
    by_first = defaultdict(set)
    for a, b in sorted(pool):
        if max(abs(a), abs(b)) <= upper:
            by_first[a].add(b)
    candidates = []
    for a, neighbors in by_first.items():
        for b in sorted(neighbors):
            for values in (
                [(a, b)]
                if n == 2
                else [(a, b, c) for c in sorted(neighbors & by_first.get(b, set()))]
            ):
                if max(map(abs, values)) > lower and eligible(values):
                    candidates.append(values)
    r.shuffle(candidates)
    rows = []
    for v in candidates:
        pairs = set(combinations(v, 2))
        if pairs <= pool:
            pool.difference_update(pairs)
            rows.append(r.sample(v, n))
            if len(rows) == count:
                return rows
    raise ValueError(f"exhausted arithmetic inventory for {n} records ({len(rows)} of {count})")


def assign(seed, allowed, prior):
    short = {p for p in allowed if max(map(abs, p)) <= 19}
    free = set(allowed) - set(prior)
    train = {
        p
        for p in combinations(range(-48, 49), 2)
        if decomposition(*p) == "train" and p not in prior and eligible(p)
    }
    if free & train or len(short) != 112 or short - prior:
        raise ValueError("wrong registered arithmetic pool")
    specs = []
    for n in (3, 2):
        r = rng(VERSION, seed, "allocate", n)

        def take(pool, size, low=19, high=48):
            return draw(pool, n, size, r, lower=low, upper=high)

        primary = take(free, 64)
        wide = take(free, 64, 48, 83)
        extra = {}
        if n == 3:
            # For one fixed query per group only change the third, irrelevant number.
            for i, (a, b, c) in enumerate(primary):
                options = [
                    z
                    for z in range(-83, 84)
                    if z != c and edge(a, z) in free and edge(b, z) in free and eligible((a, b, z))
                ]
                if options:
                    z = r.choice(options)
                    extra[i] = [a, b, z]
                    free.difference_update({edge(a, z), edge(b, z)})
        for split, values in [
            ("test", primary),
            ("validation", take(free, 16, 0, 83)),
            ("fit", take(train, 96)),
            ("short", take(short, 64, 0, 19) if n == 2 else []),
        ]:
            cells = list(product(range(4), range(2))) * (len(values) // 8)
            r.shuffle(cells)
            for i, (v, (mask, style)) in enumerate(zip(values, cells, strict=True)):
                c = Clock(
                    r.randrange(1700000000, 1900000000) if mask & 2 else None,
                    r.randint(1, 85000) if mask & 1 else None,
                    r.randrange(1000),
                )
                specs.append(
                    dict(
                        root=fingerprint([VERSION, seed, n, split, i]),
                        split=split,
                        values=v,
                        names=r.sample(NAMES["train"], n),
                        alternate=r.sample(FIT if split == "fit" else NEW, n),
                        style=style,
                        clock=asdict(c),
                        wide=wide[i] if split == "test" else None,
                        extra=extra.get(i) if split == "test" else None,
                    )
                )
    return specs


def rows(spec, condition="base", *, controls=True):
    n = len(spec["values"])
    ids = tuple(range(n))
    names = spec["alternate" if condition == "names" else "names"]
    v = spec[condition if condition in ("wide", "extra") else "values"]
    clock = Clock(**spec["clock"])
    if condition == "time":
        clock = Clock(
            None if clock.utc is not None else 1760123456,
            None if clock.elapsed is not None else 271,
            clock.event,
        )
    for d, order in enumerate(permutations(ids)):
        facts = "; ".join(f"{names[j]}={v[j]}" for j in order)
        prefix = f"{facts}. Find " if spec["style"] else f"Give from {facts}; "

        def make(op, a, b):
            word = "plus" if op == 2 else ("reduced by" if condition == "wording" else "minus")
            text = prefix + names[a] + (f" {word} {names[b]}" if op else "") + "."
            roles = (a, b) if op else (a,)
            value = v[a] + (v[b] if op == 2 else -v[b] if op else 0)
            tape = ((op, order.index(a), order.index(b)),) if op else ()
            e = Event(
                spec["root"],
                "action",
                f"{condition}/{d}/{op}/{a}/{b}",
                text,
                clock,
                str(value),
                tape,
            )
            return Row(e, order, roles)

        if condition == "extra":
            yield make(3, 0, 1)
            continue
        for a, b in permutations(ids, 2):
            yield make(3, a, b)
        if controls and condition == "base":
            for a in ids:
                yield make(0, a, a)
            if d == 0:
                for a, b in permutations(ids, 2):
                    yield make(2, a, b)
                for a in ids:
                    yield make(3, a, a)


def conditions(spec):
    yield "base"
    if spec["split"] in ("test", "fit"):
        yield "names"
    if spec["split"] == "test":
        yield from ("wording", "wide", "time")
        if spec["extra"]:
            yield "extra"


def oracle_positions(tok, text):
    """For audit and oracle probes only. Never used as learned pointer inputs."""
    enc = tok.encode(text, add_special_tokens=False)

    def at(m):
        idx = [i + 1 for i, (a, b) in enumerate(enc.offsets) if a < m.end() and b > m.start()]
        if not idx or enc.offsets[idx[-1] - 1][1] != m.end():
            raise ValueError("ambiguous key span")
        return idx[-1]

    fields = list(re.finditer("[a-z]+(?==)", text))
    keys = [at(m) for m in fields]
    query = [
        at(m)
        for m in re.finditer(r"\b[a-z]+\b", text)
        if m.start() > fields[-1].end() and m[0] in {f[0] for f in fields}
    ]
    return keys, query


def validate(row, cfg, tok, engine, split):
    e = row.event
    ex = encode(e, tok, engine, cfg.training.event_length)
    if len(row.roles) == 2 and row.roles[0] == row.roles[1]:
        # The registered validator deliberately rejects repeated references.
        name = e.text.removesuffix(".").split(" minus ")[1]
        keys = re.findall(r"([a-z]+)=", e.text)
        j = keys.index(name)
        if (
            not e.text.endswith(f" {name} minus {name}.")
            or e.answer != "0"
            or e.program != ((3, j, j),)
            or ex.fields[:2] != [(3, j, j), (0, -1, -1)]
        ):
            raise ValueError("invalid repeated reference")
    else:
        verify_action(ex, tok)
    pos = ends(tok, e.text)
    keys, q = oracle_positions(tok, e.text)
    prompt = prompt_ids(tok, e.text)
    if (
        len(pos) != row.n
        or len(keys) != row.n
        or len(q) != len(row.roles)
        or not all(k < v < q[0] for k, v in zip(keys, pos, strict=True))
        or len(set(operands(e))) != row.n
        or ex.y[ex.decision + sum(ex.mask) - 1] != TURN
        or (e.required and (ex.x[len(prompt)] != CALL or row.labels != e.program[0][1:]))
        or (e.required and len(set(row.roles)) == 2 and protected(e) != (split != "fit"))
    ):
        raise ValueError("causal or arithmetic alignment error")
    return prompt


def assemble(cfg, tok, engine, displays, previous, guard):
    allowed = set(_available(cfg, tok, engine))
    prior = set()
    history = set()
    for group in [*[p.events for _, p in panel(cfg, tok, engine)], *displays, *previous]:
        prior.update(identities(group))
        history.update(e.text for e in group)
    specs = assign(cfg.seed, allowed, prior)
    seen = set()
    unique = set()
    counts = Counter()
    h = sha256()
    for s in specs:
        guard()
        n = len(s["values"])
        split = s["split"]
        for vs in [s["values"], s["wide"]]:
            if vs:
                pairs = {edge(*p) for p in combinations(vs, 2)}
                if pairs & unique or (split != "short" and pairs & prior):
                    raise ValueError("repeated arithmetic")
                unique.update(pairs)
        for attempt in range(128):
            if not any(
                row.event.text in history for cond in conditions(s) for row in rows(s, cond)
            ):
                break
            r = rng(s["root"], attempt)
            s["names"] = r.sample(NAMES["train"], n)
        else:
            raise ValueError("cannot replenish independently named facts")
        for condition in conditions(s):
            for row in rows(s, condition):
                prompt = validate(row, cfg, tok, engine, split)
                e = row.event
                identity = fingerprint([prompt, e.clock.features()])
                # Direct prompts do not specify a pair. Ensure independent facts,
                # and explicitly reject previously seen diagnostic questions.
                if identity in seen or e.text in history:
                    raise ValueError("duplicate prompt")
                seen.add(identity)
                h.update(canonical([asdict(row), prompt]))
                counts[f"{split}/{condition}/{n}"] += 1
    return dict(
        specs=specs,
        inventory=dict(
            allowed=len(allowed),
            prior=len(allowed & prior),
            short=112,
            rows=len(seen),
            distribution=counts,
        ),
        digest=h.hexdigest(),
    )
