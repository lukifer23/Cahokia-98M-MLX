"""Carrier-independent supervised order and sealed supplemental tests for all auxiliary arms."""

from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import combinations, product
import re

from cahokia.iii.batch import encode, operands
from cahokia.iii.config import canonical, fingerprint, CALL, TURN
from cahokia.iii.events import NAMES
from cahokia.iii.execution import Clock
from cahokia.iii.schedule import rng
from scripts.iii_foundation.binding import _available
from scripts.iii_probe.data import rows, draw, edge, validate
from scripts.iii_analysis.pointer import ends

VERSION = "iii-prefix-selector-v1"
UNSEEN = (
    "ruby",
    "jadeite",
    "gold",
    "basil",
    "lilac",
    "amber",
    "hazel",
    "moss",
    "daisy",
    "cherry",
    "tulip",
    "willow",
)
SEED = 14927
STEPS = 512
BATCH = 96
POINTS = (32, 128, 256, 512)


def new_groups(cfg, tok, engine, manifest):
    allowed = set(_available(cfg, tok, engine))
    # Prior diagnostics exhaust all short edges and use 64 more through the range panel.
    from scripts.iii_foundation.binding import _pairs

    allowed = {p for p in allowed if max(map(abs, p)) > 19}
    allowed.difference_update(wide for _, wide in _pairs(cfg, tok, engine))
    for s in manifest:
        for k in ("values", "extra", "wide"):
            if s[k]:
                allowed.difference_update(edge(a, b) for a, b in combinations(s[k], 2))
    r = rng(VERSION, cfg.seed, "sealed")
    specs = []
    for n in (3, 2):
        base = draw(allowed, n, 64, r, upper=64)
        large = draw(allowed, n, 64, r, lower=64)
        cells = list(product(range(4), range(2))) * 8
        r.shuffle(cells)
        for i, ((mask, style), v, u) in enumerate(zip(cells, base, large, strict=True)):
            clock = Clock(
                r.randrange(1700000000, 1900000000) if mask & 2 else None,
                r.randint(1, 85000) if mask & 1 else None,
                r.randrange(1000),
            )
            specs.append(
                dict(
                    root=fingerprint([VERSION, n, i]),
                    split="fresh",
                    values=v,
                    wide=u,
                    names=r.sample(NAMES["train"], n),
                    alternate=r.sample(UNSEEN, n),
                    style=style,
                    clock=asdict(clock),
                )
            )
    return specs


def variants(s, condition):
    if condition == "renamed_fit":
        s = dict(s, names=s["alternate"])
    elif condition == "reverse_syntax":
        for row in rows(s, controls=False):
            x, y = [s["names"][i] for i in row.roles]
            text = row.event.text.removesuffix(f"{x} minus {y}.") + f"subtract {y} from {x}."
            yield replace(row, event=replace(row.event, text=text))
        return
    alternative = condition in ("names", "wide", "wording")
    for row in rows(s, condition if alternative else "base", controls=not alternative):
        if condition in ("train", "renamed_fit"):
            if row.event.required:
                yield row
        elif condition == "add":
            if row.event.required and row.event.program[0][0] == 2:
                yield row
        elif condition == "same":
            if row.event.required and row.roles[0] == row.roles[1]:
                yield row
        elif condition == "direct":
            if not row.event.required:
                yield row
        elif row.event.required and row.event.program[0][0] == 3 and row.roles[0] != row.roles[1]:
            yield row


def batches(panel):
    # Each arm sees exactly the same indices and one arity per minibatch.
    for n in (2, 3):
        group = [s for s in panel if len(s["values"]) == n]
        for name, split in (
            ("train", "fit"),
            ("validation", "validation"),
            ("short", "short"),
            ("base", "fresh"),
            ("names", "fresh"),
            ("wide", "fresh"),
            ("wording", "fresh"),
            ("reverse_syntax", "fresh"),
            ("add", "fresh"),
            ("same", "fresh"),
            ("direct", "fresh"),
        ):
            selected = [
                r
                for s in group
                if s["split"] == split
                for mode in (("train", "renamed_fit") if name == "train" else (name,))
                for r in variants(s, mode)
            ]
            if selected:
                yield name + str(n), selected


def order(lengths):
    g = rng(VERSION, SEED, "training")
    pools = {n: [] for n in lengths}
    for i in range(STEPS):
        n = (3, 3, 2, 3)[i % 4]
        if len(pools[n]) < BATCH:
            ids = list(range(lengths[n]))
            g.shuffle(ids)
            pools[n].extend(ids)
        yield n, pools[n][:BATCH]
        del pools[n][:BATCH]


def freeze(cfg, tok, engine, probe, guard):
    specs = [s for s in probe["specs"] if s["split"] != "test"]
    more = new_groups(cfg, tok, engine, probe["specs"])
    specs.extend(more)
    seen = set()
    h = sha256()
    counts = {}
    for tag, events in batches(specs):
        stats = Counter()
        for j, row in enumerate(events):
            if j % 128 == 0:
                guard()
            e = row.event
            if tag.startswith("reverse_syntax"):
                fields = re.findall(r"([a-z]+)=(-?[0-9]+)", e.text)
                names = [k for k, v in fields]
                m = re.search(r"subtract ([a-z]+) from ([a-z]+)\.$", e.text)
                right, left = m.groups()
                ex = encode(e, tok, engine, cfg.training.event_length)
                if (
                    row.labels != (names.index(left), names.index(right))
                    or e.program != ((3, *row.labels),)
                    or ex.y[ex.decision] != CALL
                    or ex.y[ex.decision + sum(ex.mask) - 1] != TURN
                    or tuple(int(v) for k, v in fields) != operands(e)
                    or len(ends(tok, e.text)) != row.n
                ):
                    raise ValueError("incorrect reversed semantics")
                prefix = ex.x[: ex.position]
            else:
                prefix = validate(
                    row, cfg, tok, engine, "fit" if tag.startswith("train") else "test"
                )
            if len(prefix) + 1 > 64 or e.text in seen:
                raise ValueError("duplicate or unsupported auxiliary context")
            seen.add(e.text)
            h.update(canonical([tag, asdict(row), prefix]))
            stats.update(
                n=1,
                negative=int(int(e.answer) < 0),
                repeated=int(len(row.roles) > 1 and len(set(row.roles)) == 1),
            )
            stats["width/" + str(len(e.answer.lstrip("-")))] += 1
            if e.required:
                stats["op/" + str(e.program[0][0])] += 1
        counts[tag] = dict(stats)
    stream = list(order({n: counts["train" + str(n)]["n"] for n in (2, 3)}))
    return dict(
        specs=specs,
        digest=h.hexdigest(),
        counts=counts,
        order=fingerprint(stream),
        address_labels=STEPS * BATCH * 2,
        policy=VERSION,
    )
