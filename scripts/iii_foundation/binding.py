"""Private, deterministic foundation diagnostics outside the registered III source set."""

from itertools import combinations
import re

from cahokia.iii.batch import arithmetic, encode, group, operands, protected
from cahokia.iii.config import CALL, END, PAD, SIGN, SLOTS, TURN, fingerprint
from cahokia.iii.events import Event, NAMES, decomposition, withheld
from cahokia.iii.execution import Clock
from cahokia.iii.protocol import ROOTS, Review, arrange
from cahokia.iii.schedule import FAMILIES, rng
from cahokia.iii.tokenizer import answer_ids, prompt_ids

VERSION = "iii-binding-v1"
CONDITIONS = ("familiar", "names", "wording", "range", "distractor")
NEW_KEYS = ("jade", "dune", "wave", "fernwood", "opal", "mist")
DIAGNOSTIC = Review(roots=1)  # Generation settings only. Never a promotion review.


def verify_action(ex, tok):
    """Parse the user-visible assignments independently of the scenario builder."""
    e = ex.event
    facts = re.findall(r"\b([a-z]+)=(-?[0-9]+)", e.text)
    keys = [k for k, _ in facts]
    values = tuple(int(v) for _, v in facts)
    if len(keys) not in (2, 3) or len(set(keys)) != len(keys) or values != operands(e):
        raise ValueError("ambiguous record positions")
    query = re.split(r"\. Find |; (?![a-z]+=)", e.text)[-1]
    query = query.removesuffix(" Ignore the word minus.")
    match = re.fullmatch(r"([a-z]+)(?: (minus|reduced by|plus) ([a-z]+))?\.", query)
    if not match:
        raise ValueError("unexpected action syntax")
    left, symbol, right = match.groups()
    a = keys.index(left)
    value, tape, roles = values[a], (), []
    fields = [(-1, -1, -1)] * SLOTS
    prompt = prompt_ids(tok, e.text)
    if symbol:
        b = keys.index(right)
        if a == b:
            raise ValueError("this contrast needs distinct input positions")
        fields[0] = (2 if symbol == "plus" else 3, a, b)
        fields[1] = (0, -1, -1)
        tape = (fields[0],)
        value += values[b] if symbol == "plus" else -values[b]
        roles = ([SIGN] if value < 0 else []) + list(reversed(range(len(str(abs(value)))))) + [END]
    target = str(value)
    labels = answer_ids(tok, target)
    start = len(prompt) - 1
    expected = ([CALL] if symbol else []) + labels
    if (
        not len(ex.x) == len(ex.y) == len(ex.roles) == len(ex.mask)
        or e.program != tape
        or e.answer != target
        or e.supplied
        or ex.fields != fields
        or labels[-1] != TURN
        or tok.decode(labels[:-1]) != target
        or ex.decision != start
        or ex.position != (len(prompt) if symbol else -1)
        or ex.x != (prompt + expected[:-1] + [PAD] * (len(ex.x) - start - len(expected)))
        or ex.y != (prompt[1:] + expected + [PAD] * (len(ex.y) - start - len(expected)))
        or [v for v, active in zip(ex.y, ex.mask, strict=True) if active] != expected
        or ex.mask != [start <= i < start + len(expected) for i in range(len(ex.mask))]
        or ex.roles
        != [
            roles[i - len(prompt)] if 0 <= i - len(prompt) < len(roles) else -1
            for i in range(len(ex.roles))
        ]
    ):
        raise ValueError("action text, fields or causal labels disagree")


def _available(config, tok, engine):
    # The global holdout covers resolved arithmetic across every training family.
    excluded = set()
    for split in ("development", "transfer"):
        for family in FAMILIES:
            for index in range(ROOTS):
                examples, _ = group(config, tok, engine, split, family, index)
                for ex in examples:
                    for _, a, b in arithmetic(ex.event):
                        excluded.add(tuple(sorted((a, b))))
    return [
        (a, b)
        for a, b in combinations(range(-83, 84), 2)
        if (a, b) not in excluded
        and decomposition(a, b) != "train"
        and a
        and b
        and a != -b
        and a != 2 * b
        and b != 2 * a
        and not withheld(b - a)
    ]


def _pairs(config, tok, engine):
    pairs = _available(config, tok, engine)
    rng(config.seed, VERSION, "pairs").shuffle(pairs)
    base = [pair for pair in pairs if max(map(abs, pair)) <= 19]
    wide = [pair for pair in pairs if max(map(abs, pair)) > 19]
    chosen = []
    for a, b in base:
        extended = next((p for p in wide if p[1] - p[0] == b - a), None)
        if extended:
            wide.remove(extended)
            chosen.append(((a, b), extended))
            if len(chosen) == ROOTS:
                return chosen
    raise ValueError("insufficient independent arithmetic pairs")


def _rows(root, facts, names, style, clock, condition, index):
    records = "; ".join(f"{k}={v}" for k, v in facts)
    prefix = f"{records}. Find " if style else f"Give from {records}; "
    op = "reduced by" if condition == "wording" else "minus"
    suffix = " Ignore the word minus." if condition == "wording" else ""
    addresses = {name: i for i, (name, _) in enumerate(facts)}
    for i in (0, 1):
        x, y = names[i], names[1 - i]
        a, b = addresses[x], addresses[y]
        v, w = facts[a][1], facts[b][1]
        yield Event(
            root, "binding_order", f"{index}-get{i}", prefix + x + "." + suffix, clock, str(v)
        )
        yield Event(
            root,
            "binding_order",
            f"{index}-sub{i}",
            prefix + f"{x} {op} {y}.",
            clock,
            str(v - w),
            ((3, a, b),),
        )


def panel(config, tok, engine):
    """64 underlying roots. All five conditions and both display orders stay paired."""
    cells = [(i, j, k) for i in range(4) for j in range(2) for k in range(2)] * 4
    rng(config.seed, VERSION, "cells").shuffle(cells)
    used = set()
    for i, (small, large) in enumerate(_pairs(config, tok, engine)):
        state, style, swap = cells[i]
        r = rng(config.seed, VERSION, "clock", i)
        clock = Clock(
            r.randrange(1700000000, 1900000000) if state & 2 else None,
            r.randint(1, 85000) if state & 1 else None,
            r.randrange(1000),
        )
        r = rng(config.seed, VERSION, "facts", i)
        names = r.sample(NAMES["train"], 3)
        alternate = r.sample(NEW_KEYS, 2)
        extra = r.choice(
            [n for n in range(-19, 20) if n and n not in small and abs(n) != small[1] - small[0]]
        )
        root = fingerprint([VERSION, config.seed, i, small, large])
        for condition in CONDITIONS:
            keys = alternate if condition == "names" else names[:2]
            values = large if condition == "range" else small
            ordered = list(zip(keys, values[::-1] if swap else values, strict=True))
            events = []
            for order in (0, 1):
                facts = ordered[::-1] if order else ordered.copy()
                if condition == "distractor":
                    facts.insert(i % 3, (names[2], extra))
                events.extend(_rows(root, facts, keys, style, clock, condition, order))
            for event in events:
                if event.text in used or (event.required and not protected(event)):
                    raise ValueError("overlap or unreserved subtraction")
                used.add(event.text)
                verify_action(encode(event, tok, engine, config.training.event_length), tok)
            plan = arrange(config, DIAGNOSTIC, "binding_order", i, tuple(events))
            yield condition, plan
