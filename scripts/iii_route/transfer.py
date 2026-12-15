"""Replay the exact practice subset and change one factor at a time on fresh facts."""

from dataclasses import asdict, replace
from itertools import product
import re

from cahokia.iii.admission import run_path
from cahokia.iii.batch import RejectGroup, encode, event_batch, operands
from cahokia.iii.config import CALL, TURN, fingerprint
from cahokia.iii.execution import Clock
from cahokia.iii.schedule import rng
from scripts.iii_analysis.curriculum import KEYS, identities
from scripts.iii_foundation.binding import panel as binding_panel
from scripts.iii_foundation.curriculum import example_id
from scripts.iii_pair.exposure import prior_contexts
from .practice import apply, held_out, render, shape

VERSION = "iii-choice-fit-v1"
SIZES = dict(practiced=128, fresh=64, names=64, wording=64, distractor=64)
DIRECTIVES = (("Use", "Skip"), ("Return", "Ignore"), ("I need", "I do not need"))
NEW = (("Report", "Disregard"), ("Keep", "Leave out"))


def validate(rows):
    """Read back record order, requested clauses, tape addresses and supervised decisions."""
    if len(rows) != 4 or len({r.event.text for r in rows}) != 4:
        raise ValueError("incomplete choice root")
    first = rows[0].event
    display = first.text.split(". ")[0]
    facts = dict(field.split("=") for field in display.split("; "))
    a, b = list(facts)[:2]
    op, u, v = rows[1].event.program[0]
    if op not in (2, 3) or sorted((u, v)) != [0, 1]:
        raise ValueError("wrong choice operands")
    x, y = (a, b)[u], (a, b)[v]
    value = int(facts[x]) + (1 if op == 2 else -1) * int(facts[y])
    tasks = (
        (f"{x} plus {y}", f"the sum of {x} and {y}")
        if op == 2
        else (f"{x} minus {y}", f"{x} reduced by {y}")
    )
    direct = [
        (prefix + k, facts[k])
        for k in (a, b)
        for prefix in ("the reading for ", "the value of ", "the entry named ")
    ]
    for j, row in enumerate(rows):
        e = row.event
        call = bool(j % 2)
        fields, left, right = e.text.removesuffix(".").split(". ")
        task, get = (left, right) if j < 2 else (right, left)
        if not any(
            (task, get) == (frm + " " + t, to + " " + d)
            for take, drop in (*DIRECTIVES, *NEW)
            for frm, to in [(take, drop) if call else (drop, take)]
            for t in tasks
            for d, n in direct
            if n == first.answer
        ):
            raise ValueError("requested action disagrees with facts")
        if (
            fields != display
            or e.root != first.root
            or e.clock != first.clock
            or e.member != str(j)
            or e.answer != (str(value) if call else first.answer)
            or e.program != (((op, u, v),) if call else ())
            or (row.y[row.decision] == CALL) != call
            or not row.mask[row.decision]
            or row.y[row.decision + sum(row.mask) - 1] != TURN
        ):
            raise ValueError("invalid labels, order or tape")
        if call and (
            rows[j - 1].decision != row.decision
            or first.answer == e.answer
            or shape(first) != shape(e)
            or sorted(rows[j - 1].event.text.split()) != sorted(e.text.split())
        ):
            raise ValueError("unmatched pair")


def variants(cfg, tok, engine, rows, index):
    """Keep active clause content, address, result, clock and both orders paired."""
    r = rng(VERSION, cfg.seed, "variants", index)
    display = rows[0].event.text.split(". ")[0]
    names = [field.split("=")[0] for field in display.split("; ")]
    rename = dict(zip(names, r.sample(KEYS["probe"], 2), strict=True))
    extra = r.choice(sorted(set(KEYS["practice"]) - set(names)))
    avoid = {int(q.event.answer) for q in rows} | set(operands(rows[0].event))
    number = r.choice([v for v in range(-19, 20) if v and v not in avoid])
    take, drop = NEW[index % 2]
    out = {"fresh": rows}
    for condition in ("names", "wording", "distractor"):
        result = []
        for j, row in enumerate(rows):
            e = row.event
            if condition == "names":
                text = re.sub(r"\b[a-z]+\b", lambda m: rename.get(m[0], m[0]), e.text)
            elif condition == "wording":
                _, left, right = e.text.split(". ")
                first, second = (take, drop) if j in (1, 2) else (drop, take)

                def swap(clause, new):
                    (old,) = [
                        word
                        for pair in DIRECTIVES
                        for word in pair
                        if clause.startswith(word + " ")
                    ]
                    return new + clause[len(old) :]

                text = f"{display}. {swap(left, first)}. {swap(right, second)}"
            else:
                text = e.text.replace(display, f"{display}; {extra}={number}", 1)
            result.append(encode(replace(e, text=text), tok, engine, cfg.training.event_length))
        out[condition] = tuple(result)
    for group in out.values():
        validate(group)
    return out


def fresh(cfg, tok, engine, anchor, forbidden, used, guard):
    cells = list(product((2, 3), range(2), range(4), range(2), range(2)))
    rng(VERSION, cfg.seed, "strata").shuffle(cells)
    for i, (op, cue, width, lhs, repeat) in enumerate(cells):
        r = rng(VERSION, cfg.seed, "time", i)
        availability = (width + 2 * repeat + cue + lhs) % 4
        clock = Clock(
            r.randrange(86400) if availability & 2 else None,
            r.randrange(600) if availability & 1 else None,
            r.randrange(1 << 24),
        )
        origin = replace(anchor, root=fingerprint([VERSION, cfg.seed, i]), clock=clock)
        for attempt in range(4096):
            if attempt % 128 == 0:
                guard()
            try:
                rows = render(cfg, tok, engine, origin, [op, cue, width, attempt])
                pair = identities(row.event for row in rows)
                if rows[1].event.program[0][1] != lhs or pair & forbidden:
                    continue
                groups = variants(cfg, tok, engine, rows, i)
            except RejectGroup:
                continue
            ids = {example_id(q) for group in groups.values() for q in group}
            if len(ids) != 16 or ids & used:
                continue
            forbidden.update(pair)
            used.update(ids)
            yield groups
            break
        else:
            raise ValueError(f"exhausted fresh cell {i}")


def assemble(cfg, tok, engine, parent, prod, frozen, guard):
    used, _ = prior_contexts(cfg, tok, engine, run_path(), parent, prod, guard)
    _, forbidden, previous = held_out(cfg, tok, engine, guard)
    if previous != frozen["summary"]["panel"]:
        raise ValueError("changed historical sample")
    for _, p in binding_panel(cfg, tok, engine):
        forbidden.update(identities(p.events))
    groups = {name: [] for name in SIZES}
    for work in frozen["order"]:
        if work["stream"] != "event":
            continue
        guard()
        index = work["index"]
        original = event_batch(cfg, tok, engine, 0, index)
        edits = frozen["policy"].get(str(index), [])
        changed = apply(cfg, tok, engine, original, edits)
        if original.identity != work["work"][0] or changed.identity != work["work"][2]:
            raise ValueError("practice reconstruction mismatch")
        for batch in (original, changed):
            used.update(example_id(r) for r in batch.examples)
        for slot, _ in sorted(edits):
            rows = changed.examples[4 * slot : 4 * slot + 4]
            validate(rows)
            forbidden.update(identities(q.event for q in rows))
            groups["practiced"].append(rows)
    anchor = groups["practiced"][0][0].event
    for block in fresh(cfg, tok, engine, anchor, forbidden, used, guard):
        for name, rows in block.items():
            groups[name].append(rows)
    if {k: len(v) for k, v in groups.items()} != SIZES or len(
        {g[0].event.root for rows in groups.values() for g in rows}
    ) != 192:
        raise ValueError("wrong root inventory")
    return {k: [[asdict(q.event) for q in rows] for rows in group] for k, group in groups.items()}
