"""Opt-in prospective action contrast. No registration, worker, weights or cursor writes."""

from collections import Counter
from dataclasses import asdict, replace
import math

from cahokia.iii.batch import check_period, encode, event_batch, operands, period, protected
from cahokia.iii.config import fingerprint
from cahokia.iii.events import withheld
from cahokia.iii.schedule import depth, placements, rate_fraction, rng

from .binding import verify_action

VERSION = "iii-action-reversal-v1"


def _rewrite(examples, op, tok, engine, length):
    root = fingerprint([VERSION, examples[0].event.root, op])
    rows = []
    for ex in examples:
        e = replace(ex.event, root=root)
        if e.required and e.program[0][0] != op:
            _, a, b = e.program[0]
            x, y = operands(e)
            left, right = (x, y) if a == 0 else (y, x)
            word, new = (" plus ", " minus ") if op == 3 else (" minus ", " plus ")
            answer = left - right if op == 3 else left + right
            e = replace(
                e, text=e.text.replace(word, new), answer=str(answer), program=((op, a, b),)
            )
            if protected(e) or withheld(answer):
                raise ValueError("reversal crossed the arithmetic holdout")
        changed = encode(e, tok, engine, length)
        verify_action(changed, tok)
        rows.append(changed)
    return rows


def matched_batches(config, tok, engine, index):
    """Random access by absolute foundation event cursor. Control bytes come from production."""
    if type(index) is not int or index < 0 or config.training.event_rows != 16:
        raise ValueError("invalid event cursor")
    base = event_batch(config, tok, engine, 0, index)
    d = depth(config, 0, "event", index)
    # Each of the four action ordinals occurs once at Fast and Deep and twice at Standard.
    modes = [None, None, 2, 3]
    rng(VERSION, config.seed, index // period(config), d).shuffle(modes)
    rows = list(base.examples)
    for slot, (family, ordinal) in enumerate(placements(config, 0, index)):
        if family != "action":
            continue
        offset = 4 * slot
        block = rows[offset : offset + 4]
        for ex in block:
            verify_action(ex, tok)
        op = modes[ordinal]
        if op is not None:
            rows[offset : offset + 4] = _rewrite(
                block, op, tok, engine, config.training.event_length
            )
    return base, replace(base, examples=tuple(rows))


def example_id(ex):
    # Repeated values on different contexts are intentional. Hidden operands distinguish echoes.
    event = ex.event
    return fingerprint([event.text, asdict(event.clock), event.supplied])


def _measure(batch, counts, values, used):
    for ex in batch.examples:
        key = example_id(ex)
        if key in used:
            raise ValueError("duplicate or consumed context")
        used.add(key)
        e = ex.event
        if e.family != "action" or not e.required:
            continue
        op, a, b = e.program[0]
        if (a, b) not in ((0, 1), (1, 0)):
            raise ValueError("invalid action order")
        n = int(e.answer)
        values[n] += 1
        counts[f"op{op}/first{a}"] += 1
        counts[f"depth{batch.depth}/op{op}"] += 1
        counts[f"width{len(str(abs(n)))}/{'negative' if n < 0 else 'positive'}"] += 1
        counts[f"style{int(e.text.startswith('Give'))}"] += 1
        counts[f"availability{e.clock.availability}"] += 1


def _distribution(counts, values):
    n = values.total()
    return dict(
        counts=dict(counts),
        results=n,
        distinct=len(values),
        most_common=max(values.values()),
        effective=math.exp(-sum(v / n * math.log(v / n) for v in values.values())),
    )


def audit(
    config,
    tok,
    engine,
    cursor,
    total,
    opening,
    *,
    periods=16,
    consumed=frozenset(),
    forbidden=frozenset(),
):
    """Audit both renderings from the same next step. Does not read or fit a model."""
    cursor.validate(config)
    size = period(config)
    if (
        type(opening) is not int
        or opening < 0
        or cursor.stage
        or cursor.event_steps % size
        or type(periods) is not int
        or not 1 <= periods <= 16
        or not cursor.in_band(config, total)
    ):
        raise ValueError("need an eligible aligned foundation cursor and 1–16 periods")
    start = cursor
    work = [[], []]
    counts = [Counter(), Counter()]
    values = [Counter(), Counter()]
    exposure = [Counter(), Counter()]
    used = [set(consumed), set(consumed)]
    order = []
    pair_types = Counter()
    for _ in range(periods):
        tally = [Counter(), Counter()]
        kinds = Counter()
        for _ in range(size * config.training.event_intervals[0]):
            if cursor.at_cap(config, total):
                raise ValueError("comparison crosses the foundation cap")
            stream, index, d = cursor.next(config)
            order.append((stream, index, d, rate_fraction(config, cursor, total, opening=opening)))
            cursor = cursor.applied(config)
            if stream != "event":
                continue
            pair = matched_batches(config, tok, engine, index)
            for arm, batch in enumerate(pair):
                if forbidden and any(
                    fingerprint(x.event.text) in forbidden for x in batch.examples
                ):
                    raise ValueError("diagnostic prompt in prospective exposure")
                work[arm].append(batch.identity)
                tally[arm].update(batch.exposure())
                _measure(batch, counts[arm], values[arm], used[arm])
            for i in range(0, len(pair[1].examples), 4):
                group = pair[1].examples[i : i + 4]
                if group[0].event.family == "action":
                    ops = {x.fields[0][0] for x in group if x.event.required}
                    kinds[d, next(iter(ops)) if len(ops) == 1 else 0] += 1
        for d, unit in ((1, 1), (2, 2), (3, 1)):
            if [kinds[d, k] for k in (0, 2, 3)] != [2 * unit, unit, unit]:
                raise ValueError("bad reversal balance by depth")
        pair_types.update({f"depth{d}/mode{k}": n for (d, k), n in kinds.items()})
        for side, obs in enumerate(tally):
            check_period(0, obs)
            exposure[side].update(obs)
        for key in ("rows", "routing", "calls", "fields", "returns", "op/0/2", "op/0/3", "op/1/0"):
            if tally[0][key] != tally[1][key]:
                raise ValueError("changed matched supervision counts")
    return dict(
        version=VERSION,
        config=config.identity,
        start=asdict(start),
        end=asdict(cursor),
        total=total,
        opening=opening,
        schedule=fingerprint(order),
        modes=dict(pair_types),
        updates=len(order),
        text_targets=(cursor.text_steps - start.text_steps) * config.training.text_targets,
        event_batches=len(work[0]),
        consumed=len(consumed),
        arms={
            name: dict(
                work=fingerprint(work[a]),
                actions=_distribution(counts[a], values[a]),
                labels={
                    k: exposure[a][k]
                    for k in ("rows", "assistant", "fields", "calls", "routing", "places")
                },
            )
            for a, name in enumerate(("control", "paired"))
        },
    )
