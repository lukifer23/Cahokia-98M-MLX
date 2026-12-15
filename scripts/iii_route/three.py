"""An insertion-only treatment. Keep both requested keys and all response labels intact."""

from collections import Counter
from dataclasses import replace
from itertools import combinations
import re

from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import sign
from cahokia.iii.batch import encode, event_batch, protected
from cahokia.iii.config import fingerprint
from cahokia.iii.events import NAMES
from cahokia.iii.schedule import rng
from scripts.iii_foundation.binding import verify_action
from scripts.iii_foundation.curriculum import example_id
from scripts.iii_pair.exposure import prior_contexts
from scripts.iii_pair.window import trial
from .practice import FIRST
from .study import triple


def placements(batches, seed):
    """Exact half per period and depth. Match subtraction direction before choosing gaps."""
    if len(batches) != 256:
        raise ValueError("incomplete comparison")
    result = {}
    for depth, n in ((1, 2), (2, 4), (3, 2)):
        random = rng(triple.version, seed, "slots", depth)
        groups = []
        for start in range(0, 256, 16):
            pool = []
            for i in range(start, start + 16):
                b = batches[i]
                if b.depth != depth:
                    continue
                for j in range(4):
                    block = b.examples[4 * j : 4 * j + 4]
                    if block[0].event.family != "action":
                        continue
                    (sub,) = [
                        e.event for e in block if e.event.required and e.event.program[0][0] == 3
                    ]
                    (add,) = [
                        e.event for e in block if e.event.required and e.event.program[0][0] == 2
                    ]
                    pool.append((i, j, sub.program[0][1], int(sub.answer) < 0, int(add.answer) < 0))
            if len(pool) != 2 * n:
                raise ValueError("wrong action coverage")
            options = list(combinations(pool, n))
            random.shuffle(options)
            groups.append(options)
        # Choose a feasible exact split per depth, then minimize cumulative sign imbalance.
        selected = []
        counts = Counter()
        for i, options in enumerate(groups):
            low = sum(min(sum(x[2] for x in group) for group in g) for g in groups[i + 1 :])
            high = (15 - i) * n - sum(
                min(sum(1 - x[2] for x in group) for group in g) for g in groups[i + 1 :]
            )

            def rank(group):
                t = [counts[k] + sum(x[k] for x in group) for k in (2, 3, 4)]
                if not low <= 8 * n - t[0] <= high:
                    return float("inf")
                return sum((2 * v - (i + 1) * n) ** 2 for v in t)

            best = min(options, key=rank)
            selected.extend(best)
            counts.update({k: sum(x[k] for x in best) for k in (2, 3, 4)})
        if counts[2] != 8 * n:
            raise ValueError("infeasible address split")
        for side in (0, 1):
            subset = [x for x in selected if x[2] == side]
            random.shuffle(subset)
            for m, (ix, slot, *_) in enumerate(subset):
                # Offset the two 16-root and one 32-root cells to give 21/22 per ordered pair.
                result[ix, slot] = (m + (0, 1, 1)[depth - 1]) % 3
    return result


def apply(cfg, tok, engine, batch, replacements):
    rows = list(batch.examples)
    for slot, pos in replacements:
        start = 4 * slot
        block = rows[start : start + 4]
        if pos not in range(3) or len(block) != 4 or block[0].event.family != "action":
            raise ValueError("invalid insertion")
        first = block[0].event
        facts = re.findall(r"\b[a-z]+=-?\d+", first.text)
        if len(facts) != 2:
            raise ValueError("expected two facts")
        old = "; ".join(facts)
        key = fingerprint([triple.version, cfg.seed, first.root, pos])
        r = rng(key)
        name = r.choice([x for x in NAMES["train"] if x + "=" not in old])
        blocked = {int(e.event.answer) for e in block}
        extra = r.choice([x for x in range(-19, 20) if x and x not in blocked])
        facts.insert(pos, f"{name}={extra}")
        for offset, ex in enumerate(block):
            e = ex.event
            if e.root != first.root or e.text.count(old) != 1:
                raise ValueError("unmatched action group")
            program = tuple((op, a + int(a >= pos), b + int(b >= pos)) for op, a, b in e.program)
            changed = replace(
                e, root=key, text=e.text.replace(old, "; ".join(facts)), program=program
            )
            if protected(changed):
                raise ValueError("reserved decomposition")
            new = encode(changed, tok, engine, cfg.training.event_length)
            verify_action(new, tok)
            if (
                ex.y[ex.decision : ex.decision + sum(ex.mask)]
                != new.y[new.decision : new.decision + sum(new.mask)]
                or ex.payload != new.payload
                or ex.counts != new.counts
            ):
                raise ValueError("label or payload changed")
            rows[start + offset] = new
    return replace(batch, examples=tuple(rows))


def freeze(cfg, corpus, engine, parent, prod, guard):
    from .display import panel

    ref = trial()
    tok = corpus.tokenizer
    used, _ = prior_contexts(cfg, tok, engine, run_path(), parent, prod, guard)
    held, digest, shared = panel(cfg, tok, engine, guard)
    blocked = {e.text for events in held for e in events}
    batches = []
    for i in range(FIRST, FIRST + 256):
        if i % 16 == 0:
            guard()
        batches.append(event_batch(cfg, tok, engine, 0, i))
    policy = {}
    for (ix, slot), pos in sorted(placements(batches, cfg.seed).items()):
        policy.setdefault(str(FIRST + ix), []).append([slot, pos])
    order = []
    natural = []
    events = []
    addresses, depths, signs, total = Counter(), Counter(), Counter(), Counter()
    n = cfg.training.text_targets
    for row in ref["order"]:
        i = row["index"]
        if i % 32 == 0:
            guard()
        if row["stream"] == "text":
            work = fingerprint([row["depth"], *corpus.batch(i * n, n, cfg.training.context)])
            if work != row["work"][0]:
                raise ValueError("different natural batch")
            natural.append(work)
            counts = dict(natural=n)
        else:
            old = batches[i - FIRST]
            if old.identity != row["work"][0] or old.depth != row["depth"]:
                raise ValueError("changed control")
            new = apply(cfg, tok, engine, old, policy.get(str(i), []))
            for a, b in zip(old.examples, new.examples, strict=True):
                e = b.event
                identity = example_id(b)
                if identity in used or e.text in blocked:
                    raise ValueError("repeated or held-out context")
                used.add(identity)
                if a.event.root != e.root and e.required:
                    op, x, y = e.program[0]
                    addresses[f"{op}/{x}/{y}"] += 1
                    depths[str(new.depth)] += 1
                    signs[f"{op}/{'neg' if int(e.answer)<0 else 'pos'}"] += 1
            work, counts = new.identity, dict(new.exposure())
            events.append(work)
        if counts != row["exposure"][0]:
            raise ValueError("unmatched label exposure")
        total.update(counts)
        order.append(dict(row, work=[*row["work"], work], exposure=[*row["exposure"], counts]))
    if (
        len(addresses) != 12
        or set(addresses.values()) != {21, 22}
        or depths != {"1": 64, "2": 128, "3": 64}
        or len(events) != 256
        or len(natural) != 2816
        or fingerprint(natural) != ref["natural"]
        or parent["identity"] != ref["parent"]
    ):
        raise ValueError("unmatched work")
    summary = dict(
        version=triple.version,
        panel=digest,
        shared_decompositions=shared,
        natural=ref["natural"],
        events=fingerprint(events),
        addresses=addresses,
        depths=depths,
        signs=signs,
        labels={k: total[k] for k in ref["audit"]["arms"]["control"]["labels"]},
    )
    return sign(
        dict(
            parent=parent["identity"],
            control=ref["identity"],
            order=order,
            policy=policy,
            summary=summary,
        )
    )
