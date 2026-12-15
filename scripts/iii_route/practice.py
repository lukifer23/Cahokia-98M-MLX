"""Replace half the action roots, preserving the control's signed width histograms."""

from collections import Counter
from dataclasses import asdict, replace
from itertools import combinations, product

from cahokia.iii.artifacts import check, read_json, sign
from cahokia.iii.admission import item, run_path
from cahokia.iii.batch import check_period, encode, event_batch, protected, RejectGroup
from cahokia.iii.config import fingerprint
from cahokia.iii.events import Event, withheld
from cahokia.iii.protocol import panel, Review
from cahokia.iii.schedule import rng
from scripts.iii_analysis.curriculum import choice, examples, identities, KEYS
from scripts.iii_analysis.routing import FIVE
from scripts.iii_foundation.binding import panel as binding_panel
from scripts.iii_foundation.curriculum import example_id
from scripts.iii_pair.exposure import prior_contexts
from scripts.iii_pair.window import directory, outcome, trial

VERSION = "iii-routing-contrast-v1"
FIRST = 2096


def held_out(cfg, tok, engine, guard):
    """Reproduce the pre-existing 240-root manifest before taking its untouched second half."""
    key = outcome("audit")["result"]
    meta = check(read_json(item(directory() / "evidence", key)), key)["candidate"]
    blocked = set()
    for split in ("development", "transfer"):
        guard()
        for p in panel(cfg, tok, engine, Review(split=split)):
            blocked.update(identities(p.events))
    seen, order, held, pairs = set(), [], [], set()
    for i in range(240):
        if i % 32 == 0:
            guard()
        depth, rows, _ = examples(
            cfg, tok, engine, "choice", "probe", i, seen=seen, blocked=blocked
        )
        seen.update(fingerprint(r.event.text) for r in rows)
        pairs.update(identities(r.event for r in rows))
        order.append(fingerprint((depth, [asdict(r) for r in rows])))
        if i >= 120:
            held.append(rows)
    if (fingerprint(order) != meta["realized"]["probe"]["families"]["choice"]["order"]
            or len(seen) != 960):
        raise ValueError("choice manifest changed")
    return held, blocked | pairs, fingerprint(order[120:])


def shape(e):
    # 0,1,2,3 denote positive short, negative short, positive two, negative two.
    value = int(e.answer)
    if not 0 < abs(value) < 100:
        raise RejectGroup("out of scope magnitude")
    return 2 * int(abs(value) >= 10) + int(value < 0)


def placements_for(batches, seed):
    """Sixteen periods. Choose 2/4/2 replacements per depth, using only label shapes."""
    if len(batches) != 256:
        raise ValueError("need the complete matched horizon")
    random = rng("iii-route-v1", seed, 0)
    order = list(range(16))
    random.shuffle(order)
    balance = counts = (0,) * 4
    slots = []
    for i in order:
        by_depth = {1: [], 2: [], 3: []}
        shapes = {}
        for ix in range(i * 16, i * 16 + 16):
            b = batches[ix]
            for j in range(4):
                block = b.examples[j*4:j*4+4]
                if block[0].event.family == "action":
                    by_depth[b.depth].append((ix, j))
                    shapes[ix, j] = tuple(shape(r.event) for r in block)
        if [len(v) for v in by_depth.values()] != [4, 8, 4]:
            raise ValueError("unbalanced action period")
        # Each contrast repeats one calculation and one retrieval twice. Minimize the
        # cumulative direct/call mismatch first, then the number of odd-width bins.
        options = []
        for group in product(*(combinations(v, len(v)//2) for v in by_depth.values())):
            take = sum(group, ())
            left = Counter(s for k in take for s in shapes[k][::2])
            right = Counter(s for k in take for s in shapes[k][1::2])
            options.append((take, tuple(left[k]-right[k] for k in range(4)),
                            tuple(right[k] for k in range(4))))
        random.shuffle(options)

        def rank(option):
            _, delta, freq = option
            return (sum(abs(a+b) for a, b in zip(balance, delta)),
                    sum((a+b) % 2 for a, b in zip(counts, freq)))

        take, delta, freq = min(options, key=rank)
        balance = tuple(a+b for a, b in zip(balance, delta))
        counts = tuple(a+b for a, b in zip(counts, freq))
        for d in by_depth:
            modes = [(2, i%2), (3, 1-i%2)] if d != 2 else list(product((2, 3), (0, 1)))
            rng(VERSION, seed, i, d).shuffle(modes)
            chosen = [k for k in take if batches[k[0]].depth == d]
            slots.extend(zip(chosen, modes, strict=True))
    if any(balance) or any(n % 2 for n in counts):
        raise ValueError("cannot match signed widths exactly")
    widths = [s for s, n in enumerate(counts) for _ in range(n//2)]
    rng(VERSION, seed, "widths").shuffle(widths)
    return {k: [*mode, w] for (k, mode), w in zip(slots, widths, strict=True)}


def render(cfg, tok, engine, original, spec):
    op, cue, target, attempt = spec
    if op not in (2, 3) or cue not in (0, 1) or original.family != "action":
        raise ValueError("invalid routing treatment")
    key = [VERSION, cfg.seed, original.root, spec]
    random = rng(*key)
    names = random.sample(KEYS["practice"], 2)
    a, b = random.sample(range(-19, 20), 2)
    if not a or not b or a == -b or a == 2*b or b == 2*a:
        raise RejectGroup("degenerate")
    data = choice(random, op-2+5*cue, names, dict(zip(names, (a, b))), False)
    events = tuple(Event(fingerprint(key), "action", str(j), text, original.clock, str(y), tape)
                   for j, (text, y, tape) in enumerate(data))
    if any(shape(e) != target or protected(e) or withheld(int(e.answer)) for e in events):
        raise RejectGroup("shape or arithmetic")
    rows = tuple(encode(e, tok, engine, cfg.training.event_length) for e in events)
    for get, use in zip(rows[::2], rows[1::2], strict=True):
        if (get.event.required or not use.event.required or use.event.program[0][0] != op
                or get.event.answer == use.event.answer or get.decision != use.decision
                or sorted(get.event.text.split()) != sorted(use.event.text.split())
                or bool(FIVE.search(use.event.text)) != bool(cue)):
            raise RejectGroup("unmatched decisions")
    return rows


def apply(cfg, tok, engine, batch, replacements):
    rows = list(batch.examples)
    for j, spec in replacements:
        start = j * 4
        rows[start:start+4] = render(cfg, tok, engine, rows[start].event, spec)
    return replace(batch, examples=tuple(rows))


def freeze(cfg, corpus, engine, parent, prod, guard):
    tok = corpus.tokenizer
    ref = trial()
    used, _ = prior_contexts(cfg, tok, engine, run_path(), parent, prod, guard)
    held, forbidden, panel_id = held_out(cfg, tok, engine, guard)
    for _, plan in binding_panel(cfg, tok, engine):
        forbidden.update(identities(plan.events))
    if len(held) != 120 or ref["parent"] != parent["identity"]:
        raise ValueError("wrong choice panel or training origin")
    batches = []
    for i in range(FIRST, FIRST + 256):
        if i % 16 == 0:
            guard()
        batches.append(event_batch(cfg, tok, engine, 0, i))
    selected = placements_for(batches, cfg.seed)
    policy = {}
    prompts = set()
    rejected = Counter()
    for (ix, j), mode in sorted(selected.items()):
        guard()
        original = batches[ix].examples[j*4].event
        for attempt in range(1024):
            spec = [*mode, attempt]
            try:
                rows = render(cfg, tok, engine, original, spec)
            except RejectGroup as exc:
                rejected[str(exc)] += 1
                continue
            if (identities(r.event for r in rows) & forbidden
                    or any(r.event.text in prompts for r in rows)):
                rejected["overlap"] += 1
                continue
            prompts.update(r.event.text for r in rows)
            policy.setdefault(str(ix+FIRST), []).append([j, spec])
            break
        else:
            raise ValueError("cannot replenish choice root")

    tallies = [Counter(), Counter()]
    widths = [Counter(), Counter()]
    values = [Counter(), Counter()]
    totals = Counter()
    text = []
    schedule = [dict(r, work=list(r["work"]), exposure=list(r["exposure"])) for r in ref["order"]]
    n = cfg.training.text_targets
    for row in schedule:
        index = row["index"]
        if index % 32 == 0:
            guard()
        if row["stream"] == "text":
            digest = fingerprint([row["depth"], *corpus.batch(index*n, n, cfg.training.context)])
            if digest != row["work"][0]:
                raise ValueError("natural stream changed")
            text.append(digest)
            counts = dict(natural=n)
        else:
            old = batches[index-FIRST]
            changes = policy.get(str(index), [])
            new = apply(cfg, tok, engine, old, changes)
            if old.identity != row["work"][0] or old.depth != row["depth"]:
                raise ValueError("control stream changed")
            for a, b in zip(old.examples, new.examples, strict=True):
                if a.event.clock != b.event.clock or example_id(b) in used:
                    raise ValueError("clock mismatch or reused context")
                used.add(example_id(b))
            for side, batch in enumerate((old, new)):
                tallies[side].update(batch.exposure())
                for r in batch.examples:
                    e = r.event
                    if e.family == "action":
                        widths[side][str((e.required, shape(e)))] += 1
                        if e.required:
                            values[side][e.answer] += 1
            for _, (op, cue, width, _) in changes:
                totals[f"depth{new.depth}/op{op}/cue{cue}"] += 1
            if (index+1) % 16 == 0:
                for t in tallies:
                    check_period(0, t)
                for key in ("rows", "calls", "routing", "returns", "fields", "op/0/2", "op/0/3"):
                    if tallies[0][key] != tallies[1][key]:
                        raise ValueError("unmatched period")
                tallies = [Counter(), Counter()]
            digest, counts = new.identity, dict(new.exposure())
        row["work"].append(digest)
        row["exposure"].append(counts)
    if (fingerprint(text) != ref["natural"] or len(prompts) != 512
            or widths[0] != widths[1] or totals.total() != 128):
        raise ValueError("unmatched treatment")
    labels = []
    for arm in (0, 2):
        tally = Counter()
        for r in schedule:
            tally.update(r["exposure"][arm])
        labels.append({k: tally[k] for k in ref["audit"]["arms"]["control"]["labels"]})
    if labels[0] != labels[1]:
        raise ValueError("unmatched exposure")
    summary = dict(
        version=VERSION, panel=panel_id, natural=ref["natural"], replaced=totals,
        rejected=rejected, labels=labels[1], signed_widths=widths[1],
        values=[dict(distinct=len(c), peak=max(c.values())) for c in values],
        events=fingerprint([r["work"][2] for r in schedule if r["stream"] == "event"]),
    )
    return sign(dict(parent=parent["identity"], control=ref["identity"], order=schedule,
                     policy=policy, summary=summary))
