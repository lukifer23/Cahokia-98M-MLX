"""Display permutations crossed with both query directions. Keep each fact set together."""

from collections import Counter
from dataclasses import asdict
from itertools import permutations, product

from cahokia.iii.artifacts import sign
from cahokia.iii.batch import encode, protected
from cahokia.iii.config import fingerprint
from cahokia.iii.events import NAMES
from cahokia.iii.execution import Clock
from cahokia.iii.protocol import TOKENS, intervals
from cahokia.iii.schedule import rng
from cahokia.iii.scoring import grade
from scripts.iii_foundation.binding import _available, _rows, panel as old_panel, verify_action
from scripts.iii_analysis.curriculum import identities
from .study import triple


def panel(cfg, tok, engine, guard):
    """Prefer new decompositions, allow prior diagnostics on other facts within the short range."""
    seen = set()
    previous = set()
    for condition, plan in old_panel(cfg, tok, engine):
        if condition == "familiar":
            previous.update(identities(plan.events))
        seen.update(e.text for e in plan.events)
    guard()
    pool = [p for p in _available(cfg, tok, engine) if max(map(abs, p)) <= 19]
    r = rng(triple.version, cfg.seed, "panel")
    r.shuffle(pool)
    pool.sort(key=previous.__contains__)
    cells = list(product(range(4), range(2), range(2))) * 4
    r.shuffle(cells)
    groups = []
    for i, ((x, y), (mask, style, swap)) in enumerate(zip(pool[:64], cells, strict=True)):
        guard()
        root = fingerprint([triple.version, cfg.seed, i, x, y])
        clock = Clock(
            r.randrange(1700000000, 1900000000) if mask & 2 else None,
            r.randint(1, 85000) if mask & 1 else None,
            r.randrange(1000),
        )
        for _ in range(128):
            z = r.choice([n for n in range(-19, 20) if n and n not in (x, y) and abs(n) != y - x])
            names = r.sample(NAMES["train"], 3)
            facts = list(zip(names, (y, x, z) if swap else (x, y, z), strict=True))
            events = [
                e
                for index, display in enumerate(permutations(facts))
                for e in _rows(root, display, names[:2], style, clock, "familiar", index)
            ]
            prompts = {e.text for e in events}
            if len(prompts) == 24 and not prompts & seen:
                break
        else:
            raise ValueError("cannot replenish fresh display root")
        seen.update(prompts)
        for e in events:
            if e.required and not protected(e):
                raise ValueError("unreserved arithmetic")
            verify_action(encode(e, tok, engine, cfg.training.event_length), tok)
        groups.append(events)
    return (
        groups,
        fingerprint([[asdict(e) for e in g] for g in groups]),
        len(previous.intersection(pool[:64])),
    )


def measure(plan, model, tok, engine, context, guard):
    from cahokia.iii.inference import intervention

    groups, digest, _ = panel(model.config, tok, engine, guard)
    if plan["scope"] != dict(panel=digest, depth=2, roots=64, presentations=2304):
        raise ValueError("unregistered display panel")
    records = []
    for events in groups:
        scores = []
        for event in events:
            for mode in (("autonomous", "marker") if event.required else ("autonomous",)):
                guard()
                response = intervention(
                    model, tok, engine, event, mode, depth=2, limit=TOKENS, guard=guard
                )
                actual = response.execution
                scores.append(
                    dict(grade(event, response, engine), program=actual.program if actual else None)
                )
        records.append(dict(root=events[0].root, scores=scores))
    return sign(dict(binding=context, scope=plan["scope"], records=records))


def score(record, events):
    if record["root"] != events[0].root or len(record["scores"]) != 36 or len(events) != 24:
        raise ValueError("misaligned display root")
    totals = Counter()
    marker_hits = []
    paired_hits = []
    for i in range(12):
        get, use, marker = record["scores"][3 * i : 3 * i + 3]
        direct, compute = events[2 * i : 2 * i + 2]
        for s, e, mode in (
            (get, direct, "autonomous"),
            (use, compute, "autonomous"),
            (marker, compute, "marker"),
        ):
            actual = s["program"]
            if (
                s["member"] != e.member
                or s["condition"] != mode
                or s["required"] != e.required
                or (actual is not None) != (s["called"] or mode == "marker")
                or s["tape"] != (fingerprint(actual) if actual is not None else None)
            ):
                raise ValueError("changed condition or writer evidence")
        if use["called"] and use["tape"] != marker["tape"]:
            raise ValueError("same marker prefix produced different tapes")
        _, a, b = compute.program[0]
        tape = marker["program"]
        op, x, y = tape[0] if tape else (-1, -1, -1)
        label = f"{x}/{y}" if op > 1 and x in range(3) and y in range(3) else "other"
        direction = "forward" if a < b else "reverse"
        joint = use["joint"] and use["robust"]
        pair = get["clean"] and joint
        marker_hits.append(int(marker["robust"]))
        paired_hits.append(int(pair))
        totals.update(
            clean=int(get["clean"]),
            false=int(get["called"]),
            calls=int(use["called"]),
            valid=int(use["valid"]),
            value=int(use["computed"]),
            supported=int(use["robust"]),
            joint=int(joint),
            pairs=int(pair),
            marker=int(marker["robust"]),
            opcode=int(op == 3),
            left=int(x == a),
            right=int(y == b),
            duplicate=int(op > 1 and x == y),
        )
        totals["chosen/" + label] += 1
        totals["cell/" + str(a) + "/" + str(b)] += int(marker["robust"])
        totals[direction] += int(marker["robust"])
        totals[direction + "_auto"] += int(use["robust"])
        totals[direction + "_joint"] += int(joint)
    for name, hits in (("marker", marker_hits), ("pairs", paired_hits)):
        totals[name + "_both"] = sum(hits[i] and hits[i + 1] for i in range(0, 12, 2))
        totals[name + "_stable"] = sum(all(hits[j::2]) for j in (0, 1))
        totals[name + "_all"] = int(all(hits))
    return totals


def compare(a, b, cfg, tok, engine, guard):
    groups, digest, _ = panel(cfg, tok, engine, guard)
    if a["scope"] != b["scope"] or a["scope"] != dict(
        panel=digest, depth=2, roots=64, presentations=2304
    ):
        raise ValueError("unmatched display plans")
    pairs = [
        (score(x, g), score(y, g))
        for x, y, g in zip(a["records"], b["records"], groups, strict=True)
    ]
    out = {}
    for i, key in enumerate(("control", "triple")):
        counts = Counter()
        for pair in pairs:
            counts.update(pair[i])
        out[key] = counts
    for term, n in dict(
        marker=12,
        supported=12,
        forward=6,
        reverse=6,
        joint=12,
        pairs=12,
        clean=12,
        false=12,
        marker_both=6,
        marker_stable=2,
        marker_all=1,
        pairs_all=1,
    ).items():
        diff = [(y[term] - x[term]) / n for x, y in pairs]
        out[term] = dict(
            intervals(diff, triple.version + "/" + term),
            improved=sum(x > 0 for x in diff),
            lost=sum(x < 0 for x in diff),
            tied=diff.count(0),
        )
    return out


def gates(stats):
    a, b = stats["control"], stats["triple"]
    tests = {
        k: b[k] > a[k]
        for k in ("forward", "reverse", "forward_auto", "reverse_auto", "marker_stable")
    }
    return dict(
        tests,
        all_displays=b["marker_all"] - a["marker_all"] >= 4,
        complete_pairs=b["pairs"] - a["pairs"] >= 24,
        uncertainty=stats["pairs"]["interval"][0] > 0,
        clean=b["clean"] >= a["clean"],
        false=b["false"] <= a["false"],
        calls=b["calls"] >= a["calls"],
    )
