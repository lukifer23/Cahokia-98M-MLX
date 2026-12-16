"""Orthogonal arithmetic probes. Repeated signs, layouts and operators stay in one root."""

from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product

from cahokia.iii.batch import encode, operands, verify_event
from cahokia.iii.config import fingerprint
from cahokia.iii.events import Event, reference, withheld
from cahokia.iii.execution import Clock
from cahokia.iii.protocol import TOKENS, intervals
from cahokia.iii.schedule import rng
from cahokia.iii.scoring import grade, INTEGER
from scripts.iii_probe.data import edge

from .material import features, sign, width

VERSION = "confluence-crossed-v1"


def generate(excluded):
    """Eight roots per nonzero difference width plus 16 equal-magnitude roots."""
    seen = set(excluded)
    roots = []
    for i in range(64):
        w = i // 8 + 1
        state = rng(VERSION, i)
        for _ in range(1024):
            d = state.randint(10 ** (w - 1), min(10**w - 1, 650000)) if i < 48 else 0
            y = state.randint(84, min((999999 - d) // 2, 10 ** min(w + 1, 6) - 1))
            x = y + d
            if any(map(withheld, (x, y, d, x + y))):
                continue
            pairs = [(u * x, v * y) for u, v in product((-1, 1), repeat=2)]
            links = {edge(a, b) for a, b in pairs}
            if not links.intersection(seen):
                seen.update(links)
                break
        else:
            raise ValueError("exhausted independent magnitude pairs")
        if d:
            pairs.extend([(b, a) for a, b in pairs])
        clock = Clock(event=state.randrange(1000))
        root = fingerprint([VERSION, i, x, y])
        events = []
        for j, (a, b) in enumerate(pairs):
            for op, name in ((2, "plus"), (3, "minus")):
                text = f"Find {a} {name} {b}."
                events.append(
                    Event(
                        root,
                        "visible",
                        f"{j}-{op}",
                        text,
                        clock,
                        str(reference(op, a, b)),
                        ((op, 0, 1),),
                    )
                )
        roots.append(tuple(events))
    return tuple(roots)


def seal(cfg, tok, engine, excluded, guard):
    roots = generate(excluded)
    texts = set()
    cells = Counter()
    edges = set()
    for events in roots:
        guard()
        used = set()
        for event in events:
            a, b = operands(event)
            pair = edge(a, b)
            if pair in excluded or pair in edges or event.text in texts:
                raise ValueError("overlapping evaluation material")
            used.add(pair)
            texts.add(event.text)
            op = event.program[0][0]
            encode(event, tok, engine, cfg.training.event_length)
            v = int(event.answer)
            cells[f"{op}/{sign(v)}/{width(v)}"] += 1
            for trait in features(op, a, b):
                cells[trait] += 1
            if v:
                flipped(engine, event)
        edges.update(used)
    for op in (2, 3):
        if cells[f"{op}/zero/1"] != 32:
            raise ValueError("wrong zero count")
        for polarity in ("pos", "neg"):
            if any(cells[f"{op}/{polarity}/{k}"] == 0 for k in range(1, 7)):
                raise ValueError("missing crossed sign and width")
    if len(texts) != 896 or any(
        not cells[k] for k in ("carry", "borrow", "grow", "shrink")
    ):
        raise ValueError("incomplete arithmetic challenge")
    return dict(
        version=VERSION,
        groups=len(roots),
        n=len(texts),
        cells=dict(cells),
        material=fingerprint([[asdict(e) for e in group] for group in roots]),
        edges=sorted(edges),
    )


def flipped(engine, event):
    """Independently execute a sign inversion with the same opcode and return metadata."""
    wanted = verify_event(engine, event)
    other = engine.run(event.program, tuple(-v for v in operands(event)))
    if (
        not wanted.value
        or other.status != "ok"
        or other.value != -wanted.value
        or other.features()[32:] != wanted.features()[32:]
        or other.features()[:31] != wanted.features()[:31]
    ):
        raise ValueError("incompatible opposite-sign return")
    return other


def observe(net, tok, engine, event, guard):
    import mlx.core as mx
    from cahokia.iii.inference import decode, intervention

    v = int(event.answer)
    a, b = operands(event)
    op = event.program[0][0]

    def run(mode):
        expected = None
        if mode == "opposite":
            payload = flipped(engine, event)
            # Hold the prompt fixed and inject only the independently executed return.
            response = decode(
                net,
                tok,
                engine,
                event.text,
                2,
                event.clock,
                TOKENS,
                mx.bfloat16,
                mode,
                payload,
                "native",
                guard,
            )
            expected = str(payload.value)
        else:
            response = intervention(
                net, tok, engine, event, mode, depth=2, limit=TOKENS, guard=guard
            )
        row = grade(event, response, engine, expected=expected)
        output = response.text
        polarity = sign(int(output)) if INTEGER.fullmatch(output) else "malformed"
        program = response.execution.program if response.execution else ()
        target = v if expected is None else -v
        return dict(
            called=row["called"],
            valid=row["valid"],
            supported=row["robust"],
            exact=row["exact"],
            joint=row["joint"] and row["robust"],
            supported_exact=row["robust"] and row["exact"],
            terminated=row["stopped"],
            magnitude=row["numeric"]["magnitude"],
            width=row["numeric"]["length"],
            emitted=polarity,
            polarity=polarity == sign(target),
            aligned=(op == 2) == (target > 0),
            cue=polarity == ("pos" if op == 2 else "neg"),
            operation=bool(program and program[0][0] == op),
            operands=bool(program and program[0][1:] == (0, 1)),
            duplicate=bool(program and program[0][1] == program[0][2]),
            accidental=row["equivalent"] == "accidental",
        )

    auto = run("autonomous")
    marked = auto if auto["called"] else run("marker")
    return dict(
        op=op,
        signs=sign(a) + "/" + sign(b),
        sign=sign(v),
        width=width(v),
        order=(
            "smaller" if abs(a) < abs(b) else "larger" if abs(a) > abs(b) else "equal"
        ),
        traits=features(op, a, b),
        autonomous=auto,
        marker=marked,
        verified=run("verified"),
        opposite=run("opposite") if v else None,
    )


def summarize(observations):
    cells = defaultdict(Counter)
    contrasts = defaultdict(list)
    for group in observations:
        rates = defaultdict(Counter)
        for r in group:
            for mode in ("autonomous", "marker", "verified", "opposite"):
                x = r[mode]
                if x is None:
                    continue
                true_sign = (
                    r["sign"]
                    if mode != "opposite"
                    else ("neg" if r["sign"] == "pos" else "pos")
                )
                strata = [
                    "all",
                    f'op/{r["op"]}/{true_sign}',
                    "width/" + str(r["width"]),
                ]
                if mode != "opposite":
                    strata += [
                        *r["traits"],
                        r["order"],
                        f'inputs/{r["op"]}/{r["signs"]}',
                    ]
                if true_sign != "zero":
                    tag = "aligned" if x["aligned"] else "opposed"
                    strata.append(tag)
                    rates[mode, tag].update(
                        n=1, polarity=int(x["polarity"]), exact=int(x["exact"])
                    )
                for name in strata:
                    cells[mode + "/" + name].update(
                        n=1,
                        exact=int(x["exact"]),
                        polarity=int(x["polarity"]),
                        cue=int(x["cue"]),
                        magnitude=int(x["magnitude"]),
                        width=int(x["width"]),
                        terminated=int(x["terminated"]),
                        malformed=int(x["emitted"] == "malformed"),
                    )
                    if mode in ("marker", "autonomous"):
                        cells[mode + "/" + name].update(
                            valid=int(x["valid"]),
                            supported=int(x["supported"]),
                            supported_exact=int(x["supported_exact"]),
                            operation=int(x["operation"]),
                            operands=int(x["operands"]),
                            duplicate=int(x["duplicate"]),
                            accidental=int(x["accidental"]),
                        )
                    if mode == "autonomous":
                        cells[mode + "/" + name]["calls"] += int(x["called"])
            if r["opposite"]:
                v, other = r["verified"], r["opposite"]
                cells["return_pair"].update(
                    n=1,
                    both_polarities=int(v["polarity"] and other["polarity"]),
                    both_exact=int(v["exact"] and other["exact"]),
                    cue_both=int(v["cue"] and other["cue"]),
                )
        for mode in ("autonomous", "marker", "verified", "opposite"):
            a, b = rates[mode, "aligned"], rates[mode, "opposed"]
            if not a["n"] or a["n"] != b["n"]:
                raise ValueError("unbalanced cue contrast")
            for key in ("polarity", "exact"):
                contrasts[mode + "/" + key].append((a[key] - b[key]) / a["n"])
    return dict(
        groups=len(observations),
        counts=dict(cells),
        aligned_minus_opposed={
            k: intervals(v, [VERSION, k]) for k, v in contrasts.items()
        },
    )
