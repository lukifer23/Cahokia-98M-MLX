"""Standard choice scores. Compare matched orders as a single unit per root."""

from collections import Counter
from math import isfinite
from statistics import median

from cahokia.iii.artifacts import sign
from cahokia.iii.config import fingerprint
from cahokia.iii.events import Event
from cahokia.iii.execution import Clock
from cahokia.iii.protocol import TOKENS, intervals
from cahokia.iii.scoring import grade
from scripts.iii_analysis.routing import FIVE
from .transfer import SIZES, VERSION


def unpack(data):
    return Event(
        **dict(
            data,
            program=tuple(map(tuple, data["program"])),
            clock=Clock(**data["clock"]),
            supplied=tuple(data["supplied"]),
        )
    )


def measure(plan, panel, model, tok, engine, context, guard):
    from cahokia.iii.inference import intervention

    rows = []
    for name in SIZES:
        for group in panel[name]:
            events = [unpack(data) for data in group]
            scores = []
            for event in events:
                for mode in (("autonomous", "marker") if event.required else ("autonomous",)):
                    guard()
                    response = intervention(
                        model, tok, engine, event, mode, depth=2, limit=TOKENS, guard=guard
                    )
                    scores.append(grade(event, response, engine))
            op, lhs, _ = events[1].program[0]
            row = dict(
                group=name,
                root=events[0].root,
                inputs=fingerprint(group),
                op=op,
                lhs=lhs,
                cue=bool(FIVE.search(events[1].text)),
                scores=scores,
            )
            counts(row)
            rows.append(row)
    return sign(dict(binding=context, scope=plan["scope"], rows=rows))


def counts(row):
    if len(row["scores"]) != 6:
        raise ValueError("incomplete choice evidence")
    c = Counter()
    for j in (0, 1):
        a, b, m = row["scores"][3 * j : 3 * j + 3]
        if (
            [(x["member"], x["condition"], x["required"]) for x in (a, b, m)]
            != [
                (str(2 * j), "autonomous", False),
                (str(2 * j + 1), "autonomous", True),
                (str(2 * j + 1), "marker", True),
            ]
            or not all(isfinite(x["margin"]) for x in (a, b, m))
            or (b["called"] and any(b[k] != m[k] for k in ("tape", "output", "robust")))
        ):
            raise ValueError("mismatched order, condition or execution")
        sep = not a["called"] and b["called"]
        joint = b["joint"] and b["robust"]
        c.update(
            pairs=1,
            calls=b["called"],
            false=a["called"],
            clean=a["clean"],
            ranked=b["margin"] > a["margin"],
            separated=sep,
            both_call=b["called"] and a["called"],
            neither=not a["called"] and not b["called"],
            joint=joint,
            served=joint and a["clean"],
            joint_separated=joint and sep,
            marker=m["robust"],
            marker_exact=m["robust"] and m["exact"],
            opcode=m["writer"][0]["opcode"] == m["writer"][0]["chosen"],
            left=m["writer"][0]["left"],
            right=m["writer"][0]["right"],
        )
    c.update(
        roots=1,
        both_orders=c["separated"] == 2,
        both_ranked=c["ranked"] == 2,
        both_served=c["served"] == 2,
    )
    return c


def collect(rows, panel):
    grouped = {}
    offset = 0
    for name, n in SIZES.items():
        chunk = rows[offset : offset + n]
        offset += n
        if (
            len(chunk) != n
            or len({r["root"] for r in chunk}) != n
            or any(
                r["group"] != name
                or r["inputs"] != fingerprint(group)
                or r["root"] != group[0]["root"]
                for r, group in zip(chunk, panel[name], strict=True)
            )
        ):
            raise ValueError("missing, repeated or reordered root")
        if name not in ("practiced", "fresh") and [r["root"] for r in chunk] != [
            r["root"] for r in grouped["fresh"]
        ]:
            raise ValueError("unpaired perturbation")
        grouped[name] = chunk
    if len(rows) != offset:
        raise ValueError("extra records")
    return grouped


def totals(rows):
    c = Counter()
    for r in rows:
        c.update(counts(r))
    return dict(
        c,
        direct_margin=median(r["scores"][i]["margin"] for r in rows for i in (0, 3)),
        required_margin=median(r["scores"][i]["margin"] for r in rows for i in (1, 4)),
    )


def differences(a, b, name):
    pairs = []
    for x, y in zip(a, b, strict=True):
        if any(x[k] != y[k] for k in ("root", "op", "lhs", "cue")):
            raise ValueError("different root or requested calculation")
        pairs.append((counts(x), counts(y)))
    out = {}
    for term in (
        "separated",
        "calls",
        "false",
        "clean",
        "both_ranked",
        "both_orders",
        "marker",
        "joint",
        "served",
    ):
        denom = 1 if term.startswith("both_") else 2
        delta = [(y[term] - x[term]) / denom for x, y in pairs]
        out[term] = dict(
            intervals(delta, VERSION + "/" + name + "/" + term),
            gained=sum(d > 0 for d in delta),
            lost=sum(d < 0 for d in delta),
        )
    return out


def compare(a, b, panel):
    if a["scope"] != b["scope"] or a["scope"]["panel"] != fingerprint(panel):
        raise ValueError("changed fit inputs")
    left, right = (collect(record["rows"], panel) for record in (a, b))
    data = {}
    for name in SIZES:
        part = data[name] = dict(change=differences(left[name], right[name], name))
        for arm, groups in (("control", left), ("routing", right)):
            rows = groups[name]
            part[arm] = totals(rows)
            if name not in ("practiced", "fresh"):
                part[arm]["vs_fresh"] = differences(groups["fresh"], rows, arm + "/" + name)
            for k in ("op", "cue", "lhs"):
                part[arm][k] = {
                    str(v): totals([r for r in rows if r[k] == v])
                    for v in sorted({r[k] for r in rows})
                }
    return data
