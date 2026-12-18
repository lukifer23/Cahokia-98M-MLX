"""Whole-world outcomes and stratified paired effects on the independent research set."""

from collections import Counter, defaultdict
from statistics import median, fmean
from itertools import product

from cahokia.iii.protocol import DRAWS
from cahokia.iii.schedule import rng
from . import panel, semantic


def proven(row):
    return row["finding"] is not None and row["finding"]["category"] in semantic.PROVEN


def success(row, *, native=False):
    s = row["score"]
    if row["condition"] == "verified":
        return s["exact"]
    if not s["required"]:
        return s["clean"]
    if row["condition"] == "marker":
        return s["robust"] if native else proven(row)
    return s["called"] and s["exact"] and (s["robust"] if native else proven(row))


def index(rows):
    out = {}
    for r in rows:
        key = (r["root"], r["member"], r["condition"])
        if key in out:
            raise ValueError("duplicate observation")
        out[key] = r
    return out


def state_cells(table, condition, *, native=False):
    out = []
    for i in range(32):
        out.append(
            [
                int(
                    all(
                        success(table[i, f"{rev}.{flip}.{novel}.{op}", condition], native=native)
                        for flip, novel in product(range(2), repeat=2)
                    )
                )
                for rev, op in product(range(3), (2, 3))
            ]
        )
    return out


def paired(a, b, key):
    """Each root contributes all six cells to each draw. Balance the two numerical strata."""
    if DRAWS != 2000 or len(a) != 32 or len(b) != 32 or any(len(v) != 6 for v in a + b):
        raise ValueError("wrong state root denominator")
    deltas = [sum(y) - sum(x) for x, y in zip(a, b, strict=True)]
    draw = rng(panel.SPACE, "paired", key)
    boot = sorted(
        sum(sum(draw.choices(deltas[j::2], k=16)) for j in range(2)) / 192 for _ in range(DRAWS)
    )
    diff = [
        y - x for left, right in zip(a, b, strict=True) for x, y in zip(left, right, strict=True)
    ]
    return dict(
        n=32,
        cells=192,
        before=sum(map(sum, a)),
        after=sum(map(sum, b)),
        delta=sum(diff) / 192,
        interval=[boot[50], boot[1950]],
        draws=DRAWS,
        root_gains=sum(v > 0 for v in deltas),
        root_losses=sum(v < 0 for v in deltas),
        root_ties=deltas.count(0),
        gains=diff.count(1),
        losses=diff.count(-1),
        ties=diff.count(0),
    )


def cell_summary(table, condition):
    groups = state_cells(table, condition)
    names = [
        side + "/" + op for side in ("left", "right", "irrelevant") for op in ("sum", "difference")
    ]
    return dict(
        n=192,
        solved=sum(map(sum, groups)),
        whole=sum(all(g) for g in groups),
        by_revision=dict(zip(names, map(sum, zip(*groups, strict=True)), strict=True)),
        historical=sum(map(sum, state_cells(table, condition, native=True))),
    )


def challenges(groups, table):
    count = Counter()
    timing = Counter()
    routing = defaultdict(list)
    direction = Counter()
    for i, g in enumerate(groups):
        f = g[0].family
        group = {e.member: table[i, e.member, "autonomous"] for e in g}
        count[f + "/whole"] += int(all(success(row) for row in group.values()))
        if f == "routing":
            section = "reduction" if i >= 64 else "binary"
            count["routing/" + section] += int(all(success(row) for row in group.values()))
            for act in (0, 1):
                a, b = [group[f"{act}.{cue}"]["score"] for cue in (0, 1)]
                key = f"{section}/" + ("required" if act else "direct")
                if not act:
                    count["false_calls"] += int(a["called"]) + int(b["called"])
                routing[key].append((a, b))
        if f == "elapsed":
            irrelevant = [group[f"ignore.{k}"] for k in range(6)]
            count["invariance"] += int(all(success(r) for r in irrelevant))
            count["identical"] += int(len({r["score"]["output"] for r in irrelevant}) == 1)
        if f in ("elapsed", "threshold"):
            for hi, order in product(range(2), repeat=2):
                cells = [group[f"{hi}.{order}.{k}"] for k in range(6 if f == "elapsed" else 5)]
                solved = [success(r) for r in cells]
                count[f + "/groups"] += int(all(solved))
                count[f + "/present"] += int(all(solved[:5]))
                count[f + "/adjacent"] += int(all(solved[1:4]))
                count[f + "/boundary"] += int(all(solved[1:3]))
                direction[f + "/" + str(hi)] += int(all(solved))
                if f == "elapsed":
                    count["missing"] += int(solved[5])
                    vals = [r["trace"]["yes_minus_no"] * (1 if hi else -1) for r in cells]
                    timing["crossed"] += int(vals[1] < 0 < vals[2])
                    timing["distinct_around"] += int(len(set(vals[1:4])) == 3)
                    timing["missing_highest"] += int(cells[5]["trace"]["missing_margin"] > 0)
                    timing["right_direction"] += int(vals[1] < vals[2])
        if f == "chain":
            for n in (3, 4, 6, 8):
                subset = [group[f"{n}.{op}"] for op in (2, 6, 7, "adjust")]
                count["chain/" + str(n)] += int(all(success(r) for r in subset))
                for key, r in zip(("sum", "minimum", "maximum", "adjusted"), subset, strict=True):
                    count[f"chain/{n}/{key}"] += int(success(r))
    route = {}
    for key, v in routing.items():
        if len(v) != 32:
            raise ValueError("incomplete lexical contrast")
        route[key] = dict(
            n=len(v),
            neutral=sum(a["called"] for a, _ in v),
            cue=sum(b["called"] for _, b in v),
            new_calls=sum(b["called"] and not a["called"] for a, b in v),
            lost_calls=sum(a["called"] and not b["called"] for a, b in v),
            probability_change=fmean(b["marker"] - a["marker"] for a, b in v),
            margin_change=fmean(b["margin"] - a["margin"] for a, b in v),
        )
    return dict(counts=dict(count), direction=dict(direction), timing=dict(timing), routing=route)


def outcomes(groups, rows):
    data = defaultdict(Counter)
    seconds = []
    for r in rows:
        s = r["score"]
        kind = (
            r["condition"]
            if r["condition"] != "autonomous"
            else "required"
            if s["required"]
            else "direct"
        )
        if r["condition"] == "autonomous":
            seconds.append(s["seconds"])
        for k in ("all", groups[r["root"]][0].family):
            m = data[k + "/" + kind]
            m.update(
                n=1,
                called=int(s["called"]),
                valid=int(s["valid"]),
                computed=int(s["computed"]),
                exact=int(s["exact"]),
                stopped=int(s["stopped"]),
                read=int(r["read"]),
                historical=int(success(r, native=True)),
                strict=int(success(r)),
                invalid_control=int(s["stop"] == "invalid"),
                length=int(s["stop"] == "length"),
            )
            if r["finding"]:
                m[r["finding"]["category"]] += 1
            if r["program"] is not None and s["required"]:
                first = s["writer"][0]
                m["opcode"] += int(first["chosen"] == first["opcode"])
                for path in ("raw", "blend", "final"):
                    source = r["trace"][path]
                    target = next(e for e in groups[r["root"]] if e.member == r["member"]).program[
                        0
                    ]
                    m[path + "_ordered"] += int(
                        (source["left"]["choice"], source["right"]["choice"]) == target[1:]
                    )
    return dict(cells=dict(data), median_seconds=median(seconds) if seconds else None)


def timing(left, right):
    changes = defaultdict(Counter)
    for key, b in right.items():
        a = left[key]
        s, t = a["score"], b["score"]
        if a["depth"] == b["depth"] and any(s[k] != t[k] for k in ("margin", "marker", "called")):
            raise ValueError("commit timing changed the pre-marker prompt")
        if (
            key[2] == "marker"
            and a["mode"] == "short"
            and b["mode"] == "early"
            and s["tape"] != t["tape"]
        ):
            raise ValueError("post-return processing changed a committed writer")
        ca, cb = success(a), success(b)
        plus = a["returned"] is not None and a["returned"] == b["returned"]
        changes[key[2]].update(
            n=1,
            before=int(ca),
            after=int(cb),
            gained=int(cb and not ca),
            lost=int(ca and not cb),
            same_features=int(plus),
            changed_tape=int(s["tape"] != t["tape"]),
            first_read=int(plus and a["read"]),
            second_read=int(plus and b["read"]),
        )
    return dict(changes)


def compare(groups, base, new):
    a, b = index(base["primary"]), index(new["primary"])
    if a.keys() != b.keys() or len(a) != 7488:
        raise ValueError("different research inputs")
    details = {}
    for k, rows, table in (("control", base["primary"], a), ("candidate", new["primary"], b)):
        details[k] = dict(
            autonomous=cell_summary(table, "autonomous"),
            marker=cell_summary(table, "marker"),
            challenges=challenges(groups, table),
            **outcomes(groups, rows),
        )
    comparisons = {
        kind: paired(state_cells(a, kind), state_cells(b, kind), kind)
        for kind in ("autonomous", "marker")
    }
    candidate = details["candidate"]
    challenge = candidate["challenges"]["counts"]
    auto = comparisons["autonomous"]
    by = candidate["autonomous"]["by_revision"]

    def vr(k):
        return details[k]["cells"]["all/verified"]["exact"]

    if any(details[k]["cells"]["all/verified"]["n"] != 1408 for k in details):
        raise ValueError("wrong verified denominator")
    checks = dict(
        gain=auto["delta"] >= 0.1,
        interval=auto["interval"][0] > 0,
        cells=auto["after"] >= 96,
        marker=comparisons["marker"]["interval"][0] > 0,
        irrelevant_sum=by["irrelevant/sum"] >= 16,
        irrelevant_difference=by["irrelevant/difference"] >= 16,
        reader=(vr("control") - vr("candidate")) / 1408 <= 0.01,
        latency=candidate["median_seconds"] <= 1.10 * details["control"]["median_seconds"],
    )
    diagnostic = dict(
        routing=challenge["routing/whole"] >= 48 and challenge["false_calls"] == 0,
        numeric=challenge["threshold/groups"] >= 64,
        time=challenge["elapsed/groups"] >= 64,
        invariant=challenge["invariance"] >= 30,
        reductions=all(challenge["chain/" + str(n)] >= 16 for n in (3, 4, 6, 8)),
    )
    early, short = index(new["early"]), index(new["short"])
    required = {k: v for k, v in b.items() if k in early}
    diagnostic_timing = dict(
        early=outcomes(groups, new["early"]),
        short=outcomes(groups, new["short"]),
        same_depth=timing(early, required),
        extra_before=timing(short, {k: v for k, v in required.items() if k in short}),
        extra_after=timing(short, {k: v for k, v in early.items() if k in short}),
    )
    return dict(
        summary=details,
        paired=comparisons,
        checks=checks,
        challenges=diagnostic,
        passed=all(checks.values()),
        frozen=diagnostic_timing,
        trained_timing_isolated=False,
    )
