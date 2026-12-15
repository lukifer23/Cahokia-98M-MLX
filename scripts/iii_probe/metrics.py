"""A count is per prompt. Paired differences and success gates use whole facts."""

from collections import Counter, defaultdict
from statistics import fmean
from itertools import permutations
from cahokia.iii.protocol import intervals
from cahokia.iii.config import fingerprint
from .data import VERSION


def score(rows, choices, *, equivalent=False):
    grouped = defaultdict(list)
    counts = Counter()
    selected = Counter()
    for row, pair in zip(rows, choices, strict=True):
        a, b = row.labels
        x, y = pair
        if equivalent and row.event.program[0][0] != 2:
            raise ValueError("only addition is commutative")
        hit = (a, b) == (x, y) or equivalent and (a, b) == (y, x)
        grouped[row.event.root].append((row, hit, (x, y)))
        selected[f"{x}/{y}"] += 1
        direction = "forward" if a < b else "reverse"
        counts.update(
            total=1,
            left=int(x == a),
            right=int(y == b),
            both=int(hit),
            ordered=int((a, b) == (x, y)),
            duplicate=int(x == y),
            literal=int(x < row.n and y < row.n),
        )
        counts[direction] += int(hit)
        counts[direction + "_n"] += 1
    hits = []
    for group in grouped.values():
        hits.append(sum(ok for _, ok, _ in group))
        table = {(r.order, r.roles): ok for r, ok, _ in group}
        if len(table) != len(group):
            raise ValueError("inflated within-root count")
        for order, roles in table:
            if roles[0] < roles[1] and (order, roles[::-1]) in table:
                counts["bidirectional_n"] += 1
                counts["bidirectional"] += int(table[order, roles] and table[order, roles[::-1]])
        n = group[0][0].n
        if len(group) == (36 if n == 3 else 4):
            for roles in permutations(range(n), 2):
                correct = all(table[order, roles] for order in permutations(range(n)))
                counts["equivariant"] += int(correct)
                counts["equivariant_n"] += 1
    widths = {len(g) for g in grouped.values()}
    if len(widths) != 1:
        raise ValueError("heterogeneous comparison")
    width = widths.pop()
    return dict(
        counts,
        roots=len(hits),
        order=fingerprint(list(grouped)),
        width=width,
        complete=hits.count(width),
        hits=hits,
        accuracy=fmean(hits) / width,
        modal=selected.most_common(1)[0],
        selections=dict(selected),
    )


def comparison(candidate, reference, key):
    if candidate["order"] != reference["order"] or (candidate["width"], candidate["roots"]) != (
        reference["width"],
        reference["roots"],
    ):
        raise ValueError("incomparable roots")
    values = [
        (b - a) / candidate["width"]
        for b, a in zip(candidate["hits"], reference["hits"], strict=True)
    ]
    return dict(
        intervals(values, [VERSION, key]),
        improved=sum(x > 0 for x in values),
        worse=sum(x < 0 for x in values),
    )


def decide(results, name):
    primary = results["test3"]
    proposed = primary[name]
    baseline = primary["native"]
    by_reference = {
        k: comparison(proposed, primary[k], [name, k])
        for k in ("native", "position", "scrambled", "shuffle_test")
    }

    def transfer(task, margin):
        stats = results[task]
        return stats[name]["accuracy"] - stats["native"]["accuracy"] >= margin

    checks = dict(
        lift=min(by_reference[k]["delta"] for k in ("native", "position")) >= 0.10,
        positive=by_reference["native"]["interval"][0] > 0,
        directions=all(proposed[d] > baseline[d] for d in ("forward", "reverse")),
        robust=proposed["complete"] - baseline["complete"] >= 4,
        names=transfer("names3", 0.10) and results["names3"][name]["accuracy"] >= 1 / 6 + 0.10,
        familiar=transfer("short2", -0.02) and transfer("test2", -0.02),
        selective=min(by_reference[k]["delta"] for k in ("scrambled", "shuffle_test")) >= 0.05,
    )
    return dict(pass_all=all(checks.values()), checks=checks, comparisons=by_reference)
