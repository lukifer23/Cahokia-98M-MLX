"""Paired readout contrasts. Preserve both directions within each frozen root."""

import math
from collections import Counter, defaultdict

from cahokia.eval import ii_crossed, ii_places
from cahokia.eval.temporal import summarize

SEED = "ii-places-transfer-paired-v1"
GROUPS = ("small", "reserved")
MAGNITUDE = ("adjacent", "low_bit", "same_sign", "binary", "decimal")


def roots(panel):
    if panel["sha256"] != ii_places.FROZEN or panel["depth"] != 2:
        raise ValueError("wrong transfer panel")
    expected = [(name, i, side) for (name, i), pair in ii_places.transfer() for side in range(len(pair))]
    totals, values = defaultdict(Counter), defaultdict(list)
    for (name, i, side), row in zip(expected, panel["observations"], strict=True):
        if (row["group"], row["index"], row["side"]) != (name, i, side):
            raise ValueError("transfer order changed")
        for label in ("natural", "intervention"):
            metrics = row[label]
            if (metrics["n"] != 1 or metrics["margin"] != metrics["foil_nll"] - metrics["nll"]
                    or not math.isfinite(metrics["margin"]) or metrics["exact"] not in (0, 1)):
                raise ValueError("inconsistent response")
            totals[name+"/"+label].update(metrics)
        a, b = row["natural"], row["intervention"]
        values[name, i].append(dict(exact=a["exact"], nll=a["nll"], margin=a["margin"],
                                    response_to_swap=a["margin"]-b["margin"],
                                    prefer_target=a["prefer_target"], integer=a["integer"]))
    if dict(totals) != panel["outcomes"] or len(values) != 64:
        raise ValueError("transfer totals disagree")
    return {k: {m: (a[m]+b[m])/2 for m in a} for k, (a, b) in values.items()}


def magnitude(crossed):
    if crossed["sha256"] != ii_crossed.FROZEN or crossed["depth"] != 2:
        raise ValueError("wrong crossed panel")
    rows = crossed["contrasts"]
    base = [rows[name+"/natural"] for name in MAGNITUDE]
    swaps = [rows[name+"/value"] for name in MAGNITUDE]
    if any(r["n"] != 16 for r in base+swaps):
        raise ValueError("wrong magnitude denominators")
    fields = ("n", "exact", "integer", "sign_errors", "matched_digits", "digits", "terminated")
    result = {key: sum(row[key] for row in base) for key in fields}
    result["digit_fidelity"] = result["matched_digits"]/result["digits"]
    result["mean_margin"] = sum(r["margin"] for r in base)/result["n"]
    result["response_to_swap"] = result["mean_margin"]-sum(r["margin"] for r in swaps)/result["n"]
    cells = [r for k, r in crossed["cells"].items() if k.startswith("add/")]
    if len(cells) != 16 or any(c["n"] != len(ii_crossed.ROOTS) for c in cells):
        raise ValueError("wrong crossed denominators")
    # One observation per root in each cell. Never infer disjoint roots across cells.
    result["supplied_add_exact"] = sum(c["supplied_exact"] for c in cells)
    result["distinct_roots_lower_bound"] = max(c["supplied_exact"] for c in cells)
    return result


def compare_controls(before, after):
    for key in ("evaluation_source", "review_sha256", "delta_sha256", "mlx", "tokenizer"):
        if before[0][key] != after[0][key]:
            raise ValueError("different evaluators")
    if before[0]["update"] >= after[0]["update"]:
        raise ValueError("reversed comparison")

    def standard(records, key):
        panel, = [row[key] for row in records if key in row and row[key]["depth"] == 2]
        return panel

    first, last = (roots(standard(r, "places")) for r in (before, after))
    result = dict(seed=SEED, draws=2000, places=ii_places.FROZEN, crossed=ii_crossed.FROZEN,
                  magnitude=[magnitude(standard(r, "crossed")) for r in (before, after)])
    for name in GROUPS:
        changes = [{m: last[k][m]-a[m] for m in a} for k, a in first.items() if k[0] == name]
        stats = summarize(changes, seed=SEED)
        constants = [key for key in changes[0] if len({c[key] for c in changes}) == 1]
        result[name] = dict(delta_ci95=stats, constant=constants)
    return result
