"""Independent recount of paired requests and the registered stratified root bootstrap."""

from collections import Counter, defaultdict

from cahokia.iii.protocol import DRAWS
from cahokia.iii.schedule import rng
from cahokia.iii.scoring import VALID

PANELS = {"numeric": (336, 896), "current": (64, 128)}


def success(r):
    if r["condition"] != "autonomous" or r["exact"] and not r["stopped"]:
        raise ValueError("wrong response condition or termination")
    if not r["required"]:
        ok = r["exact"] and not r["called"]
        if ok != r["clean"]:
            raise ValueError("incorrect direct dispatch accounting")
        return ok
    execution = r["called"] and r["valid"] and r["computed"] and r["equivalent"] in VALID
    if execution != r["robust"] or r["joint"] != (r["called"] and r["computed"] and r["exact"]):
        raise ValueError("unsupported execution")
    return execution and r["exact"]


def observed(before, after):
    """Keep paired counts at both levels. Do not export per-root observations."""
    cells = {key: defaultdict(list) for key in PANELS}
    totals = {key: Counter() for key in PANELS}
    for field in ("panel", "documents_id", "protocol", "settings", "tier"):
        if before[field] != after[field]:
            raise ValueError("unmatched panel")
    seen = set()
    for x, y in zip(before["roots"], after["roots"], strict=True):
        if x["scenario"] in seen or any(
            x[k] != y[k] for k in ("family", "index", "scenario", "requests")
        ):
            raise ValueError("unmatched root")
        seen.add(x["scenario"])
        family = x["family"]
        member = defaultdict(list)
        for a, b in zip(x["rows"], y["rows"], strict=True):
            if any(a[k] != b[k] for k in ("member", "required", "condition")):
                raise ValueError("different paired request")
            if a["condition"] != "autonomous":
                continue
            left, right = map(success, (a, b))
            if not a["required"] and family not in ("time", "integrated"):
                k = "numeric"
                if not a["numeric"] or not b["numeric"]:
                    raise ValueError("nonnumerical request in primary contrast")
            elif a["required"] and family == "records":
                k = "current"
            else:
                continue
            member[k].append(int(right) - int(left))
            totals[k].update(
                n=1,
                before=int(left),
                after=int(right),
                gains=int(right and not left),
                losses=int(left and not right),
                ties=int(left == right),
            )
        for k, values in member.items():
            cells[k][family].append((sum(values), len(values)))
    if len(seen) != 768:
        raise ValueError("unmatched evaluation size")
    return cells, totals


def summarize(distribution):
    """Recover the reported interval from counts of whole-root draw numerators."""
    strata = distribution["strata"]
    roots = Counter()
    for family in strata.values():
        n = family["size"]
        if type(n) is not int or n <= 0:
            raise ValueError("invalid root width")
        for delta, count in family["changes"].items():
            d = int(delta)
            if abs(d) > n or type(count) is not int or count < 1:
                raise ValueError("invalid family effect")
            roots.update(
                n=count,
                presentations=n * count,
                change=d * count,
                gains=count * int(d > 0),
                losses=count * int(d < 0),
                ties=count * int(d == 0),
            )
    den = roots["presentations"]
    draws = distribution["draws"]
    if (
        not den
        or DRAWS != 2000
        or any(type(n) is not int or n <= 0 for n in draws.values())
        or sum(draws.values()) != DRAWS
    ):
        raise ValueError("wrong bootstrap size")
    values = sorted(int(k) for k, n in draws.items() for _ in range(n))
    if values[0] < -den or values[-1] > den:
        raise ValueError("invalid paired draw")
    return dict(
        delta=roots.pop("change") / den,
        **dict(roots),
        interval=[values[50] / den, values[1950] / den],
        constant_observations=values[0] == values[-1],
    )


def resample(by_family, key):
    """Sample indices in the original family and case order with the registered seed."""
    state = rng("confluence-stratified", key, DRAWS)
    strata = {}
    population = []
    for family, pairs in by_family.items():
        widths = {k for _, k in pairs}
        if len(widths) != 1:
            raise ValueError("changing denominator within family")
        effects = [d for d, _ in pairs]
        population.append(effects)
        strata[family] = dict(size=widths.pop(), changes=dict(Counter(str(d) for d in effects)))
    draws = Counter()
    for _ in range(DRAWS):
        top = sum(sum(state.choices(v, k=len(v))) for v in population)
        draws[str(top)] += 1
    return dict(strata=strata, draws=dict(draws))


def recount(before, after, registered):
    cells, totals = observed(before, after)
    result = {}
    for k in PANELS:
        seed = (
            ["extension", before["protocol"], "numeric_direct"]
            if k == "numeric"
            else "retention-current"
        )
        distribution = resample(cells[k], seed)
        paired = dict(rows=dict(totals[k]), roots=summarize(distribution))
        if paired != registered[k]:
            raise ValueError("registered paired result did not reproduce")
        result[k] = distribution
    verify(result, registered)
    return result


def verify(distributions, pairs):
    if set(distributions) != set(pairs) or set(pairs) != set(PANELS):
        raise ValueError("missing paired contrast")
    for k, (nr, n) in PANELS.items():
        v = pairs[k]["rows"]
        m = summarize(distributions[k])
        if (
            m != pairs[k]["roots"]
            or (m["n"], m["presentations"]) != (nr, n)
            or v["n"] != n
            or sum(v[t] for t in ("gains", "losses", "ties")) != n
            or v["gains"] - v["losses"] != v["after"] - v["before"]
            or m["delta"] != (v["after"] - v["before"]) / n
            or v["after"] < v["gains"]
            or v["before"] < v["losses"]
            or v["before"] + v["gains"] > n
            or any(type(z) is not int or z < 0 for z in v.values())
        ):
            raise ValueError("inconsistent whole-root comparison")
