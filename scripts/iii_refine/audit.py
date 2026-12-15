"""Denominators from actual autonomous observations. Exact edge packing without a MILP dependency."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from cahokia.iii.admission import stored_review, run_path
from cahokia.iii.artifacts import check, read_json
from cahokia.iii.config import fingerprint
from cahokia.iii.scoring import aggregate, root_scores, VALID
from cahokia.iii.batch import event_batch, arithmetic
from cahokia.iii.manager import history, receipts
from cahokia.iii.state import opening_batch
from cahokia.iii.protocol import validate
from scripts.iii_probe.data import edge, eligible
from scripts.iii_analysis.probes import record
from scripts.iii_route.study import PARENT, CONTROL
from scripts.iii_pair import window


def population(roots):
    total = Counter()
    family = defaultdict(Counter)
    seen = set()
    for root in roots:
        k = root["scenario"]
        if k in seen:
            raise ValueError("duplicate scenario")
        seen.add(k)
        rows = root["rows"]
        if [[r["member"], r["condition"], r["required"]] for r in rows] != root["requests"]:
            raise ValueError("misaligned requests")
        auto = [r for r in rows if r["condition"] == "autonomous"]
        if len({r["member"] for r in auto}) != len(auto):
            raise ValueError("duplicate autonomous member")
        c = Counter()
        for r in auto:
            req, call, ok = r["required"], r["called"], r["exact"]
            if (
                r["clean"] != (ok and not call)
                or r["joint"] != (call and r["computed"] and ok)
                or r["stopped"] != (r["stop"] == "turn")
                or (ok and not r["stopped"])
                or r["valid"] != (r["status"] == "ok")
                or call != (r["status"] is not None)
                or (r["computed"] and not (req and call and r["valid"]))
                or r["robust"] != (r["computed"] and r["equivalent"] in VALID)
            ):
                raise ValueError("inconsistent autonomous evidence")
            c.update(
                direct=int(not req),
                clean=int(not req and r["clean"]),
                false=int(not req and call),
                miss=int(not req and not call and not ok),
                required=int(req),
                called=int(req and call),
                declined_exact=int(req and not call and ok),
                declined_wrong=int(req and not call and not ok),
                valid=int(req and r["valid"]),
                false_valid=int(not req and r["valid"]),
                supported=int(r["robust"]),
                accidental=int(r["equivalent"] == "accidental"),
                untested=int(r["equivalent"] == "untested"),
                wrong_value=int(req and r["valid"] and not r["computed"]),
                joint=int(r["robust"] and r["joint"]),
                accidental_joint=int(r["equivalent"] == "accidental" and r["joint"]),
            )
        core = aggregate(auto)
        if (
            c["direct"] != c["clean"] + c["false"] + c["miss"]
            or c["required"] != c["called"] + c["declined_exact"] + c["declined_wrong"]
            or c["valid"] != c["supported"] + c["accidental"] + c["untested"] + c["wrong_value"]
            or (c["direct"], c["clean"])
            != (core["correct_direct"]["total"], core["correct_direct"]["hits"])
            or c["false"] != core["false_calls"]["hits"]
            or c["called"] != core["call_recall"]["hits"]
        ):
            raise ArithmeticError("different production denominators")
        if root["family"] == "invariance":
            c["historical_invariance"] += int(root_scores("invariance", rows)["invariance"])
            c["supported_invariance"] += int(
                bool(auto)
                and all((r["joint"] and r["robust"]) if r["required"] else r["clean"] for r in auto)
            )
        family[root["family"]].update(c)
        total.update(c)
    return dict(total=total, family=dict(family))


def check_legacy(v2, old):
    for now, before in [
        (v2["total"], old["total"]),
        *[(v2["family"][k], v) for k, v in old["family"].items()],
    ]:
        v = dict(now)
        v["clean"] += now["declined_exact"]
        v["valid"] += now["false_valid"]
        v["called"] += now["false"]
        if any(v[k] != count for k, count in before.items()):
            raise ValueError("legacy evidence mismatch")


def baselines():
    prod = check(read_json(run_path() / "lineage.json"))
    parent = stored_review(prod, window.SCIENCE)
    control = record("science-control")[0]
    validate(control)
    if (
        parent["binding"]["checkpoint"] != PARENT
        or control["binding"]["checkpoint"] != CONTROL
        or any(parent[k] != control[k] for k in ("panel", "protocol", "documents_id"))
    ):
        raise ValueError("unmatched historical scope")
    return parent, control


def pack(pool):
    """Maximum independent set of the triangle conflict graph. Branch on every contested edge."""
    adj = defaultdict(set)
    for a, b in sorted(pool):
        if a >= b:
            raise ValueError("need sorted distinct edges")
        adj[a].add(b)
    triples = sorted((a, b, c) for a, b in pool for c in adj[a] & adj[b] if eligible((a, b, c)))
    keys = [set(combinations(v, 2)) for v in triples]
    conflict = [{j for j, w in enumerate(keys) if i != j and k & w} for i, k in enumerate(keys)]

    @lru_cache(None)
    def solve(remaining):
        if not remaining:
            return ()
        i = max(sorted(remaining), key=lambda j: len(conflict[j] & remaining))
        if not conflict[i] & remaining:
            return tuple(sorted(remaining))
        rest = remaining - {i}
        take = (i, *solve(rest - conflict[i]))
        skip = solve(rest)
        return max(take, skip, key=len)

    selected = [triples[i] for i in solve(frozenset(range(len(triples))))]
    if len({p for t in selected for p in combinations(t, 2)}) != 3 * len(selected):
        raise ArithmeticError("edge reuse")
    return len(triples), selected


def inventory(cfg, tok, engine, old, guard):
    from scripts.iii_foundation.binding import _available, panel
    from scripts.iii_route import display, fit
    from scripts.iii_route.fit_scores import unpack
    from scripts.iii_analysis.curriculum import identities

    pool = set(_available(cfg, tok, engine))
    counts = [len(pool)]
    prior = [
        *[p.events for _, p in panel(cfg, tok, engine)],
        *display.panel(cfg, tok, engine, guard)[0],
    ]
    for cells in fit.receipt("prepare-fit")[2]["panel"].values():
        prior.extend([unpack(e) for e in g] for g in cells)
    for g in prior:
        pool.difference_update(identities(g))
    counts.append(len(pool))
    for group in (
        old["prepare-probe"]["specs"],
        old["fit-seal"]["material"]["specs"],
        old["fit-role-seal"]["panel"]["groups"],
    ):
        for s in group:
            for k in ("values", "extra", "wide"):
                if s.get(k):
                    pool.difference_update(edge(a, b) for a, b in combinations(s[k], 2))
        counts.append(len(pool))
    n, triples = pack(pool)
    left = pool - {e for v in triples for e in combinations(v, 2)}
    return dict(
        remaining=counts,
        cliques=n,
        maximum=len(triples),
        triples=triples,
        pairs=sorted(left),
        digest=fingerprint([triples, sorted(left)]),
    )


def exposure(cfg, tok, engine, guard):
    prod, parent = window.production(
        cfg, check(read_json(window.directory() / "window.json"), window.WINDOW)
    )
    paths, committed, _, attempted = history(run_path(), parent, prod)
    if len(committed) != attempted:
        raise ValueError("incomplete journal")
    index = 0
    counts = Counter()
    out = {}
    used = set()
    for path in paths:
        for row in receipts(path):
            if row["stream"] != "event":
                continue
            if index % 64 == 0:
                guard()
            fresh = row["update"] > parent["progress"]["opening"]
            batch = (
                event_batch(cfg, tok, engine, 0, index)
                if fresh
                else opening_batch(cfg, tok, engine)
            )
            if row["work"] != batch.identity or row["exposure"] != dict(batch.exposure()):
                raise ValueError("changed event work")
            for ex in batch.examples:
                e = ex.event
                used.update(edge(a, b) for _, a, b in arithmetic(e))
                if fresh and e.program:
                    counts[e.family] += 1
                    if abs(int(e.answer)) >= 100:
                        counts[e.family + "_long"] += 1
            index += fresh
            if index in (518, 2096):
                out[str(index)] = dict(counts)
    if index != 2096:
        raise ValueError("wrong coverage")
    return out, used


def audit(cfg, tok, engine, old, guard):
    counts = {}
    for name, record in zip(("native", "control"), baselines(), strict=True):
        value = population(record["roots"])
        check_legacy(value, old["fit-retention"]["retention"][name])
        counts[name] = value
    inventory0 = inventory(cfg, tok, engine, old, guard)
    training, used = exposure(cfg, tok, engine, guard)
    if any(tuple(p) in used for p in inventory0["pairs"]) or any(
        e in used for t in inventory0["triples"] for e in combinations(t, 2)
    ):
        raise ValueError("training collision")
    return dict(counts=counts, inventory=inventory0, exposure=training)
