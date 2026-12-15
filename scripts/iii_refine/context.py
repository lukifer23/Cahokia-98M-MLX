"""Matched context intervention. Preserve the original schedule and address loss."""

from time import monotonic
from collections import Counter
import mlx.core as mx
import mlx.nn as nn
from cahokia.iii.config import fingerprint
from scripts import iii_roles
from scripts.iii_select import learn, material
from scripts.iii_select.model import addresses, replace_literals
from scripts.iii_probe.metrics import score, comparison
from scripts.iii_probe.data import oracle_positions
from scripts.iii_probe.fit import shuffled
from . import panels, fit, selectors


def grade(events, choices):
    v = score(events, choices)
    for k, i in (("left", 0), ("right", 1)):
        c = Counter()
        for r, p in zip(events, choices, strict=True):
            c[r.event.root] += int(p[i] == r.labels[i])
        v[k + "_hits"] = list(c.values())
    return v


def compare(results):
    controls = ("pool", "categorical")
    stats = {}
    checks = {}
    for suffix in ("3", "_new3"):
        key = "deducted" + suffix
        cells = results[key]
        cand = cells["reach"]
        paired = {}
        for k in ("pool", "categorical", "normalized", "native", "shuffled"):
            for role in ("hits", "right_hits", "left_hits"):
                a, b = (dict(c, hits=c[role]) for c in (cand, cells[k]))
                paired[k + "_" + role] = comparison(a, b, [panels.VERSION, key, k, role])
        stats[key] = paired
        checks["lift" + suffix] = all(
            paired[k + "_" + role]["delta"] >= 0.10 and paired[k + "_" + role]["interval"][0] > 0
            for k in controls
            for role in ("hits", "right_hits")
        )
        checks["complete" + suffix] = all(
            cand["complete"] >= 4 + cells[k]["complete"] for k in controls
        )
        checks["both" + suffix] = all(
            cand[m] > cells[k][m] for k in controls for m in ("forward", "reverse")
        )
        checks["selective" + suffix] = paired["shuffled_hits"]["delta"] >= 0.05
        checks["transfer" + suffix] = all(
            results[t + suffix]["reach"]["both"] > results[t + suffix]["pool"]["both"]
            for t in ("taken", "away")
        )
        checks["left" + suffix] = paired["pool_left_hits"]["delta"] >= -0.02
    checks["retention"] = all(
        results[k]["reach"]["accuracy"] >= results[k]["pool"]["accuracy"] - 0.02
        for k in (
            "ordinary3",
            "ordinary_new3",
            "ordinary2",
            "ordinary_new2",
            "deducted2",
            "deducted_new2",
            "equal3",
            "equal2",
            "short2",
        )
    )
    checks["repeats"] = all(
        results[k]["reach"]["both"] >= results[k]["pool"]["both"] for k in ("repeat2", "repeat3")
    )
    target = all(
        r["accuracy"] >= 0.75 and r["bidirectional"] >= 0.75 * r["bidirectional_n"]
        for key, v in results.items()
        if key.startswith(("deducted", "taken", "away", "decreased", "deduct_"))
        for r in [v["reach"]]
    )
    return dict(
        passed=all(checks.values()),
        practical=target and all(checks.values()),
        checks=checks,
        paired=stats,
    )


def assessment(events, name, f, params, stats, tok, guard):
    n = events[0].n
    choices = {k: [] for k in ("native", "shuffled", *params)}
    focus = {k: Counter() for k in ("pool", "reach")}
    for i in range(0, len(events), 96):
        guard()
        batch = fit.subset(f, slice(i, i + 96))
        base = batch["base"]
        choices["native"].extend(addresses(base, n).tolist())
        for arm, p in params.items():
            v = selectors.raw(arm, p, batch, stats)

            def decode(x):
                return addresses(replace_literals(base, x), n).tolist()

            choices[arm].extend(decode(v))
            if arm == "reach":
                choices["shuffled"].extend(
                    decode(shuffled(v.swapaxes(1, 2), material.SEED, name + str(i)).swapaxes(1, 2))
                )
            if arm in focus:
                q, k = (a.argmax(axis=-1).tolist() for a in selectors.attention(p, batch))
                for row, a, b in zip(events[i : i + 96], q, k, strict=True):
                    keys, refs = oracle_positions(tok, row.event.text)
                    if name.startswith(("deduct", "subtract", "tail", "taken", "away")):
                        refs.reverse()
                    focus[arm].update(
                        n=1,
                        keys=int(keys == b),
                        left=int(refs[0] == a[0]),
                        right=int(refs[1] == a[1]),
                        duplicate=int(a[0] == a[1]),
                    )
    return {arm: grade(events, c) for arm, c in choices.items()}, focus


def run(model, tok, aux, sealed, scope, ctx, guard):
    begin = monotonic()
    specs = aux["specs"]
    train = {}
    labels = {}
    valid = {}
    for n in (2, 3):
        rows = list(iii_roles.training(specs, n))
        train[n] = learn.gather(model, tok, rows, guard)
        labels[n] = mx.array([list(r.labels) for r in rows])
        valid["fit" + str(n)] = (train[n], labels[n])
    for tag, events in panels.validation(specs):
        valid[tag] = (
            learn.gather(model, tok, events, guard),
            mx.array([list(r.labels) for r in events]),
        )
    stream = list(material.order({n: len(v) for n, v in labels.items()}))
    if fingerprint(stream) != sealed["order"]:
        raise ValueError("schedule mismatch")
    stats = learn.statistics(train)
    f = fit.subset(train[3], slice(96))
    init = {k: selectors.init(model, k) for k in selectors.CONTEXT}
    if not mx.array_equal(selectors.pool(init["pool"], f), selectors.pool(init["reach"], f)).item():
        raise ArithmeticError("changed initialization")
    prep = monotonic() - begin
    params = {}
    reports = {}
    for k, p in init.items():

        def objective(p, x, y):
            return nn.losses.cross_entropy(selectors.raw(k, p, x, stats), y, reduction="mean")

        def validate(p):
            hits = {}
            for name, (x, y) in valid.items():
                count = 0
                for i in range(0, len(y), 192):
                    guard()
                    batch = fit.subset(x, slice(i, i + 192))
                    v = selectors.raw(k, p, batch, stats)
                    pred = addresses(replace_literals(batch["base"], v), v.shape[-1])
                    count += mx.all(pred == y[i : i + 192], axis=1).sum().item()
                hits[name] = [count, len(y)]
            return hits

        params[k], reports[k] = fit.train(p, objective, stream, train, labels, validate, guard)
        for tag, w in (("first", p), ("last", params[k])):
            v = selectors.raw(k, w, f, stats)
            reports[k][tag] = dict(
                rms=mx.sqrt(mx.mean(v * v)).item(), spread=mx.std(v, axis=-1).mean().item()
            )
    del train, valid
    meta = fit.save(ctx, params, stats, scope)
    params = fit.load(meta)
    stats = params.pop("statistics")
    results = {}
    focus = {}
    short = [r for s in specs if s["split"] == "short" for r in material.variants(s, "short")]
    for name, rows in [*panels.panels(sealed["groups"]), ("short2", short)]:
        x = learn.gather(model, tok, rows, guard)
        results[name], focus[name] = assessment(rows, name, x, params, stats, tok, guard)
    return dict(
        arms=reports,
        parameters=meta,
        results=results,
        focus=focus,
        decision=compare(results),
        feature_std=stats["std"].item(),
        marker_rms=mx.sqrt(mx.mean(f["marker"] ** 2)).item(),
        prep=prep,
        seconds=monotonic() - begin,
    )
