"""One simultaneous design, sequential fits. Detached frozen observations live only in RAM."""

from time import monotonic
import math

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from cahokia.iii.artifacts import check, read_json, publication, sha, sign, write_json
from cahokia.iii.config import fingerprint
from scripts.iii_probe.fit import shuffled
from scripts.iii_probe.metrics import comparison, score
from scripts.iii_probe.study import home
from .material import batches, order, POINTS, SEED, STEPS
from .model import ARMS, capture, initialize, addresses, replace_literals, raw


def gather(model, tok, events, guard):
    parts = []
    for i in range(0, len(events), 16):
        guard()
        parts.append(capture(model, tok, events[i : i + 16]))
    x = {k: mx.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
    mx.eval(x)
    if not mx.all(mx.stack([mx.isfinite(v).all() for v in x.values()])).item():
        raise ArithmeticError("invalid feature")
    return x


def statistics(train):
    s = {}
    for field, a, b in (("marker", "mean", "std"), ("literal", "center", "scale")):
        rows = mx.concatenate(
            [f[field].reshape(-1, f[field].shape[-1]) for f in train.values()], axis=0
        )
        s[a] = rows.mean(axis=0)
        s[b] = mx.sqrt(mx.mean((rows - s[a]) ** 2) + 1e-6)
    mx.eval(s)
    return s


def curve(params, kind, x, y, stats, guard):
    hits = []
    for i in range(0, len(y), 128):
        guard()
        features = {k: v[i : i + 128] for k, v in x.items()}
        pred = raw(kind, params, features, stats).argmax(axis=-1)
        hits.append(mx.all(pred == y[i : i + 128], axis=1))
    return dict(n=len(y), correct=mx.concatenate(hits).sum().item())


def train(model, kind, train_x, valid_x, y, stats, schedule, guard):
    params = initialize(model, kind)
    count = sum(v.size for v in params.values())
    if count > 250000:
        raise ValueError("excess auxiliary capacity")
    opt = optim.Adam(learning_rate=0.002, betas=[0.9, 0.99], bias_correction=True)

    def objective(p, f, labels):
        logits = raw(kind, p, f, stats)
        return nn.losses.cross_entropy(logits, labels, reduction="mean")

    grad = mx.value_and_grad(objective)
    trace = []
    learning = {}
    start = monotonic()
    for step, (n, ix) in enumerate(schedule, 1):
        guard()
        ix = mx.array(ix)
        f = {k: v[ix] for k, v in train_x[n].items()}
        value, g = grad(params, f, y["train", n][ix])
        norm = mx.sqrt(sum((v * v).sum() for v in g.values()))
        g = {k: v / mx.maximum(norm, 1.0) for k, v in g.items()}
        params = opt.apply_gradients(g, params)
        finite = mx.all(mx.stack([mx.isfinite(v).all() for v in params.values()]))
        mx.eval(value, params, opt.state, norm, finite)
        loss, gn = value.item(), norm.item()
        if not (finite.item() and math.isfinite(loss) and math.isfinite(gn)):
            raise ArithmeticError("unstable auxiliary optimizer")
        trace.append((loss, gn))
        if step in POINTS:
            learning[str(step)] = {
                mode + str(n): curve(params, kind, features[n], y[mode, n], stats, guard)
                for n in (2, 3)
                for mode, features in (("train", train_x), ("validation", valid_x))
            }
    if step != STEPS or opt.step.item() != STEPS:
        raise ValueError("wrong auxiliary update count")
    return params, dict(
        parameters=count, steps=step, seconds=monotonic() - start, trace=trace, learning=learning
    )


def archive(context, params, stats, scope):
    root = home() / "parameters" / context["decision"]
    with publication(root) as d:
        matrix = {
            f"{arm}.{k}": t
            for arm, m in dict(params, statistics=stats).items()
            for k, t in m.items()
        }
        mx.save_safetensors(str(d / "readouts.safetensors"), matrix)
        metadata = sign(
            dict(
                binding=context,
                scope=scope,
                sha=sha(d / "readouts.safetensors"),
                inventory={k: list(t.shape) for k, t in matrix.items()},
            )
        )
        write_json(d / "manifest.json", metadata)
    return metadata


def load(meta):
    path = home() / "parameters" / meta["binding"]["decision"]
    check(read_json(path / "manifest.json"), check(meta)["identity"])
    target = path / "readouts.safetensors"
    if sha(target) != meta["sha"]:
        raise ValueError("changed parameters")
    values = mx.load(str(target))
    if {k: list(v.shape) for k, v in values.items()} != meta["inventory"]:
        raise ValueError("wrong learned inventory")
    result = {k: {} for k in (*ARMS, "statistics")}
    for key, value in values.items():
        arm, k = key.split(".")
        result[arm][k] = value
    stats = result.pop("statistics")
    return result, stats


def assess(events, f, params, stats, key, guard):
    n = events[0].n
    predictions = {k: [] for k in ("native", *ARMS, "shuffled", "marker_shuffled", "fixed")}
    for i in range(0, len(events), 128):
        guard()
        batch = {k: v[i : i + 128] for k, v in f.items()}
        base = batch["base"]
        predictions["native"].extend(addresses(base, n).tolist())
        predictions["fixed"].extend([[0, 1]] * len(base))
        for arm, p in params.items():
            logits = raw(arm, p, batch, stats)
            v = replace_literals(base, logits)
            predictions[arm].extend(addresses(v, n).tolist())
            if arm in ("pool", "marker"):
                changed = shuffled(logits.swapaxes(1, 2), SEED, key + str(i)).swapaxes(1, 2)
                predictions["shuffled" if arm == "pool" else "marker_shuffled"].extend(
                    addresses(replace_literals(base, changed), n).tolist()
                )
    return {
        arm: score(events, v, equivalent=key.startswith("add")) for arm, v in predictions.items()
    }


def gate(results, arm):
    def diff(task, ref):
        return results[task][arm]["accuracy"] - results[task][ref]["accuracy"]

    primary = results["base3"]
    shuffle_name = "shuffled" if arm == "pool" else "marker_shuffled"
    stats = {
        r: comparison(primary[arm], primary[r], ["aux", arm, r])
        for r in ("native", "categorical", "fixed", shuffle_name)
    }
    names = results["names3"]
    named = {
        r: comparison(names[arm], names[r], ["names", arm, r]) for r in ("native", "categorical")
    }
    controls = ("native", "categorical")
    g = dict(
        lift=min(stats[k]["delta"] for k in (*controls, "fixed")) >= 0.10,
        positive=min(stats[k]["interval"][0] for k in controls) > 0,
        directions=all(
            primary[arm][metric] > primary[k][metric]
            for k in controls
            for metric in ("left", "right", "forward", "reverse")
        ),
        roots=all(primary[arm]["complete"] >= 4 + primary[k]["complete"] for k in controls),
        names=min(diff("names3", r) for r in (*controls, "fixed")) >= 0.10
        and min(named[k]["interval"][0] for k in controls) > 0,
        selective=stats[shuffle_name]["delta"] >= 0.05,
        familiar=min(diff(t, k) for t in ("short2", "base2") for k in controls) >= -0.02,
    )
    return dict(checks=g, passed=all(g.values()), primary=stats, names=named)


def run(model, tok, material, context, scope, guard):
    start = monotonic()
    plan = dict(batches(material["specs"]))
    y = {}
    data = {"train": {}, "validation": {}}
    for mode in data:
        for n in (2, 3):
            events = plan[mode + str(n)]
            data[mode][n] = gather(model, tok, events, guard)
            y[mode, n] = mx.array([list(e.labels) for e in events])
    stream = list(order({n: len(y["train", n]) for n in (2, 3)}))
    if fingerprint(stream) != material["order"]:
        raise ValueError("wrong auxiliary schedule")
    stats = statistics(data["train"])
    reports = {}
    params = {}
    prep = monotonic() - start
    for arm in ARMS:
        params[arm], reports[arm] = train(
            model, arm, data["train"], data["validation"], y, stats, stream, guard
        )
    meta = archive(context, params, stats, scope)
    retained, norms = load(meta)
    if not all(
        mx.array_equal(v, retained[k][j]).item() for k, m in params.items() for j, v in m.items()
    ):
        raise ValueError("auxiliary restore failed")
    del data
    results = {}
    for key, events in plan.items():
        if key.startswith(("train", "validation", "direct")):
            continue
        x = gather(model, tok, events, guard)
        results[key] = assess(events, x, retained, norms, key, guard)
        del x
    return dict(
        preparation=prep,
        seconds=monotonic() - start,
        arms=reports,
        parameters=meta,
        results=results,
        decisions={arm: gate(results, arm) for arm in ("marker", "pool")},
    )
