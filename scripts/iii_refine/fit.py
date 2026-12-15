"""Matched auxiliary-only learning and compact, authenticated parameter trees."""

from math import isfinite
from time import monotonic
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from cahokia.iii.artifacts import check, publication, read_json, sha, sign, write_json
from scripts.iii_select.material import POINTS
from .study import home


def save(context, params, stats, scope):
    root = home() / "parameters" / context["decision"]
    values = {
        a + "." + k: v for a, p in dict(params, statistics=stats).items() for k, v in p.items()
    }
    with publication(root) as stage:
        path = stage / "aux.safetensors"
        mx.save_safetensors(str(path), values)
        meta = sign(
            dict(
                binding=context,
                scope=scope,
                sha=sha(path),
                inventory={k: list(v.shape) for k, v in values.items()},
            )
        )
        write_json(stage / "manifest.json", meta)
    restored = load(meta)
    if any(
        not mx.array_equal(v, restored[a][k]).item()
        for a, p in dict(params, statistics=stats).items()
        for k, v in p.items()
    ):
        raise ArithmeticError("changed auxiliary state")
    return meta


def load(meta):
    root = home() / "parameters" / meta["binding"]["decision"]
    check(read_json(root / "manifest.json"), check(meta)["identity"])
    path = root / "aux.safetensors"
    if sha(path) != meta["sha"] or path.is_symlink():
        raise ValueError("changed auxiliary artifact")
    values = mx.load(str(path))
    if {k: list(v.shape) for k, v in values.items()} != meta["inventory"]:
        raise ValueError("changed tensor inventory")
    result = {}
    for name, v in values.items():
        arm, k = name.split(".")
        result.setdefault(arm, {})[k] = v
    return result


def subset(f, i):
    return {k: v[i] for k, v in f.items()}


def magnitude(p):
    return mx.sqrt(sum((v * v).sum() for v in p.values()))


def train(p, objective, schedule, features, labels, validate, guard):
    count = sum(v.size for v in p.values())
    if not 0 < count < 150000 or len(schedule) != 512:
        raise ValueError("training scope")
    start = monotonic()
    initial = dict(p)
    opt = optim.Adam(learning_rate=0.002, betas=[0.9, 0.99], bias_correction=True)
    grad = mx.value_and_grad(objective)
    trace = []
    curves = {}
    taps = []
    for step, (n, idx) in enumerate(schedule, 1):
        guard()
        ix = mx.array(idx)
        loss, g = grad(p, subset(features[n], ix), labels[n][ix])
        if step == 1 and "extra" in g:
            taps = [mx.linalg.norm(g["extra"][:, i]).item() for i in (0, 1)]
            if min(taps) <= 0:
                raise ArithmeticError("inactive experimental tap")
        gn = magnitude(g)
        clipped = {k: v / mx.maximum(gn, 1.0) for k, v in g.items()}
        new = opt.apply_gradients(clipped, p)
        move = magnitude({k: new[k] - v for k, v in p.items()})
        size = magnitude(p)
        finite = mx.all(mx.stack([mx.isfinite(v).all() for v in new.values()]))
        mx.eval(new, opt.state, loss, gn, move, size, finite)
        row = [x.item() for x in (loss, gn, move, size)]
        if not finite.item() or not all(map(isfinite, row)):
            raise ArithmeticError("unstable auxiliary update")
        p = new
        trace.append(row)
        if step in POINTS:
            curves[str(step)] = validate(p)
    if opt.step.item() != 512:
        raise ArithmeticError("wrong optimizer clock")
    return p, dict(
        steps=len(trace),
        parameters=count,
        seconds=monotonic() - start,
        trace=trace,
        curves=curves,
        taps=taps,
        displacement=magnitude({k: p[k] - v for k, v in initial.items()}).item(),
        moments={k: {j: mx.linalg.norm(t).item() for j, t in opt.state[k].items()} for k in p},
    )
