"""Fresh Muon and AdamW states. Only the selected groups advance on an application."""

import math

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from cahokia.optim import DecoupledMuon

from .spec import MODEL, inventory

RATES = (0.015, 0.001, 0.001, 0.0006)
CLIP = 1.0
OWNERS = {n: g for n, (_, _, g) in inventory()[0].items()}
EVENT_ROOTS = frozenset(n.split(".")[0] for n, g in OWNERS.items() if g == 3)


def multiplier(step, warmup, progress):
    if step <= 0 or not 0 <= progress <= 1:
        raise ValueError("invalid learning-rate clock")
    if step < warmup:
        return 0.05 + 0.95 * step / warmup
    if progress <= 0.75:
        return 1.0
    return 0.1 + 0.9 * (1 + math.cos(math.pi * (progress - 0.75) * 4)) * 0.5


def rates(cursor, item, target):
    if item.stream in ("instruction", "replay") or cursor.instruction:
        return tuple(x * 0.08 for x in RATES)
    fraction = cursor.text / target
    shared = multiplier(cursor.update + 1, 1024, fraction)
    event = multiplier(cursor.events + 1, 256, fraction)
    return tuple(rate * (event if i == 3 else shared) for i, rate in enumerate(RATES))


def active(params, structured):
    return params if structured else {k: v for k, v in params.items() if k not in EVENT_ROOTS}


def component(name):
    key = name.split(".")
    if key[0] == "blocks":
        return "shared" if int(key[1]) in (MODEL.shared_start, MODEL.shared_start + 1) else "outer"
    if name in (
        "answer.gain",
        "answer.output",
        "answer.route",
        "interface.carry",
        "interface.periods",
    ):
        return name
    return key[0]


def vector_norms(flat):
    components = {}
    for name, t in flat.items():
        components.setdefault(component(name), []).append(mx.sum(mx.square(t.astype(mx.float32))))
    return {name: mx.sqrt(mx.sum(mx.stack(sums))) for name, sums in components.items()}


def validate(opt, clocks):
    actual = {
        name: (v.shape, "U64" if v.dtype == mx.uint64 else "F32" if v.dtype == mx.float32 else "?")
        for name, v in tree_flatten(opt.state)
    }
    if actual != MODEL.optimizer_inventory() or [o.step.item() for o in opt.groups] != clocks:
        raise ValueError("optimizer ownership, type or clock mismatch")


class Hybrid:
    def __init__(self, model):
        def adam(rate, decay):
            return optim.AdamW(rate, betas=[0.9, 0.95], weight_decay=decay, bias_correction=False)

        self.groups = (
            DecoupledMuon(RATES[0], weight_decay=0.01, ns_steps=3),
            adam(RATES[1], 0.01),
            adam(RATES[2], 0.0),
            adam(RATES[3], 0.01),
        )
        weights = dict(tree_flatten(model.trainable_parameters()))
        if weights.keys() != OWNERS.keys():
            raise ValueError("incomplete optimizer partition")
        for i, group in enumerate(self.groups):
            group.init({n: t for n, t in weights.items() if OWNERS[n] == i})
        validate(self, [0] * 4)

    @property
    def state(self):
        return {"states": [g.state for g in self.groups]}

    def restore(self, flat, clocks):
        if set(flat) != MODEL.optimizer_inventory().keys():
            raise ValueError("incomplete restore")
        for i, g in enumerate(self.groups):
            prefix = f"states.{i}."
            for k, v in g.state.items():
                if isinstance(v, dict):
                    for m in v:
                        v[m] = flat[prefix + k + "." + m]
                else:
                    g.state[k] = flat[prefix + k]
        validate(self, clocks)

    def apply(self, model, gradients, norm, lr, structured, measure=False):
        weights = dict(tree_flatten(active(model.trainable_parameters(), structured)))
        grads = dict(tree_flatten(gradients))
        if weights.keys() != grads.keys():
            raise ValueError("gradient group mismatch")
        clipped = mx.minimum(1.0, CLIP / mx.maximum(norm, 1e-12))
        updated = {}
        states = []
        for i, g in enumerate(self.groups):
            if i == 3 and not structured:
                continue
            part = {n: t * clipped for n, t in grads.items() if OWNERS[n] == i}
            g.learning_rate = lr[i]
            updated.update(g.apply_gradients(part, weights))
            states.append(g.state)
        if updated.keys() != weights.keys():
            raise ValueError("unapplied weights")
        model.update(tree_unflatten(updated))
        finite = mx.all(
            mx.stack(
                [
                    mx.all(mx.isfinite(v))
                    for _, v in tree_flatten([updated, states])
                    if v.dtype != mx.uint64
                ]
            )
        )
        if not measure:
            return finite, {}
        magnitude = vector_norms(weights)
        delta = vector_norms({n: t - weights[n] for n, t in updated.items()})
        return finite, {name: mx.stack([magnitude[name], value]) for name, value in delta.items()}
