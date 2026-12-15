"""Small supervised probes. Nothing here owns a campaign parameter or optimizer."""

from math import sqrt
from random import Random

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from cahokia.iii.config import fingerprint

SEEDS = (731, 967)
RANK = 32
STEPS = 256


def shuffle(keys, seed):
    """Within a prompt, destroy identity-to-address alignment, retaining the entire key bag."""
    b, n, _ = keys.shape
    r = Random(seed)
    idx = mx.array([r.sample(range(n), n) for _ in range(b)])
    return keys[mx.arange(b)[:, None], idx]


def transform(x, stats=None):
    if stats is None:
        mean = mx.mean(x, axis=tuple(range(x.ndim - 1)), keepdims=True)
        scale = mx.sqrt(mx.mean(mx.square(x - mean)) + 1e-6)
        stats = (mean, scale)
    return (x - stats[0]) / stats[1], stats


def scores(p, x, k=None):
    if k is None:
        return (x @ p["roles"]).reshape(len(x), -1, len(p["bias"])) + p["bias"]
    q = (x @ p["roles"]).reshape(len(x), -1, RANK)
    return q @ (k @ p["key"]).swapaxes(1, 2) / sqrt(RANK)


def fit(x, y, n, seed, guard, k=None, steps=STEPS):
    if y.ndim != 2 or len(x) != len(y) or y.min().item() < 0 or y.max().item() >= n:
        raise ValueError("wrong supervised address inventory")
    roles = y.shape[1]
    size = x.shape[-1]
    x, c = transform(x)
    if k is not None:
        k, d = transform(k)
        p = {
            "roles": mx.random.normal((size, RANK * roles), key=mx.random.key(seed)) / sqrt(size),
            "key": mx.random.normal((k.shape[-1], RANK), key=mx.random.key(seed + 1))
            / sqrt(k.shape[-1]),
        }
    else:
        d = None
        p = {"roles": mx.zeros((size, n * roles)), "bias": mx.zeros(n)}
    opt = optim.Adam(learning_rate=0.002, betas=[0.9, 0.99], bias_correction=True)
    r = Random(seed)
    ids = list(range(len(x)))

    def loss(params, ix):
        logits = scores(params, x[ix], None if k is None else k[ix])
        return nn.losses.cross_entropy(logits, y[ix], reduction="mean") + 0.00001 * sum(
            (v * v).sum() for v in params.values()
        )

    grad = mx.value_and_grad(loss)
    curve = {}
    for t in range(1, steps + 1):
        if t % 16 == 1:
            guard()
        ix = mx.array(r.choices(ids, k=96))
        value, g = grad(p, ix)
        p = opt.apply_gradients(g, p)
        mx.eval(p, opt.state, value)
        if t in (1, 32, 128, steps):
            curve[str(t)] = value.item()
    if not mx.all(mx.stack([mx.all(mx.isfinite(v)) for v in p.values()])).item():
        raise ArithmeticError("nonfinite diagnostic fit")
    return dict(params=p, center=c, candidates=d), dict(
        count=sum(v.size for v in p.values()), objective=curve, steps=steps
    )


def predict(readout, x, k=None):
    z, _ = transform(x, readout["center"])
    if k is not None:
        k, _ = transform(k, readout["candidates"])
    return scores(readout["params"], z, k)


def shuffled(k, seed, split):
    return shuffle(k, int(fingerprint(["scramble", split, seed])[:12], 16))
