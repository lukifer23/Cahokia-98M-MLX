"""First-slot literal alternatives on the same pre-execution trace."""

from math import sqrt
import mlx.core as mx
from scripts.iii_select import model as base
from scripts.iii_select.material import SEED

CONTEXT = ("categorical", "normalized", "pool", "reach")


def init(model, kind):
    if kind == "normalized":
        return {"delta": mx.zeros((2, 3, model.config.model.width))}
    if kind == "reach":
        p = base.initialize(model, "pool")
        p["extra"] = mx.zeros((base.HIDDEN, 2, base.CHANNELS * 2))
        return p
    return base.initialize(model, kind)


def attention(p, f):
    if "extra" not in p:
        return base.attention(p, f)
    x = f["context"]
    h = mx.conv1d(x, p["conv"], padding=2) + p["bias"]
    later = mx.pad(x, [(0, 0), (0, 4), (0, 0)])[:, 3:, :]
    qh = h + mx.conv1d(later, p["extra"])
    key = (mx.tanh(h) @ p["role"])[:, :, :1]
    role = (mx.tanh(qh) @ p["role"])[:, :, 1:]
    t = mx.arange(x.shape[1])
    distance = mx.clip(f["at"][:, :, None] - t + base.WIDTH - 1, 0, 2 * base.WIDTH - 2)
    k = key.swapaxes(1, 2) + p["rel"][distance]
    end = mx.clip(f["last"][:, None] - t, 0, base.WIDTH - 1)
    q = (role + p["end"][end]).swapaxes(1, 2)
    return tuple(mx.softmax(mx.where(f["valid"][:, None, :], v, -1e9), axis=-1) for v in (q, k))


def pool(p, f):
    q, k = attention(p, f)
    if "gram" in f:
        return 12.0 * ((q @ f["gram"]) @ k.swapaxes(-1, -2))
    emb = f["emb"]
    return (12.0 / emb.shape[-1]) * ((q @ emb) @ (k @ emb).swapaxes(-1, -2))


def normalized(f, stats):
    return (f["marker"] - stats["mean"]) / stats["std"]


def raw(kind, p, f, stats):
    n = f["at"].shape[1]
    if kind == "normalized":
        delta = normalized(f, stats) @ p["delta"].reshape(6, -1).T
        return f["base"][:, :, :n] + delta.reshape(-1, 2, 3)[:, :, :n]
    if kind in ("pool", "reach"):
        return pool(p, f)
    return base.raw(kind, p, f, stats)


def active_input(model, tokens, h, at, last):
    """Use two rectangular projections. No T by T embedding matrix on cache prefill."""
    emb = base.norm(model.embedding[tokens].astype(mx.float32))
    d = emb.shape[-1]
    x = base.norm(h.astype(mx.float32))

    def sketch(v, key):
        return v @ (mx.random.normal((d, base.CHANNELS), key=mx.random.key(key)) / sqrt(d))

    t = mx.arange(tokens.shape[1])[None, :]
    valid = (t > 0) & (t <= last[:, None])
    z = mx.concatenate([sketch(emb, SEED + 2), sketch(x, SEED + 3)], axis=-1)
    return dict(context=mx.where(valid[..., None], z, 0), emb=emb, valid=valid, at=at, last=last)
