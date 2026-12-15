"""Isolated literal scorers. All three see the same causal input and supervision."""

from math import sqrt
import mlx.core as mx
from cahokia.iii.config import OPS, ADDRESSES, PAD, CALL, SLOTS, FIELDS
from cahokia.iii.model import norm
from scripts.iii_probe.features import prefix
from scripts.iii_probe.fit import RANK
from .material import SEED

ARMS = ("categorical", "marker", "pool")
WIDTH = 64
CHANNELS = 32
HIDDEN = 64


def offsets():
    return [OPS, OPS + ADDRESSES]


def native_rows(writer):
    return mx.stack([writer[:, 0, j : j + ADDRESSES] for j in offsets()], axis=1)


def initialize(model, kind):
    d = model.config.model.width
    if kind == "categorical":
        # Retained FP32 rows, new optimizer. No data dependency on another arm.
        return dict(rows=mx.stack([model.writer.weight[j : j + 3] for j in offsets()]))
    if kind == "marker":
        return dict(
            query=mx.zeros((d, 2 * RANK)),
            key=mx.random.normal((d, RANK), key=mx.random.key(SEED)) / sqrt(d),
        )
    if kind == "pool":
        return dict(
            conv=mx.random.normal((HIDDEN, 5, 2 * CHANNELS), key=mx.random.key(SEED))
            / sqrt(10 * CHANNELS),
            bias=mx.zeros(HIDDEN),
            role=mx.random.normal((HIDDEN, 3), key=mx.random.key(SEED + 1)) / sqrt(HIDDEN),
            rel=mx.zeros(2 * WIDTH - 1),
            end=mx.zeros((WIDTH, 2)),
        )
    raise ValueError("unknown scorer")


def observation(model, ids, h, positions, last):
    """No role annotation. Use every user token and generic literal-end indices."""
    b, t = ids.shape
    d = h.shape[-1]
    if h.shape[:2] != (b, t) or positions.shape[0] != b or last.shape != (b,):
        raise ValueError("bad token alignment")
    emb = norm(model.embedding[ids].astype(mx.float32))
    x = norm(h.astype(mx.float32))

    def reduce(v, seed):
        projection = mx.random.normal((d, CHANNELS), key=mx.random.key(seed)) / sqrt(d)
        return v @ projection

    # A shared deterministic sketch reduces retained activation bytes. No lookup by text.
    projected = mx.concatenate([reduce(emb, SEED + 2), reduce(x, SEED + 3)], axis=-1)
    valid = (mx.arange(t)[None, :] > 0) & (mx.arange(t)[None, :] <= last[:, None])
    return dict(
        context=mx.where(valid[..., None], projected, 0),
        gram=(emb @ emb.swapaxes(-1, -2)) / d,
        valid=valid,
        at=positions,
        last=last,
        literal=x[mx.arange(b)[:, None], positions],
    )


def capture(model, tok, rows):
    entries = [prefix(tok, r.event.text) for r in rows]
    if any(len(tokens) > WIDTH or len(pos) != rows[0].n for tokens, pos in entries):
        raise ValueError("mixed geometry or oversized feature batch")
    ids = mx.array([tokens + [PAD] * (WIDTH - len(tokens)) for tokens, _ in entries])
    idx = mx.arange(len(rows))
    last = mx.array([len(tokens) - 1 for tokens, _ in entries])
    positions = mx.array([pos for _, pos in entries])
    clock = mx.array([r.event.clock.features() for r in rows])
    trace = []
    model.forward(ids, 2, clock=clock, trace=trace)
    h = trace[0]["output"]
    result = observation(model, ids, h, positions, last - 3)
    result["marker"] = norm(h[idx, last].astype(mx.float32))
    writer = model.writer(result["marker"]).reshape(len(rows), SLOTS, FIELDS)
    result["base"] = native_rows(writer)
    result["op"] = writer[:, 0, :OPS].argmax(axis=-1)
    mx.eval(result)
    return result


def attention(params, f):
    """One shared candidate pool and two role pools, all learned from address CE."""
    z = (
        mx.tanh(mx.conv1d(f["context"], params["conv"], padding=2) + params["bias"])
        @ params["role"]
    )
    t = mx.arange(z.shape[1])
    distance = mx.clip(f["at"][:, :, None] - t + WIDTH - 1, 0, 2 * WIDTH - 2)
    k = z[:, None, :, 0] + params["rel"][distance]
    end = mx.clip(f["last"][:, None] - t, 0, WIDTH - 1)
    q = (z[:, :, 1:] + params["end"][end]).swapaxes(1, 2)
    mask = f["valid"][:, None, :]
    return tuple(mx.softmax(mx.where(mask, v, -1e9), axis=-1) for v in (q, k))


def raw(kind, p, f, stats):
    n = f["at"].shape[1]
    if kind == "categorical":
        candidate = (f["marker"] @ p["rows"].reshape(6, -1).T).reshape(-1, 2, 3)[:, :, :n]
        return mx.concatenate([candidate, f["base"][:, :, 3:n]], axis=-1) if n > 3 else candidate
    if kind == "marker":
        x = (f["marker"] - stats["mean"]) / stats["std"]
        k = (f["literal"] - stats["center"]) / stats["scale"]
        return (x @ p["query"]).reshape(-1, 2, RANK) @ (k @ p["key"]).swapaxes(-1, -2) / sqrt(RANK)
    if kind != "pool":
        raise ValueError("wrong fitted family")
    q, k = attention(p, f)
    return 12.0 * ((q @ f["gram"]) @ k.swapaxes(-1, -2))


def replace_literals(base, scores, gain=1.0):
    """Keep the competition against constants identical, including ties."""
    n = scores.shape[-1]
    if not 1 <= n <= 32 or base.shape != (scores.shape[0], 2, ADDRESSES) or gain not in (0, 1):
        raise ValueError("incorrect literal extent or gain")
    if gain == 0:
        return base
    original = base[:, :, :n]
    change = scores - mx.max(scores, axis=-1, keepdims=True)
    return mx.concatenate(
        [mx.max(original, axis=-1, keepdims=True) + change, base[:, :, n:]], axis=-1
    )


def addresses(base, n):
    allowed = mx.array([*range(n), *range(32, 40)])
    return allowed[mx.argmax(base[:, :, allowed], axis=-1)]


def apply_first(writer, scores, gain=1.0):
    if writer.shape != (scores.shape[0], SLOTS, FIELDS):
        raise ValueError("unaligned writer")
    v = replace_literals(native_rows(writer), scores, gain)
    first = mx.concatenate([writer[:, 0, :OPS], v.reshape(len(v), -1)], axis=-1)
    return mx.concatenate([first[:, None, :], writer[:, 1:]], axis=1)


class Scorer:
    """Compose with the ordinary decoder. The only changed value goes to its dispatch callback."""

    def __init__(self, model, tok, text, kind, p, stats, gain=1):
        from cahokia.compute.integers import strict_literals

        self.base = model
        self.logits = model.logits
        self.new_cache = model.new_cache
        self.kind, self.params, self.stats, self.gain = kind, p, stats, gain
        self.active = False
        self.selected = None
        self.observed = None
        try:
            values = strict_literals(text)
        except ValueError:
            # The runtime rejects these before consulting scores.
            return
        if 2 <= len(values) <= 32:
            self.tokens, self.pos = prefix(tok, text)
            self.active = True

    def forward(self, tokens, depth, **kwargs):
        if self.active and kwargs["cache"].length == 0:
            if tokens[0].tolist() != self.tokens[:-1]:
                raise ValueError("different request")
            trace = []
            out = self.base.forward(tokens, depth, trace=trace, **kwargs)
            self.observed = observation(
                self.base,
                tokens,
                trace[0]["output"],
                mx.array([self.pos]),
                mx.array([tokens.shape[1] - 3]),
            )
            return out
        if self.active and "execute" in kwargs:
            if self.observed is None or tokens.tolist() != [[CALL]] or self.selected is not None:
                raise ValueError("unmatched or repeated dispatch")
            trace = []
            dispatch = kwargs.pop("execute")

            def choose(writer):
                f = dict(
                    self.observed,
                    base=native_rows(writer),
                    marker=norm(trace[0]["output"][:, 0].astype(mx.float32)),
                )
                scores = raw(self.kind, self.params, f, self.stats)
                revised = apply_first(writer, scores, self.gain)
                if self.gain == 0 and not mx.array_equal(writer, revised).item():
                    raise ArithmeticError("nonzero residual at initialization")
                self.selected = revised
                return dispatch(revised)

            return self.base.forward(tokens, depth, trace=trace, execute=choose, **kwargs)
        return self.base.forward(tokens, depth, **kwargs)
