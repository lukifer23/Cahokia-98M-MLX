"""Confluence extends the shared III forward without copying its block or execution loop."""

import mlx.core as mx
import mlx.nn as nn
from cahokia.iii.config import DIGITS, PLACES, OPS
from cahokia.iii.model import CahokiaIII, norm
from scripts.iii_select.model import attention, native_rows
from scripts.iii_select.material import SEED
from .spec import PREFIX, config


class Remaining(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.weight = layer.weight
        self.remaining = mx.zeros((layer.weight.shape[0], PLACES + 1))

    def __call__(self, x):
        # These features are already causal in PlaceReader. Never use response lengths.
        occupied = x[..., :PLACES].sum(axis=-1)
        emitted = mx.round(PLACES * x[..., 14])
        left = mx.clip(occupied - emitted, 0, PLACES)
        features = (left[..., None] == mx.arange(PLACES + 1)).astype(x.dtype)
        return x @ self.weight.T + features @ self.remaining.T


def boundaries(ids, last):
    t = mx.arange(ids.shape[1])[None, :]
    valid = (t > 0) & (t <= last[:, None])
    digits = mx.any(ids[..., None] == mx.array(DIGITS), axis=-1) & valid
    ends = digits & ~mx.pad(digits[:, 1:], [(0, 0), (0, 1)])
    order = mx.cumsum(ends.astype(mx.int32), axis=1)
    slots = mx.arange(1, 33)[None, :, None]
    at = mx.where(ends[:, None, :] & (order[:, None, :] == slots), t[:, None, :], 0).max(axis=-1)
    return valid, at


def sketch(x, seed):
    d = x.shape[-1]
    return x @ (mx.random.normal((d, 32), key=mx.random.key(seed)) / d**0.5)


class Confluence(CahokiaIII):
    def __init__(self, selector):
        from cahokia.iii.config import Config

        super().__init__(Config.load())
        if {k: v.shape for k, v in selector.items()} != PREFIX:
            raise ValueError("wrong addressing basis")
        self._config = config()
        self.selector = dict(selector)
        self.blend = mx.zeros((2, 64))
        self.reader.progress = Remaining(self.reader.progress)
        self.parameter_inventory()

    def select(self, raw, ids, first, last, marker):
        valid, at = boundaries(ids, last)
        live = at > 0
        emb = norm(self.embedding[ids].astype(mx.float32))
        state = norm(first.astype(mx.float32))
        context = mx.concatenate([sketch(emb, SEED + 2), sketch(state, SEED + 3)], axis=-1)
        context = mx.where(valid[..., None], context, 0)
        q, k = attention(self.selector, dict(at=at, last=last, valid=valid, context=context))
        # Associate before contraction to bound workspace at long contexts.
        alt = (12.0 / emb.shape[-1]) * ((q @ emb) @ (k @ emb).swapaxes(-1, -2))
        # Soft signed residual. Initially identically zero with a live derivative.
        query = mx.concatenate(
            [
                sketch(norm(marker.astype(mx.float32)), SEED + 3),
                mx.mean(q @ context[:, :, 32:], axis=1),
            ],
            axis=-1,
        )
        g = mx.tanh(query @ self.blend.T)[:, :, None]
        base = native_rows(raw)
        old = base[:, :, :32]
        eligible = live[:, None, :] & (live.sum(axis=-1)[:, None, None] >= 2)

        def peak(v):
            return mx.max(mx.where(eligible, v, -1e9), axis=-1, keepdims=True)

        z = old + g * (alt - old)
        # Only redistribute competing literals. Keep the strongest literal on its
        # original scale relative to constants and initial registers.
        scores = mx.where(eligible, z + (peak(old) - peak(z)), old)
        first_slot = mx.concatenate([scores, base[:, :, 32:]], axis=-1)
        first_slot = mx.concatenate(
            [raw[:, 0, :OPS], first_slot.reshape(ids.shape[0], -1)], axis=-1
        )
        return mx.concatenate([first_slot[:, None], raw[:, 1:]], axis=1)

    def forward(self, tokens, depth=2, **kwargs):
        cache = kwargs.get("cache")
        pos = kwargs.get("positions")
        prefill = cache is not None and not cache.length
        call = kwargs.get("execute")
        if not prefill and pos is None:
            return super().forward(tokens, depth, **kwargs)
        trace = kwargs.get("trace")
        if trace is None:
            trace = []
        kwargs["trace"] = trace
        start = len(trace)
        idx = mx.arange(tokens.shape[0])

        def choose(raw):
            first = trace[start]["output"]
            marker = first[idx, mx.clip(pos, 0, tokens.shape[1] - 1)]
            if cache is not None and not prefill:
                ids, h = cache.address_prefix
                last = mx.full((ids.shape[0],), ids.shape[1] - 3, dtype=mx.int32)
            else:
                ids, h, last = tokens, first, pos - 3
            revised = self.select(raw, ids, h, last, marker)
            return mx.where((pos >= 0)[:, None, None], revised, raw)

        if call is not None:
            kwargs["execute"] = lambda raw: call(choose(raw))
        out = super().forward(tokens, depth, **kwargs)
        if prefill:
            cache.address_prefix = (tokens, trace[start]["output"])
        if pos is not None and call is None:
            out = out._replace(writer=choose(out.writer))
        return out
