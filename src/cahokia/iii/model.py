"""Cahokia III hybrid backbone. One set of weights and one cache slot per invocation."""

import math
from dataclasses import dataclass
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import checkpoint
from mlx.utils import tree_flatten

from cahokia.model import EPSILON, Linear
from cahokia.model.delta import delta_memory

from .config import CALL, CLOCK_SIZE, DOC, FIELDS, RETURN_SIZE, SLOTS, Config
from .reader import PlaceReader, Progress, progress


def norm(x):
    return mx.fast.rms_norm(x, None, EPSILON)


def scale(x):
    return mx.sqrt(mx.mean(mx.square(x.astype(mx.float32)), axis=-1, keepdims=True) + EPSILON)


@dataclass
class Cache:
    owner: object
    depth: int
    capacity: int
    offset: int
    slots: tuple
    length: int = 0
    segment: mx.array | None = None
    signature: tuple | None = None
    reading: mx.array | None = None
    reader: Progress | None = None


class Forward(NamedTuple):
    hidden: mx.array
    writer: mx.array | None
    places: mx.array | None
    active: mx.array | None


def attention(q, k, v, mask, reference):
    factor = q.shape[-1] ** -0.5
    if reference:
        groups = q.shape[1] // k.shape[1]
        scores = q.astype(mx.float32) @ mx.repeat(k.astype(mx.float32), groups, 1).swapaxes(-1, -2)
        probs = mx.softmax(mx.where(mask, scores * factor, -mx.inf), axis=-1)
        return (probs @ mx.repeat(v.astype(mx.float32), groups, 1)).astype(q.dtype)
    if q.shape[2] <= 8:
        # Keep a VJP for short queries. Fold query groups into the short row
        # dimension rather than expanding every key and value along the cache.
        batch, heads, length, dim = q.shape
        kv = k.shape[1]
        rows = (batch, kv, heads // kv * length)
        query = q.astype(mx.float32).reshape(*rows, dim)
        scores = query @ k.astype(mx.float32).swapaxes(-1, -2)
        scores = scores.reshape(batch, heads, length, k.shape[2])
        weights = mx.softmax(mx.where(mask, scores * factor, -mx.inf), axis=-1)
        return (
            (weights.reshape(*rows, k.shape[2]) @ v.astype(mx.float32))
            .reshape(q.shape)
            .astype(q.dtype)
        )
    return mx.fast.scaled_dot_product_attention(q, k, v, mask=mask, scale=factor)


def append_kv(previous, k, v, tags):
    pk, pv, pt = previous
    return mx.concatenate([pk, k], 2), mx.concatenate([pv, v], 2), mx.concatenate([pt, tags], 1)


class Mixer(nn.Module):
    def __init__(self, spec, index, key):
        super().__init__()
        self._spec = spec
        self._kind = spec.layout[index]
        self._gate_offset = (index % spec.heads) * spec.dim
        w, inner = spec.width, spec.inner(index)
        keys = iter(mx.random.split(key, 7))
        self.q = Linear(w, w, next(keys))
        self.k = Linear(w, spec.kv, next(keys))
        self.v = Linear(w, spec.kv, next(keys))
        self.out = Linear(w, w, next(keys), residual=True)
        self.positive = Linear(w, inner, next(keys))
        self.up = Linear(w, inner, next(keys))
        self.down = Linear(inner, w, next(keys), residual=True)
        self.ffn_norm = mx.ones((w,))
        if self._kind == "C":
            self.filter = mx.concatenate(
                [mx.zeros((spec.kernel - 1, spec.kv)), mx.ones((1, spec.kv))]
            )
        elif self._kind == "D":
            self.gate = mx.zeros((2, spec.dim // 2, spec.heads))
        else:
            self.gate = mx.zeros((spec.dim, spec.heads))

    def convolution(self, q, k, v, segment, previous):
        spec = self._spec
        n, pad = q.shape[1], spec.kernel - 1
        if previous is None:
            old = mx.zeros((q.shape[0], pad, spec.kv), q.dtype)
            tags = mx.full((q.shape[0], pad), -1, mx.int32)
        else:
            old, tags = previous
        history = mx.concatenate([old, k * v], axis=1)
        tags = mx.concatenate([tags, segment], axis=1)
        taps = self.filter.astype(q.dtype)
        y = sum(
            mx.where((tags[:, j : j + n] == segment)[..., None], history[:, j : j + n], 0) * taps[j]
            for j in range(spec.kernel)
        )
        return q * mx.tile(y, (1, 1, spec.heads // spec.kv_heads)), (
            history[:, -pad:],
            tags[:, -pad:],
        )

    def attend(self, q, k, v, segment, previous, offset, reference, append=append_kv):
        spec = self._spec
        local = self._kind == "S"
        dims = spec.dim if local else spec.dim // 2

        def rope(tensor):
            return mx.fast.rope(
                norm(tensor),
                dims,
                traditional=False,
                base=spec.rope_base ** (dims / spec.dim),
                scale=1.0,
                offset=offset,
            )

        q, k = rope(q), rope(k)
        length = q.shape[2]
        tags = segment
        if previous is not None:
            k, v, tags = append(previous, k, v, segment)
        total = k.shape[2]
        window = spec.window if local else total
        saved = (k[:, :, -window:], v[:, :, -window:], tags[:, -window:])
        chunks = []
        # Tile both local and segmented global masks. Never materialize a full long mask.
        tile = spec.window if local else 1024
        for start in range(0, length, tile):
            stop = min(start + tile, length)
            first = total - length + start
            left, right = max(0, first - window + 1), total - length + stop
            d = mx.arange(first, right)[:, None] - mx.arange(left, right)[None, :]
            mask = (
                (d >= 0)
                & (d < window)
                & (segment[:, start:stop, None] == tags[:, None, left:right])
            )
            chunks.append(
                attention(
                    q[:, :, start:stop],
                    k[:, :, left:right],
                    v[:, :, left:right],
                    mask[:, None],
                    reference,
                )
            )
        return mx.concatenate(chunks, axis=2), saved

    def delta(self, q, k, v, z, reset, state, reference):
        s = self._spec
        half = mx.array([16.0, 64.0, 256.0] * ((s.heads + 2) // 3))[: s.heads]
        bias = -mx.log(mx.exp(math.log(2) / half) - 1)
        u = z.astype(mx.float32)
        a = (u[..., : s.dim // 2] @ self.gate[0] + bias).swapaxes(1, 2)
        b = (u[..., s.dim // 2 :] @ self.gate[1]).swapaxes(1, 2)
        chunks = []
        for i in range(0, q.shape[2], 512):
            sl = slice(i, i + 512)
            part, state = delta_memory(
                q[:, :, sl],
                k[:, :, sl],
                v[:, :, sl],
                (a[:, :, sl], b[:, :, sl]),
                reset[:, sl],
                state,
                size=s.delta_chunk,
                reference=reference,
            )
            chunks.append(part)
        return mx.concatenate(chunks, 2), state

    def __call__(self, x, segment, reset, previous, offset, reference):
        spec = self._spec
        batch, length, _ = x.shape
        z = norm(x)
        q, k, v = self.q(z), self.k(z), self.v(z)
        if self._kind == "C":
            y, saved = self.convolution(q, k, v, segment, previous)
        else:
            q, k, v = (
                t.reshape(batch, length, -1, spec.dim).transpose(0, 2, 1, 3) for t in (q, k, v)
            )
            u = z[..., self._gate_offset : self._gate_offset + spec.dim]
            if self._kind == "D":
                y, saved = self.delta(q, k, v, u, reset, previous, reference)
            else:
                y, saved = self.attend(q, k, v, segment, previous, offset, reference)
                y = y * (2 * mx.sigmoid(u @ self.gate.astype(x.dtype))).swapaxes(1, 2)[..., None]
            y = y.transpose(0, 2, 1, 3).reshape(batch, length, spec.width)
        x = x + self.out(y)
        z = mx.fast.rms_norm(x, self.ffn_norm.astype(x.dtype), EPSILON)
        return x + self.down(nn.silu(self.positive(z)) * self.up(z)), saved


class CahokiaIII(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self._config = config
        spec = config.model
        keys = iter(mx.random.split(mx.random.key(config.seed), len(spec.layout) + 5))
        self.embedding = (
            mx.random.normal((spec.vocab, spec.width), key=next(keys)) * spec.width**-0.5
        )
        self.blocks = [Mixer(spec, i, next(keys)) for i in range(len(spec.layout))]
        self.final_norm = mx.ones((spec.width,))
        self.clock = Linear(CLOCK_SIZE + 3, spec.width, next(keys), residual=True)
        self.writer = Linear(spec.width, SLOTS * FIELDS, next(keys))
        self.bridge = Linear(RETURN_SIZE, spec.width, next(keys), residual=True)
        self.reader = PlaceReader(spec, next(keys))
        self.message = mx.full((spec.width,), math.atanh(spec.message_init))
        self.parameter_inventory()

    @property
    def config(self):
        return self._config

    def parameter_inventory(self):
        tensors = tree_flatten(self.trainable_parameters())
        actual = {name: v.shape for name, v in tensors}
        if (
            actual != self.config.model.inventory()
            or len(set(id(v) for _, v in tensors)) != len(tensors)
            or any(v.dtype != mx.float32 for _, v in tensors)
        ):
            raise ValueError("III parameter tree disagrees with configuration")
        return actual

    def new_cache(self, depth, capacity, offset=0):
        spec = self.config.model
        if (
            type(capacity) is not int
            or type(offset) is not int
            or offset < 0
            or not 1 <= capacity <= spec.context_limit - offset
        ):
            raise ValueError("invalid context capacity")
        return Cache(self, depth, capacity, offset, (None,) * len(spec.order(depth)))

    def logits(self, hidden):
        return hidden @ self.embedding.astype(hidden.dtype).T

    def forward(
        self,
        tokens,
        depth=2,
        *,
        clock=None,
        cache=None,
        positions=None,
        returns=None,
        execute=None,
        dtype=mx.bfloat16,
        reference=False,
        recompute=False,
        trace=None,
        message_mode="native",
    ):
        spec = self.config.model
        order = spec.order(depth)
        if (
            tokens.ndim != 2
            or tokens.dtype not in (mx.int32, mx.uint32)
            or not 1 <= tokens.shape[1] <= spec.context_limit
            or not tokens.shape[0]
            or dtype not in (mx.float32, mx.bfloat16)
            or message_mode not in ("native", "zero", "permute")
        ):
            raise ValueError("invalid III input or numerical mode")
        batch, length = tokens.shape
        signature = (batch, dtype, reference, message_mode)
        offset = 0
        prior = None
        if cache is not None:
            if (
                cache.owner is not self
                or cache.depth != depth
                or cache.length + length > cache.capacity
                or cache.signature not in (None, signature)
                or recompute
            ):
                raise ValueError("incompatible cache request")
            if cache.reading is not None:
                if clock is not None and not mx.array_equal(clock, cache.reading).item():
                    raise ValueError("clock changed during generation")
                clock = cache.reading
            offset = cache.offset + cache.length
            prior = cache.reader
        if clock is None:
            clock = mx.zeros((batch, CLOCK_SIZE))
        if clock.shape != (batch, CLOCK_SIZE):
            raise ValueError("one event clock per row")
        if (positions is None and (returns is not None or execute is not None)) or (
            positions is not None
            and (
                (returns is None) == (execute is None)
                or prior is not None
                or positions.shape != (batch,)
                or positions.dtype != mx.int32
            )
        ):
            raise ValueError("at most one marker and one result source per row")
        reset = tokens == DOC
        segment = mx.cumsum(reset.astype(mx.int32), axis=1)
        if cache is not None and cache.length:
            segment = segment + cache.segment
        pending = []

        def apply(x, start, stop):
            for slot in range(start, stop):
                block = self.blocks[order[slot]]
                if recompute:

                    def call(value, tag, boundary, layer=block):
                        return layer(value, tag, boundary, None, 0, reference)[0]

                    x = checkpoint(block, call)(x, segment, reset)
                else:
                    previous = None if cache is None else cache.slots[slot]
                    x, state = block(x, segment, reset, previous, offset, reference)
                    if cache is not None:
                        pending.append(state)
            return x

        split = spec.shared_start
        anchor = apply(self.embedding[tokens].astype(dtype), 0, split)
        anchor_scale = mx.stop_gradient(scale(anchor))
        writer = result = selection = active = None
        marker = None
        if positions is not None:
            marker = (mx.arange(length)[None, :] == positions[:, None]) & (tokens == CALL)
        h = anchor
        for j in range(depth):
            step = mx.broadcast_to(mx.array([math.log1p(j), math.sin(j), math.cos(j)]), (batch, 3))
            time_code = self.clock(mx.concatenate([step, clock], 1)).astype(dtype)
            x = anchor + time_code[:, None]
            if j:
                movement = norm((h - anchor).astype(mx.float32))
                message = anchor_scale * mx.tanh(self.message) * movement
                if message_mode == "zero":
                    message = mx.zeros_like(message)
                elif message_mode == "permute":
                    message = mx.roll(message, 1, axis=-1)
                x = x + message.astype(dtype)
                if result is not None:
                    x = x + result
            h = apply(x, split + 2 * j, split + 2 * j + 2)
            if trace is not None:
                trace.append(
                    dict(
                        anchor=scale(anchor),
                        hidden=scale(h),
                        change=scale(h - x),
                        message=scale(message) if j else mx.zeros_like(anchor_scale),
                    )
                )
            if j == 0 and marker is not None:
                at = mx.clip(positions, 0, length - 1)
                source = norm(h[mx.arange(batch), at].astype(mx.float32))
                raw = self.writer(source).reshape(batch, SLOTS, FIELDS)
                writer = mx.where(mx.any(marker, axis=1)[:, None, None], raw, 0.0)
                if execute is not None:
                    returns = execute(writer)
                if returns.shape != (batch, RETURN_SIZE) or returns.dtype != mx.float32:
                    raise ValueError("invalid execution payload")
                result = mx.where(
                    marker[..., None], self.bridge(returns).astype(dtype)[:, None, :], 0
                )
        if depth == 1 and result is not None:
            h = h + result
        h = apply(h, split + 2 * depth, len(order))
        h = mx.fast.rms_norm(h, self.final_norm.astype(dtype), EPSILON)
        next_reader = None
        if marker is not None or prior is not None:
            if prior is not None:
                returns = prior.payload
                marker = mx.zeros(tokens.shape, mx.bool_)
            count, signs, active, next_reader = progress(tokens, marker, returns, prior)
            h, selection = self.reader(h, returns, count, signs, active)
        if cache is not None:
            cache.length += length
            cache.segment = segment[:, -1:]
            cache.signature = signature
            cache.slots = tuple(pending)
            cache.reading = clock
            cache.reader = next_reader
        return Forward(h, writer, selection, active)

    def __call__(self, tokens, depth=2, *, last_only=False, **kwargs):
        hidden = self.forward(tokens, depth, **kwargs).hidden
        return self.logits(hidden[:, -1:] if last_only else hidden)
