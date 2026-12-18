"""Deliberation commits at most one program. The receipt cannot enter the reasoning prefix."""

import math

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import checkpoint

from cahokia.model import EPSILON
from cahokia.iii.config import ADDRESSES, CALL, CLOCK_SIZE, DOC, FIELDS, OPS, RETURN_SIZE, SLOTS
from cahokia.iii.dynamics import observe
from cahokia.iii.model import CahokiaIII, Forward, norm, scale
from cahokia.iii.reader import progress
from scripts.confluence.model import Confluence, boundaries
from .spec import config, commitment, WIDTH, SEED, OCTAVES


class MultiscaleClock(nn.Module):
    """Add a learned projection of periodic features of the original elapsed channel."""

    def __init__(self, layer):
        super().__init__()
        self.weight = layer.weight
        self.periods = 0.002 * mx.random.normal(
            (self.weight.shape[0], 2 * OCTAVES), key=mx.random.key(SEED)
        )

    @staticmethod
    def features(x):
        # With three pass features prepended, element 9 is log1p(clipped elapsed) / log1p(86400).
        # Reconstruct from FP32 before the conditioning vector is cast to the backbone dtype.
        t = mx.exp(x[:, 9:10].astype(mx.float32) * math.log1p(86400)) - 1.0
        phase = t * mx.array([math.tau / (4 << i) for i in range(OCTAVES)])[None, :]
        return x[:, 8:9] * mx.concatenate([mx.cos(phase), mx.sin(phase)], axis=-1)

    def __call__(self, x):
        original = x @ self.weight.astype(x.dtype).T
        return original + (self.features(x) @ self.periods.T).astype(x.dtype)


class Refiner(nn.Module):
    """Attend over the prompt from each literal, then score its relevance to every role."""

    def __init__(self, spec):
        super().__init__()
        shapes = spec.additions()
        for j, k in enumerate(("query", "key", "anchor", "context", "value", "word")):
            shape = shapes["refiner." + k]
            setattr(
                self,
                k,
                mx.random.normal(shape, key=mx.random.key(SEED + j + 1)) / math.sqrt(shape[1]),
            )
        # A symmetric locality prior over both sides of a literal. Every offset is learned.
        self.distance = -mx.abs(mx.arange(-64, 65, dtype=mx.float32)) / 6
        self.gain = mx.full((2 * SLOTS,), 0.05)
        self.mix = mx.full((spec.width,), math.atanh(0.25))

    def __call__(self, ids, embed, prefix, last, marker, scores):
        n = ids.shape[0]
        valid, at = boundaries(ids, last)
        h = norm(prefix.astype(mx.float32))
        h = mx.where(valid[..., None], h, 0.0)
        words = mx.where(valid[..., None], norm(embed.astype(mx.float32)), 0.0)
        literals = h[mx.arange(n)[:, None], at]
        anchors = literals @ self.anchor.T
        keys = h @ self.context.T
        vals = (h @ self.value.T) + (words @ self.word.T)
        rel = mx.clip(at[:, :, None] - mx.arange(ids.shape[1]) + 64, 0, 128)
        weight = (anchors @ keys.swapaxes(1, 2)) / math.sqrt(WIDTH) + self.distance[rel]
        attention = mx.softmax(mx.where(valid[:, None, :], weight, -1e9), axis=-1)
        pooled = norm(literals @ self.key.T + attention @ vals)
        q = (norm(marker.astype(mx.float32)) @ self.query.T).reshape(n, 2 * SLOTS, WIDTH)
        score = (q @ pooled.swapaxes(1, 2)) / math.sqrt(WIDTH)
        delta = mx.where((at > 0)[:, None, :], score * self.gain[None, :, None], 0.0)
        addresses = scores[:, :, OPS:].reshape(n, 2 * SLOTS, ADDRESSES)
        # No clamp of the peak against constants. Initial and written registers stay legal.
        corrected = mx.concatenate([addresses[:, :, :32] + delta, addresses[:, :, 32:]], axis=2)
        return mx.concatenate([scores[:, :, :OPS], corrected.reshape(n, SLOTS, -1)], axis=2)


class Deliberation(Confluence):
    """The plain backbone retains its own forward, including causal reader continuation."""

    def __init__(self, selector, *, early=False, refine=True):
        super().__init__(selector)
        self._config = config()
        self._early = early
        self._refine = refine
        self.clock = MultiscaleClock(self.clock)
        self.refiner = Refiner(self.config.model)
        self.parameter_inventory()

    def commit(self, depth):
        return 1 if self._early else commitment(depth)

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
        if positions is None:
            # Reuse the exact language, prefill and incremental continuation kernels. Record
            # both causal prefix bases across chunks until a call consumes the cache.
            retain = cache is not None and cache.reader is None
            log = [] if retain and trace is None else trace
            start = len(log) if retain else 0
            out = CahokiaIII.forward(
                self,
                tokens,
                depth,
                clock=clock,
                cache=cache,
                returns=returns,
                execute=execute,
                dtype=dtype,
                reference=reference,
                recompute=recompute,
                trace=log,
                message_mode=message_mode,
            )
            if retain:
                data = (tokens, log[start]["output"], log[start + self.commit(depth) - 1]["output"])
                if hasattr(cache, "address_prefix"):
                    old = (*cache.address_prefix, cache.refined_prefix)
                    data = tuple(
                        mx.concatenate([a, b], axis=1) for a, b in zip(old, data, strict=True)
                    )
                cache.address_prefix = data[:2]
                cache.refined_prefix = data[2]
            return out

        spec = self.config.model
        order = spec.order(depth)
        if (
            tokens.ndim != 2
            or tokens.dtype not in (mx.int32, mx.uint32)
            or not tokens.shape[0]
            or not 1 <= tokens.shape[1] <= spec.context_limit
            or dtype not in (mx.float32, mx.bfloat16)
            or message_mode not in ("native", "zero", "permute")
            or (returns is None) == (execute is None)
            or positions.dtype != mx.int32
            or positions.shape != (tokens.shape[0],)
        ):
            raise ValueError("invalid Deliberation marker input")
        batch, length = tokens.shape
        signature = (batch, dtype, reference, message_mode)
        offset = 0
        reset = tokens == DOC
        segment = mx.cumsum(reset.astype(mx.int32), axis=1)
        if cache is not None:
            if (
                cache.owner is not self
                or cache.depth != depth
                or cache.length + length > cache.capacity
                or cache.signature not in (None, signature)
                or cache.reader is not None
                or recompute
            ):
                raise ValueError("incompatible or already consumed cache")
            if cache.length:
                if clock is not None and not mx.array_equal(clock, cache.reading).item():
                    raise ValueError("clock changed during generation")
                clock = cache.reading
                segment = segment + cache.segment
            offset = cache.offset + cache.length
        if clock is None:
            clock = mx.zeros((batch, CLOCK_SIZE))
        if clock.shape != (batch, CLOCK_SIZE):
            raise ValueError("one clock per example")
        pending = []

        def apply(x, start, stop):
            for slot in range(start, stop):
                block = self.blocks[order[slot]]
                if recompute:

                    def call(v, tags, flags, layer=block):
                        return layer(v, tags, flags, None, 0, reference)[0]

                    x = checkpoint(block, call)(x, segment, reset)
                else:
                    prior = None if cache is None else cache.slots[slot]
                    x, state = block(x, segment, reset, prior, offset, reference)
                    if cache is not None:
                        pending.append(state)
            return x

        split = spec.shared_start
        anchor = apply(self.embedding[tokens].astype(dtype), 0, split)
        amplitude = mx.stop_gradient(scale(anchor))
        marker = (mx.arange(length)[None, :] == positions[:, None]) & (tokens == CALL)
        valid = mx.any(marker, axis=1)
        at = (mx.arange(batch), mx.clip(positions, 0, length - 1))
        h = anchor
        commit = self.commit(depth)
        result = None
        for j in range(depth):
            step = mx.broadcast_to(mx.array([math.log1p(j), math.sin(j), math.cos(j)]), (batch, 3))
            code = self.clock(mx.concatenate([step, clock], 1)).astype(dtype)
            x = anchor + code[:, None]
            message = None
            if j:
                message = amplitude * mx.tanh(self.message) * norm((h - anchor).astype(mx.float32))
                if message_mode == "zero":
                    message = mx.zeros_like(message)
                elif message_mode == "permute":
                    message = mx.roll(message, 1, axis=-1)
                x = x + message.astype(dtype)
                if result is not None:
                    x = x + result
            h = apply(x, split + 2 * j, split + 2 * j + 2)
            if trace is not None:
                h = observe(trace, anchor, x, h, code, message)
                trace[-1]["returned"] = result is not None
            if j == 0:
                first = h
            if j + 1 != commit:
                continue
            # There is only one writer invocation. Its skip connection preserves the old
            # representation while giving the second state a live path from the first step.
            base = first[at].astype(mx.float32)
            late = h[at].astype(mx.float32)
            source = base + mx.tanh(self.refiner.mix) * (late - base) if commit > 1 else base
            raw = self.writer(norm(source)).reshape(batch, SLOTS, FIELDS)
            ids, early, refined, last = tokens, first, h, positions - 3
            if cache is not None and cache.length:
                prior_ids, prior_first = cache.address_prefix
                if length == 1:
                    ids, early, refined = prior_ids, prior_first, cache.refined_prefix
                else:
                    ids = mx.concatenate([prior_ids, tokens], axis=1)
                    early = mx.concatenate([prior_first, first], axis=1)
                    refined = mx.concatenate([cache.refined_prefix, h], axis=1)
                last = positions + cache.length - 3
            legacy = self.select(raw, ids, early, last, base)
            chosen = legacy
            if self._refine:
                chosen = self.refiner(ids, self.embedding[ids], refined, last, late, legacy)
            chosen = mx.where(valid[:, None, None], chosen, 0.0)
            if trace is not None:
                trace[-1].update(commit=commit, raw=raw, blended=legacy, selected=chosen)
            if execute is not None:
                if not mx.all(valid).item():
                    raise ValueError("execution requires an actual marker")
                returns = execute(chosen)
            if returns.shape != (batch, RETURN_SIZE) or returns.dtype != mx.float32:
                raise ValueError("invalid payload")
            result = mx.where(marker[..., None], self.bridge(returns).astype(dtype)[:, None, :], 0)
        # If no shared pass remains, inject once before the causal suffix. Otherwise the
        # subsequent pass has already received the returned features at the marker.
        if commit == depth:
            h = h + result
        h = apply(h, split + 2 * depth, len(order))
        h = mx.fast.rms_norm(h, self.final_norm.astype(dtype), EPSILON)
        count, signs, active, reader = progress(tokens, marker, returns)
        h, places = self.reader(h, returns, count, signs, active)
        if cache is not None:
            cache.length += length
            cache.slots = tuple(pending)
            cache.segment = segment[:, -1:]
            cache.reading = clock
            cache.signature = signature
            cache.reader = reader
        # The legacy observer reads the pre-selector logits when it captures execution.
        writer = mx.where(valid[:, None, None], raw, 0.0) if execute is not None else chosen
        return Forward(h, writer, places, active)
