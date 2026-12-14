"""Causal, learned decimal conditioning of an unrestricted tied decoder."""

from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn

from cahokia.model import Linear
from .config import DIGITS, END, MINUS, PLACES, SIGN


class Progress(NamedTuple):
    payload: mx.array
    digits: mx.array
    negative: mx.array
    active: mx.array


def progress(tokens, marker, payload, prior=None):
    """Inputs include the marker or last emitted character, never a future label."""
    batch, length = tokens.shape
    if prior is None:
        zero = mx.zeros((batch, 1), mx.int32)
        signed = zero
        started = mx.cumsum(marker.astype(mx.int32), axis=1) > 0
    else:
        payload = prior.payload
        zero = prior.digits[:, None]
        signed = prior.negative[:, None]
        started = prior.active[:, None]
    valid = (
        (payload[:, 40] == 1)
        & mx.all(payload[:, 41:44] == 0, axis=-1)
        & (payload[:, 10] == 1)
        & (mx.sum(payload[:, 32:40], axis=-1) == 1)
    )
    digit = mx.any(tokens[..., None] == mx.array(DIGITS), axis=-1)
    minus = tokens == MINUS
    count = zero + mx.cumsum((started & digit).astype(mx.int32), axis=1)
    signs = signed + mx.cumsum((started & minus).astype(mx.int32), axis=1)
    allowed = marker | digit | (minus & (count == 0) & (signs == 1))
    broken = mx.cumsum((started & ~allowed).astype(mx.int32), axis=1) > 0
    active = started & ~broken & valid[:, None]
    return count, signs, active, Progress(payload, count[:, -1], signs[:, -1], active[:, -1])


class PlaceReader(nn.Module):
    """Select among occupied returns, sign and end. Never mask vocabulary logits."""

    def __init__(self, spec, key):
        super().__init__()
        rank = spec.places_rank
        keys = iter(mx.random.split(key, 5))
        self.query = Linear(spec.width, rank, next(keys))
        self.progress = Linear(18, rank, next(keys))
        self.select = Linear(rank, END + 1, next(keys))
        self.value = Linear(14, rank, next(keys))
        self.output = Linear(rank, spec.width, next(keys))
        # Ordinary language at initialization. Selection has its own supervised loss.
        self.output.weight = mx.zeros((spec.width, rank))

    def __call__(self, h, payload, count, signs, active):
        batch, length, _ = h.shape
        # FP32 payload is produced by DecimalEngine. Digits run from units upward.
        values, occupied = payload[:, :10], payload[:, 10:20]
        parity, flags = payload[:, 20:30], payload[:, 30:32]
        info = mx.concatenate([occupied, flags, payload[:, 40:41]], axis=-1)
        n = count.astype(mx.float32)
        phase = mx.stack(
            [
                signs.astype(mx.float32),
                n / PLACES,
                (n > 0).astype(mx.float32),
                mx.sin(n),
                mx.cos(n),
            ],
            axis=-1,
        )
        features = mx.concatenate(
            [mx.broadcast_to(info[:, None], (batch, length, 13)), phase], axis=-1
        )
        query = mx.tanh(self.query(h.astype(mx.float32)) + self.progress(features))
        available = mx.concatenate([occupied, mx.ones((batch, 2))], axis=-1)
        logits = mx.where(available[:, None, :] > 0, self.select(query), -1e9)
        attention = mx.softmax(logits, axis=-1)
        # A soft feature mixture. The only output mapping is learned through the language loss.
        one_hot = (mx.round(9 * values)[..., None] == mx.arange(10)).astype(mx.float32)
        content = mx.concatenate([one_hot, parity[..., None], values[..., None]], axis=-1)
        mixture = mx.concatenate(
            [
                attention[:, :, :PLACES] @ content,
                attention[:, :, SIGN : SIGN + 1] * (2 * flags[:, None, 1:2] - 1),
                attention[:, :, END : END + 1],
            ],
            axis=-1,
        )
        update = self.output(mx.tanh(query + self.value(mixture)))
        # Smoothly bound the vector RMS without saturating each coordinate separately.
        update = update * mx.rsqrt(1 + 4 * mx.mean(mx.square(update), axis=-1, keepdims=True))
        result = mx.where(active[..., None], h + update.astype(h.dtype), h)
        return result, mx.where(active[..., None], logits, 0.0)
