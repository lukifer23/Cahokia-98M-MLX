"""Cahokia II. Shared delta/global core with a causal in-loop program return."""

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from cahokia.config import HEAD_DIM, VOCAB, WIDTH, execution_order
from cahokia.model import ATTENTION_SCALE, EPSILON, Block, Cahokia, KVCache, Linear
from cahokia.model.delta import delta_memory


@dataclass(frozen=True)
class IIConfig:
    architecture: str = "cahokia-ii-v1"
    layout: str = "CSCGSDGSCGCG"
    seed: int = 20261211
    context_limit: int = 8192
    rope_base: float = 100000.0
    window: int = 256
    kv_heads: int = 3

    def __post_init__(self):
        if (self.architecture != "cahokia-ii-v1" or self.layout != "CSCGSDGSCGCG"
                or self.kv_heads != 3 or self.window != 256 or self.context_limit != 8192
                or self.rope_base != 100000 or type(self.seed) is not int):
            raise ValueError("incompatible Cahokia II configuration")


def rms(x):
    return mx.fast.rms_norm(x, None, EPSILON)


def attend(q, k, v, mask, *, explicit=False):
    if explicit or q.shape[2] <= 8:
        keys = mx.repeat(k.astype(mx.float32), 4, axis=1)
        values = mx.repeat(v.astype(mx.float32), 4, axis=1)
        scores = (q.astype(mx.float32) @ keys.swapaxes(-1, -2)) * ATTENTION_SCALE
        return (mx.softmax(mx.where(mask, scores, -mx.inf), axis=-1) @ values).astype(q.dtype)
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=ATTENTION_SCALE, mask=mask)


class Mixer(Block):
    def __init__(self, config, index, key):
        nn.Module.__init__(self)
        self._config = config
        self._kind = config.layout[index]
        self._delta_size = 32
        self._gate_start = index * HEAD_DIM
        keys = iter(mx.random.split(key, 7))
        self.q = Linear(WIDTH, WIDTH, next(keys))
        self.k = Linear(WIDTH, 192, next(keys))
        self.v = Linear(WIDTH, 192, next(keys))
        self.out = Linear(WIDTH, WIDTH, next(keys), residual=True)
        inner = 2304 if index in (5, 6) else 2432
        self.up = Linear(WIDTH, inner, next(keys))
        self.positive = Linear(WIDTH, inner, next(keys))
        self.down = Linear(inner, WIDTH, next(keys), residual=True)
        self.ffn_norm = mx.ones((WIDTH,))
        if self._kind == "C":
            self.filter = mx.concatenate([mx.zeros((3, 192)), mx.ones((1, 192))])
        elif self._kind == "D":
            self.gate = mx.zeros((2, 32, 12))
        else:
            self.gate = mx.zeros((64, 12))

    def convolution(self, q, k, v, segment, previous):
        history = k * v
        if previous is None:
            tail = mx.zeros((k.shape[0], 3, 192), k.dtype)
            tags = mx.full((k.shape[0], 3), -1, mx.int32)
        else:
            tail, tags = previous
        history = mx.concatenate((tail, history), axis=1)
        tags = mx.concatenate((tags, segment), axis=1)
        n = q.shape[1]
        taps = self.filter.astype(q.dtype)
        mixed = sum(mx.where((segment == tags[:, j:j+n])[..., None], history[:, j:j+n], 0) * taps[j]
                    for j in range(4))
        return q * mx.tile(mixed, (1, 1, 4)), (history[:, -3:], tags[:, -3:])

    def attention(self, q, k, v, segment, previous, offset, explicit):
        local = self._kind == "S"
        dims = 64 if local else 32
        base = self._config.rope_base ** (dims / 64)

        def position(x):
            return mx.fast.rope(rms(x), dims, traditional=False, base=base, scale=1.0, offset=offset)

        q, k = position(q), position(k)
        tags = segment
        if previous is not None:
            old_k, old_v, old_tags = previous
            k = mx.concatenate((old_k, k), axis=2)
            v = mx.concatenate((old_v, v), axis=2)
            tags = mx.concatenate((old_tags, tags), axis=1)
        length, total = q.shape[2], k.shape[2]
        keep = self._config.window if local else total
        saved = (k[:, :, -keep:], v[:, :, -keep:], tags[:, -keep:])
        # Tile the local mask so 8K training never constructs a dense local score matrix.
        tile = keep if local and length > keep and not explicit and previous is None else length
        outputs = []
        for start in range(0, length, tile):
            stop = min(start + tile, length)
            end = total - length + stop
            left = max(0, total - length + start - keep + 1)
            distance = mx.arange(end - (stop - start), end)[:, None] - mx.arange(left, end)
            mask = (distance >= 0) & (distance < keep)
            mask = mask & (segment[:, start:stop, None] == tags[:, None, left:end])
            outputs.append(attend(q[:, :, start:stop], k[:, :, left:end], v[:, :, left:end],
                                  mask[:, None], explicit=explicit))
        return mx.concatenate(outputs, axis=2), saved

    def __call__(self, x, segment, reset, previous, offset, explicit):
        batch, length, _ = x.shape
        z = rms(x)
        q, k, v = self.q(z), self.k(z), self.v(z)
        if self._kind == "C":
            y, saved = self.convolution(q, k, v, segment, previous)
        else:
            q, k, v = (a.reshape(batch, length, -1, 64).transpose(0, 2, 1, 3) for a in (q, k, v))
            if self._kind == "D":
                start = self._gate_start
                z = z[..., start:start+64].astype(mx.float32)
                half = mx.array([16., 64., 256.] * 4)
                bias = -mx.log(mx.exp(math.log(2) / half) - 1)
                gates = ((z[..., :32] @ self.gate[0] + bias).swapaxes(1, 2),
                         (z[..., 32:] @ self.gate[1]).swapaxes(1, 2))
                y, saved = delta_memory(q, k, v, gates, reset, previous,
                                        reference=explicit or self._delta_size == 1, size=self._delta_size)
            else:
                y, saved = self.attention(q, k, v, segment, previous, offset, explicit)
                y = y * self.attention_gate(z).swapaxes(1, 2)[..., None]
            y = y.transpose(0, 2, 1, 3).reshape(batch, length, WIDTH)
        x = x + self.out(y)
        z = mx.fast.rms_norm(x, self.ffn_norm.astype(x.dtype), EPSILON)
        return x + self.feed_forward(z), saved


class CahokiaII(Cahokia):
    def __init__(self, config=IIConfig()):
        nn.Module.__init__(self)
        self._config = config
        keys = mx.random.split(mx.random.key(config.seed), 16)
        self.embedding = mx.random.normal((VOCAB, WIDTH), key=keys[0]) * WIDTH**-0.5
        self.blocks = [Mixer(config, i, keys[i+1]) for i in range(12)]
        self.final_norm = mx.ones((WIDTH,))
        self.writer = Linear(WIDTH, 704, keys[13])
        self.clock = Linear(15, WIDTH, keys[14], residual=True)
        self.reader = Linear(48, WIDTH, keys[15], residual=True)
        self.message = mx.zeros((WIDTH,))
        self.parameter_inventory()

    def set_delta_size(self, size):
        """Numerical execution policy, outside the parameter tree. Set before tracing."""
        if size not in (1, 16, 32) or self.blocks[5]._kind != "D":
            raise ValueError("unsupported delta execution policy")
        self.blocks[5]._delta_size = size

    def new_cache(self, depth=2, *, capacity, position_offset=0):
        if depth not in (1, 2, 3):
            raise ValueError("untrained depth")
        return KVCache(self, depth, capacity, position_offset)

    def forward(self, tokens, depth=2, *, dtype=mx.bfloat16, cache=None, offset=0,
                reference=False, clock=None, positions=None, returns=None, execute=None):
        if tokens.ndim != 2 or not 1 <= tokens.shape[1] <= self.config.context_limit or offset < 0:
            raise ValueError("invalid input shape or offset")
        if depth not in (1, 2, 3):
            raise ValueError("untrained depth")
        batch, length = tokens.shape
        if cache is not None:
            if cache.model is not self or cache.depth != depth or offset or cache.length + length > cache.capacity:
                raise ValueError("cache request mismatch")
            if cache.length and cache.signature != (batch, dtype):
                raise ValueError("cache batch or precision changed")
            offset = cache.position_offset + cache.length
        if clock is None:
            clock = mx.zeros((batch, 12))
        if clock.shape != (batch, 12):
            raise ValueError("one event clock per sequence")
        if (positions is None) != (returns is None and execute is None) or (returns is not None and execute is not None):
            raise ValueError("supply exactly one return source at the marker")
        reset = tokens == 0
        segment = mx.cumsum(reset.astype(mx.int32), axis=1)
        if cache is not None and cache.length:
            segment = segment + cache.segment
        order = execution_order(depth)
        pending = []

        def apply(x, start, stop):
            for slot in range(start, stop):
                previous = cache.slots[slot] if cache is not None else None
                x, saved = self.blocks[order[slot]](x, segment, reset, previous, offset, reference)
                if cache is not None:
                    pending.append(saved)
            return x

        anchor = apply(self.input_embeddings(tokens).astype(dtype), 0, 5)
        program = None
        result = None
        for j in range(depth):
            step = mx.broadcast_to(mx.array([math.log1p(j), math.sin(j), math.cos(j)]), (batch, 3))
            x = anchor + self.clock(mx.concatenate((step, clock), axis=1)).astype(dtype)[:, None, :]
            if j:
                x = x + mx.tanh(self.message).astype(dtype) * rms(h - anchor)
                if result is not None:
                    x = x + result
            h = apply(x, 5 + 2*j, 7 + 2*j)
            if not j and positions is not None:
                if positions.shape != (batch,):
                    raise ValueError("one marker position per row")
                row = mx.arange(batch)
                program = self.writer(rms(h[row, positions]).astype(mx.float32)).reshape(batch, 8, 88)
                if execute is not None:
                    returns = execute(program)
                if returns.shape != (batch, 48):
                    raise ValueError("invalid program result width")
                marker = (mx.arange(length) == positions[:, None]) & (tokens == 6)
                result = mx.where(marker[..., None], self.reader(returns).astype(dtype)[:, None], 0)
        if depth == 1 and result is not None:
            h = h + result
        x = apply(h, len(order) - 5, len(order))
        if cache is not None:
            cache.segment = segment[:, -1:]
            cache.signature = (batch, dtype)
            cache.slots = tuple(pending)
            cache.length += length
        return mx.fast.rms_norm(x, self.final_norm.astype(dtype), EPSILON), program

    def hidden(self, tokens, depth=2, **kwargs):
        return self.forward(tokens, depth, **kwargs)[0]
