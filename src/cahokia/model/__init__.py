from math import sqrt

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from cahokia.config import HEAD_DIM, PARAMETERS, QUERY_HEADS, VOCAB, WIDTH, ModelConfig, execution_order

EPSILON = 1e-5
ATTENTION_SCALE = HEAD_DIM**-0.5
RESULT_BRIDGE_SCALE = 0.25


def inject_result(states, position, vector):
    """Add a frozen, RMS-matched result vector at exactly one sequence position."""
    if not 0 <= position < states.shape[1] or vector.shape != (states.shape[-1],):
        raise ValueError("invalid result bridge position or vector width")
    local = states[:, position:position + 1].astype(mx.float32)
    local_rms = mx.sqrt(mx.mean(mx.square(local), axis=-1, keepdims=True))
    vector_rms = mx.sqrt(mx.mean(mx.square(vector)))
    delta = mx.stop_gradient(vector * (RESULT_BRIDGE_SCALE * local_rms / mx.maximum(vector_rms, EPSILON)))
    mask = (mx.arange(states.shape[1]) == position)[None, :, None]
    return states + mx.where(mask, delta, 0).astype(states.dtype)


class KVCache:
    """One bounded, append-only cache for one model request."""

    def __init__(self, model, depth, capacity, position_offset):
        if not 1 <= capacity <= model.config.context_limit or position_offset < 0:
            raise ValueError("invalid cache capacity or position offset")
        self.model = model
        self.depth = depth
        self.capacity = capacity
        self.position_offset = position_offset
        self.length = 0
        self.slots = (None,) * len(execution_order(depth))

    def append(self, slot, k, v):
        previous = self.slots[slot]
        stop = self.length + k.shape[2]
        if previous is None:
            keys = k
            values = v
        else:
            keys, values = previous
            if keys.shape[:2] != k.shape[:2] or keys.dtype != k.dtype:
                raise ValueError("batch shape or computation dtype changed within a request")
            if keys.shape[2] < stop:
                keys = mx.concatenate((keys[:, :, :self.length], k), axis=2)
                values = mx.concatenate((values[:, :, :self.length], v), axis=2)
            else:
                # Clone the array wrapper. MLX updates the new wrapper, leaving the old graph usable.
                keys, values = mx.array(keys), mx.array(values)
                keys[:, :, self.length:stop] = k
                values[:, :, self.length:stop] = v
        if keys.shape[2] == stop:
            padding = min(self.capacity, ((stop + 255) // 256) * 256) - stop
            if padding:
                widths = [(0, 0), (0, 0), (0, padding), (0, 0)]
                keys, values = mx.pad(keys, widths), mx.pad(values, widths)
        return keys, values


class Linear(nn.Module):
    def __init__(self, fan_in, fan_out, key, residual=False):
        super().__init__()
        std = fan_in**-0.5
        if residual:
            std /= sqrt(24)
        self.weight = mx.random.normal((fan_out, fan_in), key=key) * std

    def __call__(self, x):
        return x @ self.weight.astype(x.dtype).T


def reference_attention(q, k, v):
    groups = q.shape[1] // k.shape[1]
    k = mx.repeat(k.astype(mx.float32), groups, axis=1)
    v = mx.repeat(v.astype(mx.float32), groups, axis=1)
    scores = (q.astype(mx.float32) @ k.swapaxes(-1, -2)) * ATTENTION_SCALE
    queries = mx.arange(k.shape[2] - q.shape[2], k.shape[2])
    mask = queries[:, None] >= mx.arange(k.shape[2])[None, :]
    return (mx.softmax(mx.where(mask, scores, -mx.inf), axis=-1) @ v).astype(q.dtype)


class Block(nn.Module):
    def __init__(self, config, index, key):
        super().__init__()
        self._config = config
        self._gate_start = index * HEAD_DIM
        keys = iter(mx.random.split(key, 7))
        kv_width = config.kv_heads * HEAD_DIM
        self.q = Linear(WIDTH, WIDTH, next(keys))
        self.k = Linear(WIDTH, kv_width, next(keys))
        self.v = Linear(WIDTH, kv_width, next(keys))
        self.out = Linear(WIDTH, WIDTH, next(keys), residual=True)
        self.up = Linear(WIDTH, config.ffn_width, next(keys))
        self.positive = Linear(WIDTH, config.ffn_width, next(keys))
        self.down = Linear(config.ffn_width, WIDTH, next(keys), residual=True)
        self.gate = mx.zeros((HEAD_DIM, QUERY_HEADS))
        self.ffn_norm = mx.ones((WIDTH,))

    def attention_gate(self, x):
        return 2 * mx.sigmoid(x[..., self._gate_start:self._gate_start + HEAD_DIM] @ self.gate.astype(x.dtype))

    def feed_forward(self, x):
        return self.down(nn.silu(self.positive(x)) * self.up(x))

    def __call__(self, x, offset, cache=None, slot=0, reference=False):
        batch, length, _ = x.shape
        normalized = mx.fast.rms_norm(x, None, EPSILON)

        def heads(projected):
            return projected.reshape(batch, length, -1, HEAD_DIM).transpose(0, 2, 1, 3)

        def position(a):
            return mx.fast.rope(
                mx.fast.rms_norm(a, None, EPSILON),
                HEAD_DIM,
                traditional=False,
                base=self._config.rope_base,
                scale=self._config.rope_scale,
                offset=offset,
            )

        q, k, v = position(heads(self.q(normalized))), position(heads(self.k(normalized))), heads(self.v(normalized))
        stored = None
        if cache is not None:
            stored = cache.append(slot, k, v)
            end = cache.length + length
            k, v = (tensor[:, :, :end] for tensor in stored)
        # MLX 0.32.5's vector path cannot produce the logsumexp needed for VJP.
        if reference or (cache is None and length <= 8):
            attended = reference_attention(q, k, v)
        else:
            attended = mx.fast.scaled_dot_product_attention(q, k, v, scale=ATTENTION_SCALE, mask="causal")
        gated = attended.transpose(0, 2, 1, 3) * self.attention_gate(normalized)[..., None]
        x = x + self.out(gated.reshape(batch, length, WIDTH))
        normalized = mx.fast.rms_norm(x, self.ffn_norm.astype(x.dtype), EPSILON)
        x = x + self.feed_forward(normalized)
        return x, stored


class Cahokia(nn.Module):
    _block_type = Block

    def __init__(self, config=ModelConfig()):
        super().__init__()
        self._config = config
        keys = mx.random.split(mx.random.key(config.seed), 13)
        self.embedding = mx.random.normal((VOCAB, WIDTH), key=keys[0]) * WIDTH**-0.5
        self.blocks = [self._block_type(config, index, keys[index + 1]) for index in range(12)]
        self.final_norm = mx.ones((WIDTH,))
        self.parameter_inventory()

    @property
    def config(self):
        return self._config

    def parameter_inventory(self):
        leaves = tree_flatten(self.trainable_parameters())
        count = sum(weight.size for _, weight in leaves)
        if len({id(weight) for _, weight in leaves}) != len(leaves) or count != PARAMETERS:
            raise ValueError(f"Cahokia parameter inventory mismatch ({count:,})")
        return {name: weight.shape for name, weight in leaves}

    def new_cache(self, depth=2, *, capacity, position_offset=0):
        return KVCache(self, depth, capacity, position_offset)

    def input_embeddings(self, tokens):
        return self.embedding[tokens]

    def hidden(self, tokens, depth=2, *, dtype=mx.bfloat16, cache=None, offset=0, reference=False,
               result_bridge=None):
        order = execution_order(depth)
        if tokens.ndim != 2 or not 1 <= tokens.shape[1] <= self.config.context_limit or offset < 0:
            raise ValueError("expected a nonempty token matrix within the context limit")
        length = tokens.shape[1]
        if cache is not None:
            if cache.model is not self or cache.depth != depth or offset:
                raise ValueError("cache fixes the model, depth, and position offset for the request")
            if cache.length + length > cache.capacity:
                raise ValueError("request exceeds cache capacity")
            offset = cache.position_offset + cache.length
        x = self.input_embeddings(tokens).astype(dtype)
        pending = []
        for slot, index in enumerate(order):
            if slot == 5 and result_bridge is not None:
                x = inject_result(x, *result_bridge)
            x, stored = self.blocks[index](x, offset, cache, slot, reference)
            if cache is not None:
                pending.append(stored)
        x = mx.fast.rms_norm(x, self.final_norm.astype(dtype), EPSILON)
        if cache is not None:
            cache.slots = tuple(pending)
            cache.length += length
        return x

    def logits(self, states):
        return states @ self.embedding.astype(states.dtype).T

    def __call__(self, tokens, depth=2, *, last_only=False, **kwargs):
        states = self.hidden(tokens, depth, **kwargs)
        return self.logits(states[:, -1:] if last_only else states)
