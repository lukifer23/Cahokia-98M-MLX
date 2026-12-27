"""Assembly on MLX. A single fresh recurrent backbone, one memory and one causal writer."""

import math

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import checkpoint

from cahokia.iii.config import CALL, CLOCK_SIZE, DOC, PLACES, RETURN_SIZE
from cahokia.iii.model import CahokiaIII, Mixer, norm, scale
from cahokia.iii.reader import PlaceReader, progress
from cahokia.model import EPSILON, Linear

from .decoder import decode
from .memory import direct, initialize, remember
from .spec import Config


class Remaining(nn.Module):
    """A causal copy of the progress feature from the revised numerical reader."""

    def __init__(self, layer):
        super().__init__()
        self.weight = layer.weight
        self.remaining = mx.zeros((layer.weight.shape[0], PLACES + 1))

    def __call__(self, x):
        occupied = mx.sum(x[..., :PLACES], axis=-1)
        emitted = mx.round(PLACES * x[..., 14])
        left = mx.clip(occupied - emitted, 0, PLACES)
        features = (left[..., None] == mx.arange(PLACES + 1)).astype(x.dtype)
        return x @ self.weight.T + features @ self.remaining.T


class Assembly(CahokiaIII):
    """Reuse the hybrid mixers, plain causal forward, cache and tied projection only."""

    def __init__(self):
        nn.Module.__init__(self)
        self._config = Config()
        spec = self.config.model
        keys = iter(mx.random.split(mx.random.key(self.config.seed), len(spec.layout) + 5))
        self.embedding = (
            mx.random.normal((spec.vocab, spec.width), key=next(keys)) * spec.width**-0.5
        )
        self.blocks = [Mixer(spec, i, next(keys)) for i in range(len(spec.layout))]
        self.final_norm = mx.ones((spec.width,))
        self.clock = Linear(CLOCK_SIZE + 3, spec.width, next(keys), residual=True)
        self.bridge = Linear(RETURN_SIZE, spec.width, next(keys), residual=True)
        self.reader = PlaceReader(spec, next(keys))
        self.reader.progress = Remaining(self.reader.progress)
        self.message = mx.full((spec.width,), math.atanh(spec.message_init))
        for name, tree in initialize(next(keys)).items():
            self[name] = tree
        self.parameter_inventory()

    def forward(
        self, tokens, depth=2, *, cache=None, dtype=mx.bfloat16, recompute=False, reference=False
    ):
        # Natural work executes no specialized projections or program scoring.
        return super().forward(
            tokens, depth, cache=cache, dtype=dtype, recompute=recompute, reference=reference
        )

    def event(
        self,
        tokens,
        depth,
        *,
        prompt=None,
        returns=None,
        execute=None,
        cache=None,
        dtype=mx.bfloat16,
        recompute=False,
        carry=True,
        comparison=True,
        first=False,
        observe=False,
        reference=False,
    ):
        """Initial prompt or teacher sequence, then optional cache continuations.

        Route at the assistant boundary. A callback is only used on an actual marker.
        Its result is unavailable until after the marker representation is finalized.
        """
        spec = self.config.model
        order = spec.order(depth)
        commit = 1 if first else min(depth, 2)
        if (
            tokens.ndim != 2
            or tokens.dtype != mx.int32
            or not tokens.shape[0]
            or not 1 <= tokens.shape[1] <= spec.context_limit
            or dtype not in (mx.float32, mx.bfloat16)
            or (execute is not None and returns is not None)
        ):
            raise ValueError("bad event shape or result source")
        b, length = tokens.shape
        signature = ("iv", b, dtype, reference, carry, comparison, first)
        start = cache is None or cache.length == 0
        if start != (prompt is not None):
            raise ValueError("supply a prompt only for an initial turn")
        if cache is not None and (
            cache.owner is not self
            or cache.depth != depth
            or cache.signature not in (None, signature)
            or cache.length + length > cache.capacity
            or recompute
        ):
            raise ValueError("incompatible event cache")
        prior = None if start else cache.reader
        if not start:
            prompt = cache.prompt
        if prior is not None and (returns is not None or execute is not None):
            raise ValueError("repeated tool result")
        offset = 0 if cache is None else cache.offset + cache.length
        reset = tokens == DOC
        segment = mx.cumsum(reset.astype(mx.int32), axis=1)
        if not start:
            segment = segment + cache.segment
        pending = []

        def blocks(x, left, right):
            for slot in range(left, right):
                block = self.blocks[order[slot]]
                if recompute:

                    def call(value, tag, boundary, layer=block):
                        return layer(value, tag, boundary, None, 0, reference)[0]

                    x = checkpoint(block, call)(x, segment, reset)
                else:
                    old = None if start else cache.slots[slot]
                    x, state = block(x, segment, reset, old, offset, reference)
                    if cache is not None:
                        pending.append(state)
            return x

        split = spec.shared_start
        words = self.embedding[tokens]
        anchor = blocks(words.astype(dtype), 0, split)
        amplitude = mx.stop_gradient(scale(anchor))
        marker = tokens == CALL
        at = mx.argmax(marker, axis=1)
        result = None
        writer = None
        history = []
        memory = None if start else cache.memory
        periodic = prompt["periods"] @ self.interface["periods"].T
        h = anchor
        for j in range(depth):
            step = mx.broadcast_to(mx.array([math.log1p(j), math.sin(j), math.cos(j)]), (b, 3))
            code = self.clock(mx.concatenate([step, prompt["clock"]], 1)) + periodic
            x = anchor + code.astype(dtype)[:, None]
            if j:
                movement = norm((h - anchor).astype(mx.float32))
                x = x + (amplitude * mx.tanh(self.message) * movement).astype(dtype)
                if result is not None:
                    x = x + result
            h = blocks(x, split + 2 * j, split + 2 * j + 2)
            if start and j < commit:
                previous = memory["slots"] if carry and memory is not None else None
                memory = remember(
                    self, h, words, prompt, previous, comparison=comparison, observe=observe
                )
                history.append(memory["aux"])
            if j + 1 == commit:
                writer = h[mx.arange(b), at].astype(mx.float32)
                if execute is not None:
                    if not mx.all(mx.sum(marker, 1) == 1).item():
                        raise ValueError("missing actual marker")
                    actions = decode(self, memory, writer, incremental=True, compact=True)[
                        "actions"
                    ]
                    returns = execute(actions)
                if returns is not None:
                    if returns.shape != (b, RETURN_SIZE) or returns.dtype != mx.float32:
                        raise ValueError("expected the executor return ABI")
                    result = mx.where(
                        marker[..., None], self.bridge(returns).astype(dtype)[:, None, :], 0
                    )
                    if commit == depth:
                        h = h + result
        h = blocks(h, split + 2 * depth, len(order))
        h = mx.fast.rms_norm(h, self.final_norm.astype(dtype), EPSILON)
        places = active = next_reader = None
        if prior is not None or returns is not None:
            if prior is not None:
                returns = prior.payload
            count, signs, active, next_reader = progress(tokens, marker, returns, prior)
            h, places = self.reader(h, returns, count, signs, active)
        # No access to a future decision. The decision itself already reads memory.
        if prior is None:
            positions = mx.arange(length)[None, :] + (0 if start else cache.length)
            direct_now = (positions >= prompt["end"][:, None]) & (
                mx.cumsum(marker.astype(mx.int32), 1) == 0
            )
            if observe:
                if cache is not None:
                    raise ValueError("attention observations require a full teacher sequence")
                grounded, address = direct(self, h, memory, decision=prompt["end"])
                history[-1]["lookup"] = address
            else:
                grounded = direct(self, h, memory)
            h = mx.where(direct_now[..., None], grounded, h)
        if cache is not None:
            cache.signature = signature
            cache.slots = tuple(pending)
            cache.segment = segment[:, -1:]
            cache.length += length
            cache.prompt = prompt
            cache.memory = memory
            cache.reader = next_reader
        return dict(
            hidden=h, memory=memory, writer=writer, history=history, places=places, active=active
        )
