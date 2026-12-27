"""Two learned occurrence passes. The only keys exposed to cross-attention are prompt tokens."""

import math

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

from cahokia.iii.model import norm
from cahokia.model import EPSILON

from .spec import additions, WIDTH, HEADS

MASK = -1e9


def initialize(key):
    shapes = additions()
    leaves = {}
    for (name, shape), k in zip(shapes.items(), mx.random.split(key, len(shapes)), strict=True):
        if name.endswith("norm"):
            v = mx.ones(shape)
        elif name in ("interface.periods", "answer.gain", "interface.distance") or name.endswith(
            ("bias", "offset")
        ):
            v = mx.zeros(shape)
        elif name == "interface.carry":
            v = mx.full(shape, 0.1)
        else:
            scale = shape[-1] ** -0.5
            if name in (
                "prefix.op",
                "prefix.register",
                "prefix.start",
                "prefix.slot",
                "interface.kind",
            ):
                scale = 0.5
            elif name.endswith((".out", ".down")):
                scale *= 0.5
            leaves_seed = mx.random.normal(shape, key=k)
            v = leaves_seed * scale
        leaves[name] = v
    return tree_unflatten(leaves)


def rms(x, weight):
    return mx.fast.rms_norm(x, weight, EPSILON)


def linear(x, mat):
    """One packed projection even when the rows have several semantic axes."""
    if mat.ndim == 2:
        return x @ mat.T
    return (x @ mat.reshape(-1, mat.shape[-1]).T).reshape(*x.shape[:-1], *mat.shape[:-1])


def coordinates(n):
    phases = mx.arange(n, dtype=mx.float32)[:, None] * mx.exp(
        mx.arange(WIDTH // 2, dtype=mx.float32) * (-2 * math.log(10000) / WIDTH)
    )
    return mx.concatenate([mx.sin(phases), mx.cos(phases)], -1)


def heads(x):
    return x.reshape(x.shape[0], x.shape[1], HEADS, 64).swapaxes(1, 2)


def kv(layer, source):
    return heads(linear(source, layer["k"])), heads(linear(source, layer["v"]))


def bounded(x):
    """Unit RMS ceiling, linear at the origin and differentiable throughout."""
    return mx.fast.rms_norm(x, None, 1.0)


def literals(x):
    """Protect the distinct input of each occurrence. Leave clock and readout rows intact."""
    return mx.concatenate([bounded(x[:, :32]), x[:, 32:]], axis=1)


def attend(query, keys, values, bias):
    # The two literal attention paths use bounded per-head content scores.
    # Apply positional/relationship bias and the original padding mask afterwards.
    local = bounded(query[:, :, :32]) @ bounded(keys).swapaxes(-1, -2)
    other = query[:, :, 32:] @ keys.swapaxes(-1, -2)
    scores = mx.concatenate([local, other], axis=2) * (1 / 8) + bias
    return mx.softmax(scores, axis=-1) @ values, scores


def residual(x, update, layer, *, memory=False):
    y = update.swapaxes(1, 2).reshape(x.shape)
    change = linear(y, layer["out"])
    return x + (literals(change) if memory else change)


def feed(x, layer, *, memory=False):
    y = rms(x, layer["ff_norm"])
    change = linear(nn.silu(linear(y, layer["gate"])) * linear(y, layer["up"]), layer["down"])
    return x + (literals(change) if memory else change)


def relations(model, states, prompt, comparison):
    """First-layer assignment and comparison logits. No assignment labels are consumed."""
    b = states.shape[0]
    weights = model.binding
    literals = states[:, :32]
    ids = linear(literals, weights["identity"])
    affinity = (ids @ ids.swapaxes(1, 2)) * (128**-0.5)
    pred = linear(literals, weights["previous"])
    null = mx.broadcast_to(weights["null"], (b, 1, 128))
    candidates = mx.concatenate([pred[:, :, 1], null], axis=1)
    scores = (pred[:, :, 0] @ candidates.swapaxes(1, 2)) * (128**-0.5)
    pos = mx.arange(32)
    known = prompt["known"][:, :32]
    earlier = (pos[:, None] > pos[None, :])[None] & known[:, None, :]
    legal = mx.concatenate([earlier, mx.ones((b, 32, 1), mx.bool_)], axis=2)
    predecessor = mx.where(legal, scores, MASK)
    valid = known[:, :, None] & known[:, None, :]
    same = mx.where(valid & (pos[:, None] != pos[None, :])[None], mx.sigmoid(affinity), 0)
    prev = mx.where(valid, mx.softmax(predecessor, -1)[:, :, :32], 0)
    links = mx.pad(mx.stack([same, prev], axis=-1), [(0, 0), (0, 4), (0, 4), (0, 0)])

    c = model.compare
    nodes = linear(states[:, :35], c["nodes"])
    features = (
        nodes[:, :, None, 0, :]
        + nodes[:, None, :, 1, :]
        + linear(prompt["pairs"], c["delta"])
        + c["bias"]
    )
    order = linear(nn.gelu(features), c["order"]) + c["offset"]
    weights = mx.softmax(order, -1) if comparison else mx.zeros_like(order)
    available = mx.concatenate([known, mx.ones((b, 3), mx.bool_)], axis=1)
    weights = mx.where((available[:, None, :] & available[:, :, None])[..., None], weights, 0)
    channels = mx.concatenate([links, mx.pad(weights, [(0, 0), (0, 1), (0, 1), (0, 0)])], axis=-1)
    bias = linear(channels, c["attention"]).transpose(0, 3, 1, 2)
    return dict(
        same=affinity,
        previous=predecessor,
        order=order,
        roles=linear(literals, model.binding["roles"]),
    ), bias


def remember(model, h, words, prompt, previous=None, *, comparison=True, observe=False):
    b, length = h.shape[:2]
    w = model.interface
    known = prompt["known"]
    end = prompt["end"]
    indices = mx.arange(b)
    at = prompt["at"]
    time = mx.arange(length)[None, :]
    valid = time <= end[:, None]
    state = norm(h.astype(mx.float32))
    # Zero outside the prompt before projection as well as masking attention.
    x = mx.where(valid[..., None], state, 0)
    y = mx.where(valid[..., None], norm(words.astype(mx.float32)), 0)
    context = (linear(x, w["context"]) + linear(y, w["word"])) * (2**-0.5)
    literal = context[indices[:, None], at] + w["kind"][1] + coordinates(32)[None]
    clocks = w["kind"][2 + 2 * mx.arange(3)[None, :] + known[:, 32:].astype(mx.int32)]
    numbered = mx.concatenate([literal, clocks], axis=1) + linear(prompt["number"], w["number"])
    readout = linear(state[indices, end], w["query"]) + w["kind"][0]
    slots = mx.concatenate([numbered, readout[:, None]], axis=1)
    if previous is not None:
        slots = slots + mx.tanh(w["carry"]) * previous
    live = mx.concatenate([known[:, :32], mx.ones((b, 4), mx.bool_)], axis=1)
    self_bias = mx.where(live[:, None, None, :], 0.0, MASK)
    distance = mx.clip(time[:, None, :] - at[:, :, None], -64, 64) + 64
    relative = w["distance"].T[distance].transpose(0, 3, 1, 2)
    cross_bias = mx.pad(relative, [(0, 0), (0, 0), (0, 4), (0, 0)])
    cross_bias = mx.where(valid[:, None, None, :], cross_bias, MASK)
    slots = literals(slots)
    audit = {}
    for i in range(2):
        layer = model.memory[str(i)]
        a = layer["self"]
        z = rms(slots, a["norm"])
        if observe == "audit":
            audit["input" + str(i)] = slots
        update, self_scores = attend(heads(linear(z, a["q"])), *kv(a, z), self_bias)
        slots = residual(slots, update, a, memory=True)
        if observe == "audit":
            audit["self" + str(i)] = self_scores
            audit["middle" + str(i)] = slots
        a = layer["cross"]
        q = heads(linear(rms(slots, a["norm"]), a["q"]))
        keys, values = kv(a, context)
        update, scores = attend(q, keys, values, cross_bias)
        slots = residual(slots, update, a, memory=True)
        if observe == "audit":
            audit["projected" + str(i)] = slots
        slots = feed(slots, layer, memory=True)
        if i == 0:
            labels, bias = relations(model, norm(slots), prompt, comparison)
            self_bias = self_bias + bias
            if observe:
                labels["mapping"] = scores[:, 0, :32]
        if observe == "audit":
            audit["output" + str(i)] = slots
            audit["cross" + str(i)] = scores
            labels.update(audit)
    slots = mx.where(live[..., None], rms(slots, model.memory["norm"]), 0)
    return dict(
        slots=slots,
        live=live,
        aux=labels,
        route=slots[:, -1] @ model.answer["route"] + model.answer["bias"],
    )


def direct(model, h, memory, *, decision=None):
    """Learn a prompt read for the first and every later direct token."""
    slots = memory["slots"]
    query = bounded(linear(h.astype(mx.float32), model.interface["query"]))
    scores = (query @ slots.swapaxes(1, 2)) * (WIDTH**-0.5)
    scores = mx.where(memory["live"][:, None, :], scores, MASK)
    probability = mx.softmax(scores, -1)
    update = linear(probability @ slots, model.answer["output"])
    result = h + (mx.tanh(model.answer["gain"]) * update).astype(h.dtype)
    if decision is None:
        return result
    return result, scores[mx.arange(h.shape[0]), decision]
