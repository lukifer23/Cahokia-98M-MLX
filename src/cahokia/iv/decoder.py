"""Causal writes to a learned register bank. Only the final selected tape crosses to the host."""

import mlx.core as mx
import mlx.nn as nn

from cahokia.iii.model import norm

from .features import REGISTERS
from .memory import MASK, coordinates, feed, heads, kv, linear, residual, rms
from .spec import ACTIONS, SLOTS, WIDTH

COMMUTATIVE = (2, 4, 6, 7)


def number(op, a, b):
    return mx.where(op == 1, a, 40 + (op - 2) * 1600 + a * 40 + b)


def fields(index):
    v = mx.maximum(index - 40, 0)
    return mx.stack(
        [
            mx.where(index < 40, 1, 2 + v // 1600),
            mx.where(index < 40, index, v // 40 % 40),
            mx.where(index < 40, 32, v % 40),
        ],
        axis=-1,
    )


def joint(weights, h, z, legal):
    """All ordered binary pairs and one copy of each unary choice, in FP32."""
    batch, t = h.shape[:2]
    n = batch * t
    h = h.reshape(n, WIDTH).astype(mx.float32)
    z = z.reshape(n, 40, WIDTH).astype(mx.float32)
    q = linear(h, weights["query"])
    k = linear(z, weights["key"])
    unary_left = (q[:, :7] @ k[:, :, 0].swapaxes(1, 2)) * (1 / 8)
    right = (q[:, 7:] @ k[:, :, 1].swapaxes(1, 2)) * (1 / 8)
    pair = linear(z, weights["pair"])
    gate = mx.tanh(linear(h, weights["gate"]))
    u = pair[:, None, :, 0, :] * gate[:, :, None, :]
    interaction = (u @ pair[:, None, :, 1, :].swapaxes(-1, -2)) * (32**-0.5)
    op = linear(h, weights["op"])
    # Equal base mass per operation at zero evidence, independent of arity and occupancy.
    m = mx.broadcast_to(legal[:, None, :], (batch, t, 40)).reshape(n, 40)
    log_count = mx.log(mx.sum(m, axis=-1).astype(mx.float32))
    load = op[:, 0, None] + unary_left[:, 0] - log_count[:, None]
    double = (
        (op[:, 1:] - 2 * log_count[:, None])[:, :, None, None]
        + unary_left[:, 1:, :, None]
        + right[:, :, None, :]
        + interaction
    )
    valid = m[:, None, :, None] & m[:, None, None, :]
    scores = mx.concatenate(
        [mx.where(m, load, MASK), mx.where(valid, double, MASK).reshape(n, -1)], -1
    )
    return dict(
        logits=scores.reshape(batch, t, ACTIONS),
        halt=(h @ weights["stop"] + weights["stop_bias"]).reshape(batch, t),
        compatible=(h @ weights["compatible"] + weights["compatible_bias"]).reshape(batch, t),
    )


def nll(scores, target):
    """Marginalize proven local swaps once. Distinct occurrences retain distinct addresses."""
    op, a, b = target[..., 0], target[..., 1], target[..., 2]
    op = mx.clip(op, 1, 7)
    a, b = mx.clip(a, 0, 39), mx.clip(b, 0, 39)
    left = mx.take_along_axis(scores, number(op, a, b)[..., None], axis=-1)[..., 0]
    right = mx.take_along_axis(scores, number(op, b, a)[..., None], axis=-1)[..., 0]
    other = ((op == 2) | (op == 4) | (op == 6) | (op == 7)) & (a != b)
    acceptable = mx.where(other, mx.logaddexp(left, right), left)
    return mx.logsumexp(scores, -1) - acceptable


def matches(action, reference):
    op = action[..., 0]
    equal = mx.all(action == reference, axis=-1)
    swap = (op == reference[..., 0]) & ((op == 2) | (op == 4) | (op == 6) | (op == 7))
    return equal | (
        swap & (action[..., 1] == reference[..., 2]) & (action[..., 2] == reference[..., 1])
    )


def initial(model, memory, marker):
    p = model.prefix
    slots = memory["slots"]
    b = slots.shape[0]
    query = norm(slots[:, -1] + linear(norm(marker.astype(mx.float32)), model.interface["query"]))
    bank = linear(mx.array(REGISTERS), model.interface["number"]) + p["register"]
    bank = mx.broadcast_to(bank[None], (b, SLOTS, WIDTH))
    previous = mx.broadcast_to(p["start"][None], (b, WIDTH))
    live = mx.ones((b,), mx.bool_)
    legal = mx.concatenate([memory["live"][:, :32], mx.ones((b, SLOTS), mx.bool_)], axis=1)
    return query, bank, previous, live, legal


def write(p, bank, addresses, action, t, live):
    """Read both old addresses before overwriting 32+t. No executor or value oracle."""
    idx = mx.arange(action.shape[0])
    op = action[:, 0]
    active = live & (op > 0)
    left = addresses[idx, mx.clip(action[:, 1], 0, 39)]
    right = addresses[idx, mx.clip(action[:, 2], 0, 39)]
    x = p["op"][mx.clip(op - 1, 0, 6)] + linear(left, p["arguments"][0])
    x = x + mx.where((op != 1)[:, None], linear(right, p["arguments"][1]), 0)
    summary = linear(nn.gelu(x), p["write"])
    changed = active[:, None] & (mx.arange(8)[None] == t)
    updated = mx.where(changed[..., None], (summary + p["register"][t])[:, None, :], bank)
    return updated, summary, active


def cross(layer, x, static, banks, valid):
    """Share the projected prompt across time. Index registers at the pre-write time."""
    q = heads(linear(rms(x, layer["norm"]), layer["q"]))
    ks, vs = static
    b, t, r, d = banks.shape

    def project(mat):
        return linear(banks, mat).reshape(b, t, r, 8, 64).transpose(0, 3, 1, 2, 4)

    kr, vr = project(layer["k"]), project(layer["v"])
    scores = mx.where(valid[:, None, None, :], (q @ ks.swapaxes(-1, -2)) * (1 / 8), MASK)
    other = mx.sum(q[..., None, :] * kr, -1) * (1 / 8)
    weights = mx.softmax(mx.concatenate([scores, other], -1), axis=-1)
    update = weights[:, :, :, :-8] @ vs + mx.sum(weights[:, :, :, -8:, None] * vr, axis=-2)
    return residual(x, update, layer)


def layers(model, x, banks, memory, static, cache=None):
    new = []
    for i in range(2):
        w = model.decoder[str(i)]
        a = w["self"]
        y = rms(x, a["norm"])
        q = heads(linear(y, a["q"]))
        k, v = kv(a, y)
        if cache:
            k = mx.concatenate([cache[i][0], k], 2)
            v = mx.concatenate([cache[i][1], v], 2)
        new.append((k, v))
        scores = (q @ k.swapaxes(-1, -2)) * (1 / 8)
        if x.shape[1] > 1:
            steps = mx.arange(x.shape[1])
            scores = mx.where(steps[:, None] >= steps[None, :], scores, MASK)
        x = residual(x, mx.softmax(scores, -1) @ v, a)
        x = cross(w["cross"], x, static[i], banks, memory["live"])
        x = feed(x, w)
    return rms(x, model.decoder["norm"]), new


def decode(
    model, memory, marker, *, forced=None, incremental=False, diagnostics=False, compact=False
):
    """Teacher full sequence, cached forced prefix or greedy device unroll, all with one shift."""
    if forced is None and not incremental:
        raise ValueError("autonomous decoding is incremental")
    steps = SLOTS if forced is None else forced.shape[1]
    if forced is not None and (
        forced.ndim != 3
        or forced.shape[0] != marker.shape[0]
        or forced.shape[2] != 3
        or not 1 <= steps <= SLOTS
        or forced.dtype != mx.int32
    ):
        raise ValueError("invalid teacher tape")
    p = model.prefix
    query, bank, prev, live, legal = initial(model, memory, marker)
    positions = coordinates(40)
    literals = memory["slots"][:, :32]
    static = [kv(model.decoder[str(i)]["cross"], memory["slots"]) for i in range(2)]
    inputs = []
    banks = []
    states = []
    addresses = []
    results = []
    actions = []
    cache = None
    masks = []
    for t in range(steps):
        x = (query + prev + p["slot"][t])[:, None, :]
        z = norm(mx.concatenate([literals, bank], axis=1) + positions[None])
        registers = z[:, None, 32:]
        masks.append(live)
        if incremental:
            h, cache = layers(model, x, registers, memory, static, cache)
            out = joint(model.action, h, z[:, None], legal)
            if forced is None:
                best = fields(mx.argmax(out["logits"][:, 0], axis=-1).astype(mx.int32))
                stop = (out["halt"][:, 0] >= 0) if t else mx.zeros_like(live)
                choice = mx.where((live & ~stop)[:, None], best, 0)
            else:
                choice = forced[:, t]
            if not compact:
                results.append(out)
            if diagnostics:
                states.append(h)
        else:
            inputs.append(x)
            addresses.append(z)
            choice = forced[:, t]
        if not incremental or diagnostics:
            banks.append(registers)
        chosen = mx.where(live[:, None], choice, 0)
        actions.append(chosen)
        if t + 1 < steps:
            bank, summary, live = write(p, bank, z, chosen, t, live)
            prev = mx.where(live[:, None], summary, prev)
    if incremental:
        out = (
            {}
            if compact
            else {k: mx.concatenate([item[k] for item in results], 1) for k in results[0]}
        )
        if diagnostics:
            out["states"] = mx.concatenate(states, 1)
    else:
        h, _ = layers(model, mx.concatenate(inputs, 1), mx.concatenate(banks, 1), memory, static)
        out = joint(model.action, h, mx.stack(addresses, 1), legal)
        if diagnostics:
            out["states"] = h
    if diagnostics:
        out["banks"] = mx.concatenate(banks, 1)
    out.update(actions=mx.stack(actions, axis=1), live=mx.stack(masks, axis=1))
    return out


def tape(rows, count):
    """Validate the selected wire shape before the separate bounded interpreter."""
    if len(rows) != 8 or type(count) is not int or not 0 <= count <= 32:
        raise ValueError("bad generated length or count")
    result = []
    ended = False
    for row in rows:
        if len(row) != 3 or any(type(field) is not int for field in row):
            raise ValueError("bad wire types")
        op, a, b = row
        if op == 0:
            if not result or a or b:
                raise ValueError("bad halt")
            ended = True
        elif (
            ended
            or op not in range(1, 8)
            or (op == 1 and b != 32)
            or not all(0 <= v < count or 32 <= v < 40 for v in (a, b))
        ):
            raise ValueError("invalid generated action")
        else:
            result.append(tuple(row))
    return tuple(result)
