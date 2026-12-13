"""Localize the production cache test including positions outside the objective."""

import mlx.core as mx

from cahokia.eval.ii_numerics import relative


def compare(model, example, index, depth, *, precision, sequential):
    tokens, _, mask, clock, marker, returns, _, _ = [v[index:index+1] for v in example]
    pos = marker.item()
    end = pos+mx.sum(mask).item()-1
    options = dict(clock=clock, dtype=mx.float32 if precision=="fp32" else mx.bfloat16, reference=sequential)
    args = dict(positions=marker, returns=returns)
    full, writer = model.forward(tokens, depth, **args, **options)
    cache = model.new_cache(depth, capacity=tokens.shape[1])
    prefix = model.hidden(tokens[:, :pos], depth, cache=cache, **options)
    mid, cached = model.forward(tokens[:, pos:pos+1], depth, positions=mx.array([0]),
                                returns=returns, cache=cache, **options)
    tail = model.hidden(tokens[:, pos+1:], depth, cache=cache, **options)
    joined = mx.concatenate((prefix, mid, tail), axis=1)
    delta = relative(full, joined)
    w = relative(writer, cached)
    # Independently check future-label invariance and document isolation in the native path.
    altered = mx.concatenate((tokens[:, :pos+1], mx.full((1, 127-pos), 11, mx.int32)), axis=1)
    future, other = model.forward(altered, depth, **args, **options)
    if not mx.array_equal(writer, other).item() or not mx.array_equal(full[:, :pos+1], future[:, :pos+1]).item():
        raise ArithmeticError("future token affected the marker")
    reset = mx.concatenate((tokens[:, :38], mx.array([[0]]), tokens[:, 39:]), axis=1)
    changed = mx.concatenate((mx.full((1, 38), 12, mx.int32), reset[:, 38:]), axis=1)
    if not mx.array_equal(model.hidden(reset, depth, **options)[:, 38:],
                          model.hidden(changed, depth, **options)[:, 38:]).item():
        raise ArithmeticError("packed reset leakage")
    return dict(depth=depth, precision=precision, explicit=sequential, full=delta, writer=w,
                passed=max(delta,w)<.05, marker=relative(full[:, pos], mid[:, 0]),
                prefix=relative(full[:, :pos], prefix), active=relative(full[:, :end], joined[:, :end]),
                answer=relative(full[:, pos:end], joined[:, pos:end]),
                padding=relative(full[:, end:], joined[:, end:]), active_positions=end)


def localize(model, example, check):
    rows = []
    for precision, explicit in (("bf16", False), ("fp32", False), ("bf16", True), ("fp32", True)):
        for depth in (1, 2, 3):
            result = compare(model, example, 0, depth, precision=precision, sequential=explicit)
            rows.append(result)
            check()
    return rows
