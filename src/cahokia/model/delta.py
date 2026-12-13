"""FP32 gated delta memory. State is K x V and is private to one loop invocation."""

import mlx.core as mx


def sequential(q, k, v, log_alpha, beta, reset, state):
    """Literal differentiable recurrence, also used for incremental decoding."""
    outputs = []
    for i in range(q.shape[2]):
        key = k[:, :, i:i+1]
        keep = mx.where(reset[:, None, i:i+1, None], 0.0, mx.exp(log_alpha[:, :, i:i+1, None]))
        before = state * keep
        correction = beta[:, :, i:i+1, None] * (v[:, :, i:i+1] - key @ before)
        state = before + key.swapaxes(-1, -2) @ correction
        outputs.append(q[:, :, i:i+1] @ state)
    return mx.concatenate(outputs, axis=2), state


def chunked(q, k, v, log_alpha, beta, reset, state, size=32):
    """Parallel solve inside each chunk, then carry one matrix between chunks.

    For write errors w, (I + L)w = beta * (v - decay * k @ incoming).
    L is strictly lower triangular, so the inverse polynomial terminates exactly.
    Form all local operators together. Never build a T x D x D state tape.
    """
    batch, heads, length, _ = q.shape
    if size < 1 or size & (size - 1):
        raise ValueError("delta chunk size must be a power of two")
    padding = (-length) % size
    count = (length + padding) // size

    def chunks(x):
        if padding:
            x = mx.pad(x, [(0, 0), (0, 0), (0, padding), (0, 0)])
        return x.reshape(batch, x.shape[1], count, size, x.shape[-1])

    q, k, v = map(chunks, (q, k, v))
    b = chunks(beta[..., None])
    rates = chunks(log_alpha[..., None])
    edges = chunks(reset[:, None, :, None].astype(mx.int32))
    segment = mx.cumsum(edges, axis=-2)
    same = segment == segment.swapaxes(-1, -2)
    # Subtracting two whole-chunk sums after a reset retains rounding error
    # from the preceding document. Exclude those terms *before* summation.
    # At the reset itself the incoming state is zero, regardless of its gate.
    local = mx.tril(same.astype(mx.float32)) @ mx.where(edges != 0, 0., rates)
    d = mx.where(segment == 0, mx.cumsum(rates, axis=-2), local)
    start = mx.where(segment == 0, mx.exp(d), 0.0)
    distance = d - d.swapaxes(-1, -2)
    decay = mx.tril(mx.exp(mx.minimum(distance, 0.0)) * same)
    kt = k.swapaxes(-1, -2)
    power = -mx.tril((k @ kt) * decay * b, -1)
    inverse = mx.eye(size) + power
    for _ in range(size.bit_length() - 2):
        power = power @ power
        inverse = inverse + power @ inverse

    solve = inverse * b.swapaxes(-1, -2)
    base = solve @ v
    incoming = solve @ (start * k)
    taper = kt * decay[..., -1:, :]
    ends = start[..., -1:, :]
    history = []
    for i in range(count):
        history.append(state)
        writes = base[:, :, i] - incoming[:, :, i] @ state
        state = state * ends[:, :, i] + taper[:, :, i] @ writes
    previous = mx.stack(history, axis=2)
    writes = base - incoming @ previous
    y = (q * start) @ previous + ((q @ kt) * decay) @ writes
    return y.reshape(batch, heads, count * size, v.shape[-1])[:, :, :length], state


def delta_memory(q, k, v, gates, reset, state=None, *, reference=False, size=32):
    shape = (q.shape[0], q.shape[1], q.shape[-1], v.shape[-1])
    if state is None:
        state = mx.zeros(shape, mx.float32)
        # With no incoming state the leading document marker is redundant.
        # Preserve the original single-document reduction order. Never discard
        # a leading reset on an incremental call with a real carry.
        reset = reset & (mx.arange(q.shape[2]) != 0)
    if state.shape != shape:
        raise ValueError("inconsistent delta cache shape")

    def unit(x):
        x = x.astype(mx.float32)
        return x * mx.rsqrt(mx.maximum(mx.sum(x * x, axis=-1, keepdims=True), 1e-12))

    groups = q.shape[1] // k.shape[1]
    alpha, write = gates
    # log(sigmoid(x)) stays finite even when the gate saturates.
    log_alpha = -mx.logaddexp(0.0, -alpha.astype(mx.float32))
    beta = mx.sigmoid(write.astype(mx.float32))
    args = (unit(q), mx.repeat(unit(k), groups, axis=1), mx.repeat(v.astype(mx.float32), groups, axis=1),
            log_alpha, beta, reset, state)
    y, state = sequential(*args) if reference or q.shape[2] == 1 else chunked(*args, size=size)
    return y.astype(q.dtype), state
