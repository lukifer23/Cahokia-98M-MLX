"""Synchronized release measurements. No changes to model, live optimizer or sampling."""

from copy import copy
from statistics import median
from time import monotonic

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from .batch import verify_event
from .config import CALL, partition
from .execution import execute
from .model import attention, norm, append_kv
from .tokenizer import prompt_ids
from .training import finite_state, rates, validate_optimizer


def timed(call):
    begin = monotonic()
    result = call()
    mx.eval(result)
    return result, monotonic() - begin


def finite(model, opt):
    valid, seconds = timed(lambda: finite_state(model, opt))
    if not valid.item():
        raise ArithmeticError("nonfinite profile state")
    return seconds


def transformations(stepper, gradients, total_norm, guard):
    """Measure each transform once with fresh state containers, discarding its proposed weights."""
    model, opt = stepper.model, stepper.opt
    config = model.config
    validate_optimizer(config, opt, 0)
    before = tree_flatten([model.trainable_parameters(), opt.state])
    guard()
    measured = {}
    limit = mx.minimum(1.0, config.training.clip_norm / mx.maximum(total_norm, 1e-12))
    scaled, elapsed = timed(lambda: tree_map(lambda g: g * limit, gradients))
    leaves = tree_flatten(scaled)
    if {k: g.shape for k, g in leaves} != config.model.inventory():
        raise ValueError("profiling needs every trainable gradient")
    for name, source, lr in zip(
        ("muon", "embedding", "auxiliary"), opt.optimizers, rates(config), strict=True
    ):
        guard()
        selected = [(k, g) for k, g in leaves if partition(k) == name]
        group = tree_unflatten(selected)
        # MLX tensors are immutable here. apply_gradients does mutate nested optimizer
        # dictionaries, so reproduce the tree and never call update() on the model.
        scratch = copy(source)
        scratch.state = tree_map(lambda a: a, source.state)
        scratch.init(group)
        scratch.learning_rate = lr / config.training.warmup
        mx.eval(scratch.state)
        proposed, seconds = timed(
            lambda scratch=scratch: (scratch.apply_gradients(group, model), scratch.state)
        )
        if (
            scratch.step.item() != 1
            or not mx.all(
                mx.stack(
                    [
                        mx.all(mx.isfinite(x))
                        for _, x in tree_flatten(proposed)
                        if x.dtype == mx.float32
                    ]
                )
            ).item()
        ):
            raise ArithmeticError("nonfinite proposed optimizer state")
        measured[name] = dict(
            seconds=seconds, parameters=sum(x.size for _, x in selected), leaves=len(selected)
        )
        del proposed, scratch
    after = tree_flatten([model.trainable_parameters(), opt.state])
    if any(a != b or u is not v for (a, u), (b, v) in zip(before, after, strict=True)):
        raise ArithmeticError("profiling mutated live state")
    validate_optimizer(config, opt, 0)
    return dict(groups=measured, clipping=elapsed, finite=finite(model, opt))


def dispatch(model, tokenizer, engine, event, dtype, guard):
    """Time a real supplied-marker writer dispatch and an independently verified reference."""
    guard()
    depth = 2
    ids = prompt_ids(tokenizer, event.text)
    cache = model.new_cache(depth, len(ids) + 1)
    x = mx.array([ids])
    clock = mx.array([event.clock.features()])
    mx.eval(x, clock)

    def prefill():
        h = model.forward(x, depth, cache=cache, dtype=dtype, clock=clock)
        return h.hidden, cache.slots

    _, prefill_time = timed(prefill)
    payload = {}

    def run(scores):
        start = monotonic()
        mx.eval(scores)
        ready = monotonic()
        host = scores[0].tolist()
        transfer = monotonic()
        call = execute(engine, event.text, host)
        dispatched = monotonic()
        encoded = mx.array([call.result.features()])
        mx.eval(encoded)
        payload.update(
            wait_for_writer=ready - start,
            host=transfer - ready,
            dispatch=dispatched - transfer,
            encoding=monotonic() - dispatched,
            status=call.result.status,
            writer_slots=len(call.program),
        )
        return encoded

    guard()
    started = monotonic()
    out = model.forward(
        mx.array([[CALL]]), depth, cache=cache, dtype=dtype, positions=mx.array([0]), execute=run
    )
    mx.eval(model.logits(out.hidden), cache.slots)
    call_time = monotonic() - started
    repeats = []
    for _ in range(5):
        start = monotonic()
        result = verify_event(engine, event)
        repeats.append(monotonic() - start)
        if result is None or result.status != "ok":
            raise ArithmeticError("profile requires a verified program")
    return dict(
        prefix=len(ids),
        prefill=prefill_time,
        marker_to_logits=call_time,
        reference_median=median(repeats),
        **payload,
    )


def global_attention(model, dtype, guard):
    """Time real global attention, append only, and a short-query MLX specialization probe."""
    spec = model.config.model
    block = model.blocks[spec.layout.index("G")]
    traces = []

    def probe(q, k, v, mask):
        traces.append(k.shape[2])
        return attention(q, k, v, mask, False)

    compiled = mx.compile(probe)
    observations = {}
    for n in sorted({min(x, spec.context_limit - 1) for x in (256, 1024, 2048)}):
        guard()
        h = norm(model.embedding[(mx.arange(n) % spec.vocab)[None, :]].astype(dtype))
        q, k, v = (
            layer(h).reshape(1, n, -1, spec.dim).transpose(0, 2, 1, 3)
            for layer in (block.q, block.k, block.v)
        )
        tags = mx.zeros((1, n), mx.int32)
        mx.eval(q, k, v, tags)
        (output, previous), prefill = timed(lambda: block.attend(q, k, v, tags, None, 0, False))
        if not mx.all(mx.isfinite(output)).item():
            raise ArithmeticError("nonfinite global attention")
        del output
        single = (q[:, :, -1:], k[:, :, -1:], v[:, :, -1:], tags[:, -1:])
        mx.eval(single)
        pk, pv, _ = previous

        def append():
            return append_kv(previous, *single[1:])

        def decode():
            return block.attend(*single, previous, n, False)

        # Compare an immutable pre-sized buffer with 64 tokens of spare capacity.
        # Hold on to the prior view throughout the trial as the caller does in inference.
        padded = tuple(
            mx.pad(a, [(0, 0)] * axis + [(0, 64)] + [(0, 0)] * (a.ndim - axis - 1))
            for a, axis in zip(previous, (2, 2, 1), strict=True)
        )
        mx.eval(padded)

        def substitute(old, k, v, tags):
            index = mx.array([n], mx.int32)
            return (
                mx.slice_update(old[0], k, index, [2])[:, :, : n + 1],
                mx.slice_update(old[1], v, index, [2])[:, :, : n + 1],
                mx.slice_update(old[2], tags, index, [1])[:, : n + 1],
            )

        def buffered():
            return substitute(padded, *single[1:])

        def reserved():
            return block.attend(*single, padded, n, False, substitute)

        costs = []
        for _ in range(5):
            joined, copy_time = timed(append)
            candidate, bounded = timed(buffered)
            (step, current), decode_time = timed(decode)
            (alternative, _), reserved_time = timed(reserved)
            costs.append((copy_time, decode_time, bounded, reserved_time))
        if (
            any(not mx.array_equal(x, y).item() for x, y in zip(joined, candidate, strict=True))
            or not mx.array_equal(step, alternative).item()
        ):
            raise ArithmeticError("pre-sized append differs")
        if current[0].shape[2] != n + 1 or not mx.all(mx.isfinite(step)).item():
            raise ArithmeticError("invalid attention append")
        guard()
        # Compilation of a single operator is a controlled diagnostic.
        # Production incremental inference uses eager MLX and growing lengths.
        mask = mx.ones((1, 1, 1, n), mx.bool_)
        args = (single[0], pk, pv, mask)
        mx.eval(args)
        regular = []
        expanded = []
        for _ in range(5):
            ref, right = timed(lambda: attention(*args, True))
            baseline, left = timed(lambda: attention(*args, False))
            regular.append(left)
            expanded.append(right)
        grouping_error = mx.max(mx.abs(baseline.astype(mx.float32) - ref.astype(mx.float32))).item()
        if not grouping_error < (0.05 if dtype == mx.bfloat16 else 0.0001):
            raise ArithmeticError("grouped and expanded attention differ")
        first, cold = timed(lambda: compiled(*args))
        warm = []
        for _ in range(3):
            reused, elapsed = timed(lambda: compiled(*args))
            warm.append(elapsed)
        if not mx.array_equal(first, reused).item():
            raise ArithmeticError("nonrepeatable attention graph")
        error = mx.max(mx.abs(baseline.astype(mx.float32) - first.astype(mx.float32))).item()
        if not error < (0.05 if dtype == mx.bfloat16 else 0.0001):
            raise ArithmeticError("compiled attention probe differs")
        observations[str(n)] = dict(
            prefill=prefill,
            grouped_median=median(regular),
            expanded_median=median(expanded),
            grouping_error=grouping_error,
            append_median=median(t[0] for t in costs),
            buffered_median=median(t[2] for t in costs),
            decode_median=median(t[1] for t in costs),
            reserved_decode_median=median(t[3] for t in costs),
            retained_bytes=sum(x.nbytes for x in previous),
            compiled_first=cold,
            compiled_median=median(warm),
            max_error=error,
        )
    return dict(layer=spec.layout.index("G"), timings=observations, traced_lengths=traces)
