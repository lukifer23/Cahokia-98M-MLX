"""Full-size release checks used only under an approved III compute window."""

from dataclasses import replace

import mlx.core as mx

from .batch import audit
from .checks import check_forward, relative_error
from .config import DOC, DEPTHS
from .objectives import event_work, text_work
from .state import opening_batch, rehearsal_cases
from .training import finite_state, validate_optimizer


def check_cache(model, depth, dtype):
    """Cross the local attention wrap and a document reset at a non-tile boundary."""
    w = model.config.model.window
    n = 2 * w + 13
    x = mx.array([[DOC if i in (0, w + 5) else 64 + i % 500 for i in range(n)]])
    whole = model.forward(x, depth, dtype=dtype)
    other = mx.where(mx.arange(n)[None, :] < w + 5, 67, x)
    changed = model.forward(other, depth, dtype=dtype)
    if not mx.array_equal(whole.hidden[:, w + 5 :], changed.hidden[:, w + 5 :]).item():
        raise ArithmeticError("prefix leaked across document reset")
    cache = model.new_cache(depth, n)
    parts = []
    start = 0
    for stop in (w - 1, w, w + 2, w + 5, w + 6, n - 1, n):
        parts.append(model.forward(x[:, start:stop], depth, dtype=dtype, cache=cache).hidden)
        start = stop
    delta = relative_error(whole.hidden, mx.concatenate(parts, axis=1))
    if not delta < (0.05 if dtype == mx.bfloat16 else 0.0001):
        raise ArithmeticError(f"cache wrap mismatch at depth {depth}: {delta}")
    for block, slot in zip(model.config.model.order(depth), cache.slots, strict=True):
        kind = model.config.model.layout[block]
        if kind in ("S", "G") and slot[0].shape[2] != (w if kind == "S" else n):
            raise ValueError("incorrect attention cache capacity")
        if kind == "D" and slot.dtype != mx.float32:
            raise ValueError("delta carry lost FP32 precision")
    return delta


def preflight(stepper, data, engine, guard):
    from .profile import transformations, dispatch, global_attention
    from .dynamics import probe
    from .snapshots import digests

    model = stepper.model
    c = model.config
    model.parameter_inventory()
    validate_optimizer(c, stepper.opt, 0)
    if (
        not finite_state(model, stepper.opt).item()
        or mx.any(model.reader.output.weight != 0).item()
    ):
        raise ArithmeticError("initial model or reader state invalid")
    guard()
    before = digests(model, stepper.opt)
    result = dict(
        backend="metal" if mx.default_device() == mx.gpu and mx.metal.is_available() else "cpu",
        compiled=stepper.compile,
        bf16=stepper.dtype == mx.bfloat16,
        configuration=c.identity,
        tensors=before,
        short=check_forward(model, mx.bfloat16, 0.25),
        calibration={},
        events=audit(c, data.tokenizer),
    )
    batch = opening_batch(c, data.tokenizer, engine)
    t = c.training
    xy = data.batch(0, t.text_targets, t.context)
    cases = rehearsal_cases(c, data, engine)
    for depth in DEPTHS:
        guard()
        metrics = dict(wrap=check_cache(model, depth, mx.bfloat16))
        for work in (
            text_work(*xy, depth),
            event_work(replace(batch, depth=depth), t.event_microbatch),
        ):
            guard()
            gradients, norm, report = stepper.gradients(work, profile=True, guard=guard)
            if depth == 2 and work.stream == "event":
                result["transforms"] = transformations(stepper, gradients, norm, guard)
            groups = report["gradient_groups"]
            if not all(groups[key] > 0 for key in ("embedding", "outer", "shared")):
                raise ArithmeticError("disconnected core")
            if work.stream == "event" and not all(
                groups[key] > 0 for key in ("clock", "writer", "bridge", "reader")
            ):
                raise ArithmeticError("disconnected specialized path")
            if work.stream == "text" and any(
                groups[key] != 0 for key in ("writer", "bridge", "reader")
            ):
                raise ArithmeticError("unexpected ordinary text gradient")
            if (depth == 1) != (groups["message"] == 0):
                raise ArithmeticError("unexpected recurrent gradient")
            metrics[work.stream] = report
            del gradients
        dynamics = probe(model, cases, depth, stepper.dtype, guard=guard)
        for region in dynamics["regions"].values():
            if any(
                p["gradient"] <= 0 or (i and p["message_to_anchor"] <= 0)
                for i, p in enumerate(region["passes"])
            ):
                raise ArithmeticError("an earlier invocation is disconnected")
        metrics["rehearsal"] = dynamics
        result["calibration"][str(depth)] = metrics
    guard()
    record = max(
        (ex.event for ex in batch.examples if ex.event.required), key=lambda e: len(e.program)
    )
    result["dispatch"] = dispatch(model, data.tokenizer, engine, record, stepper.dtype, guard)
    result["global_attention"] = global_attention(model, stepper.dtype, guard)
    validate_optimizer(c, stepper.opt, 0)
    if digests(model, stepper.opt) != before:
        raise ArithmeticError("preflight changed the initialized model or optimizer")
    guard()
    return result
