"""Release-only readout of recurrent states and their actual language-loss cotangents."""

from time import monotonic
import math

import mlx.core as mx

from .batch import Batch
from .objectives import event_work


def observe(records, anchor, x, h, code, message):
    """Transparent identity in both directions. Retain values only for a single small probe."""
    row = dict(anchor=anchor, source=x, output=h, conditioning=code[:, None, :], message=message)
    records.append(row)

    @mx.custom_function
    def tap(value):
        return value

    @tap.vjp
    def backward(primal, cotangent, output):
        row["upstream"] = cotangent
        return cotangent

    return tap(h)


def _summary(mask, trace, token_loss, mode):
    count = mx.sum(mask).item()
    if count <= 0:
        raise ValueError("empty activation stratum")

    def mean(per_token):
        return mx.sum(mx.where(mask, per_token, 0.0)) / count

    def power(value):
        return mx.mean(mx.square(value.astype(mx.float32)), axis=-1)

    def rms(value):
        return mx.sqrt(mean(power(value)))

    rows = []
    prior = None
    for i, record in enumerate(trace):
        anchor = record["anchor"].astype(mx.float32)
        state = record["output"].astype(mx.float32)
        scale = mx.maximum(rms(anchor), 1e-12)
        # A removed message can eliminate the earlier invocation from the
        # reverse graph. The writer is outside this token-only measurement.
        if "upstream" not in record:
            if mode != "zero" or i + 1 == len(trace):
                raise ArithmeticError("missing recurrent cotangent")
            grad = mx.array(0.0)
        else:
            grad = rms(record["upstream"])
        inputs = record["source"].astype(mx.float32)
        msg = rms(record["message"]) if i else mx.array(0.0)
        metrics = dict(
            anchor=scale,
            hidden=rms(state),
            message=msg,
            message_to_anchor=msg / scale,
            step_and_clock=rms(record["conditioning"]),
            displacement=rms(state - inputs),
            output_to_anchor=rms(state - anchor) / scale,
            gradient=grad,
        )
        if prior is not None:
            metrics["pass_change"] = rms(state - prior) / mx.maximum(rms(prior), 1e-12)
            metrics["cosine"] = mean(
                mx.mean(state * prior, axis=-1)
                / mx.maximum(mx.sqrt(power(state) * power(prior)), 1e-12)
            )
        rows.append(metrics)
        prior = state
    losses = mean(token_loss)
    mx.eval(losses, rows)
    output = [{k: v.item() for k, v in r.items()} for r in rows]
    if not math.isfinite(losses.item()) or not all(
        math.isfinite(v) for r in output for v in r.values()
    ):
        raise ArithmeticError("nonfinite recurrent probe")
    return dict(labels=count, mean_nll=losses.item(), passes=output)


def probe(model, cases, depth, dtype, *, message="native", guard=None):
    """Differentiate next-token CE. No field or selector loss, parameter or optimizer write."""
    start = monotonic()
    text, selected, identity = cases
    batch = Batch(depth, selected, {})
    x, y, mask, roles, positions, decision, payload, _, clock, _, _ = event_work(
        batch, len(selected)
    ).batches[0]

    def run(tokens, labels, clock, regions, **kwargs):
        if guard:
            guard()
        trace = []
        active = sum(r.astype(mx.int32) for r in regions.values())
        if mx.max(active).item() != 1:
            raise ValueError("overlapping probe regions")

        def loss(reading):
            state = model.forward(
                tokens,
                depth,
                dtype=dtype,
                clock=reading,
                trace=trace,
                message_mode=message,
                **kwargs,
            )
            values = mx.fast.cross_entropy(model.logits(state.hidden), labels).astype(mx.float32)
            return mx.sum(mx.where(active > 0, values, 0.0)) / mx.sum(active), values

        # Clock input differentiates through every invocation without allocating
        # parameter gradients. Only the intermediate cotangents are reported.
        (_, nll), grad = mx.value_and_grad(loss)(clock)
        if len(trace) != depth or not mx.all(mx.isfinite(grad)).item():
            raise ArithmeticError("bad clock gradient or invocation count")
        return {name: _summary(r, trace, nll, message) for name, r in regions.items()}

    n = min(len(text) - 1, 128)
    if n <= 0:
        raise ValueError("missing language probe targets")
    result = run(
        mx.array([text[:n]]),
        mx.array([text[1 : n + 1]]),
        mx.zeros((1, clock.shape[-1])),
        {"text": mx.ones((1, n), mx.bool_)},
    )
    route = mx.arange(y.shape[1])[None, :] == decision[:, None]
    regions = {
        "routing": mask & route,
        "return": mask & (roles >= 0),
        "direct_tail": mask & ~route & (roles < 0),
    }
    result.update(run(x, y, clock, regions, positions=positions, returns=payload))
    gate = mx.abs(mx.tanh(model.message))
    return dict(
        inputs=identity,
        gate_mean=mx.mean(gate).item(),
        closed=mx.mean((gate < 0.001).astype(mx.float32)).item(),
        saturated=mx.mean((gate > 0.99).astype(mx.float32)).item(),
        regions=result,
        seconds=monotonic() - start,
    )


def rehearsal(model, corpus, engine, review, dtype, guard):
    from .state import rehearsal_cases

    return probe(
        model,
        rehearsal_cases(model.config, corpus, engine),
        review.depth,
        dtype,
        message=review.message,
        guard=guard,
    )
