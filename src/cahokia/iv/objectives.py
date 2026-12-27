"""Assistant likelihood and structural supervision. Normalize at the full optimizer boundary."""

import mlx.core as mx

from cahokia.data.tokenizer import CONTROLS
from cahokia.iii.config import TURN

from .assignment import grounded_terms
from .batch import TERMS, WEIGHTS
from .decoder import decode, fields, matches, nll
from .memory import MASK

METRICS = (
    "true_call",
    "false_call",
    "route_saturated",
    "action_correct",
    "operation_correct",
    "first_correct",
    "last_write_correct",
    "token_correct",
    "mean_call_sum",
)
COEFFICIENTS = (*WEIGHTS, 0.1, 0.1, 0.05)


def conditional(logits):
    # The route supplies the complete mass of the first call. Only an ordinary token
    # or turn boundary is legal in the conditional text distribution.
    k = mx.arange(logits.shape[-1])
    return mx.where((k >= len(CONTROLS)) | (k == TURN), logits.astype(mx.float32), MASK)


def total(values, valid):
    return mx.sum(mx.where(valid, values.astype(mx.float32), 0.0))


def binary(raw, labels):
    return total(mx.logaddexp(0.0, raw) - raw * mx.maximum(0, labels), labels >= 0)


def ce(raw, labels):
    return total(mx.fast.cross_entropy(raw.astype(mx.float32), mx.maximum(0, labels)), labels >= 0)


def components(aux, memory, batch):
    scores = mx.where(memory["live"][:, :32, None], aux["roles"][:, :, 2:], MASK).swapaxes(1, 2)
    ln = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
    roles = batch["role"]
    pos = mx.maximum(roles, 0)

    def fetch(indices):
        return mx.take_along_axis(ln, indices[:, :, None], -1)[:, :, 0]

    probability = mx.sum(mx.where(roles >= 0, fetch(pos), 0), axis=-1)
    op = batch["tape"][:, 0, 0]
    comm = (
        ((op == 2) | (op == 4) | (op == 6) | (op == 7))
        & (roles[:, 1] != roles[:, 2])
        & mx.all(roles[:, 1:] >= 0, axis=-1)
    )
    reversed_roles = mx.stack([pos[:, 0], pos[:, 2], pos[:, 1]], axis=-1)
    swapped = mx.sum(mx.where(roles >= 0, fetch(reversed_roles), 0), axis=-1)
    return -mx.where(comm, mx.logaddexp(probability, swapped), probability)


def prefix_data(model, batch, depth):
    """Roll out from the prompt and actual marker. Keep indices discrete and detached."""
    event = model.event(batch["x"], depth, prompt=batch["prompt"])
    out = decode(model, event["memory"], event["writer"], incremental=True, compact=True)
    actions = mx.stop_gradient(out["actions"])
    live = mx.stop_gradient(out["live"])
    agree = matches(actions, batch["tape"])
    good = mx.concatenate(
        [
            mx.ones((actions.shape[0], 1), mx.bool_),
            mx.cumprod(agree.astype(mx.int32), axis=1)[:, :-1] == 1,
        ],
        1,
    )
    required = batch["writes"][:, 0, None]
    action_mask = good & live & batch["writes"]
    halt_mask = good & live & (batch["halt"] >= 0)
    prefix_mask = live & required & (mx.arange(8)[None, :] > 0)
    labels = mx.where(prefix_mask, good.astype(mx.int32), -1)
    return dict(prefix=actions, extra_action=action_mask, extra_halt=halt_mask, compat=labels)


def prefix_terms(model, event, batch):
    if "prefix" not in batch:
        return [mx.array(0.0)] * 3
    extra = decode(model, event["memory"], event["writer"], forced=batch["prefix"])
    return [
        total(nll(extra["logits"], batch["tape"]), batch["extra_action"]),
        binary(extra["halt"], mx.where(batch["extra_halt"], batch["halt"], -1)),
        binary(extra["compatible"], batch["compat"]),
    ]


def structured(model, batch, depth, denom, *, instruction=False, recompute=False):
    """No generative hidden state consumes a label. Only the causal action input is shifted."""
    observe = not instruction and "anchors" in batch
    extra_stats = []
    out = model.event(
        batch["x"],
        depth,
        prompt=batch["prompt"],
        returns=None if instruction else batch["payload"],
        recompute=recompute,
        observe=observe,
    )
    memory = out["memory"]
    route = memory["route"]
    y = batch["answer"]
    at = (mx.arange(y.shape[0])[:, None], batch["positions"])
    scores = conditional(model.logits(out["hidden"][at]))
    likelihood = ce(scores, y)
    answer = mx.argmax(scores, -1)
    gate = binary(route, batch["route"])
    zero = mx.array(0.0)
    if instruction:
        terms = [gate, likelihood] + [zero] * 12
        diagnostics = [zero] * 4
    else:
        target = batch["tape"]
        write = batch["writes"]
        teacher = decode(model, memory, out["writer"], forced=target)
        action = total(nll(teacher["logits"], target), write)
        halt = binary(teacher["halt"], batch["halt"])
        place = ce(out["places"][at], batch["place"])
        history = out["history"]
        early = history[0]
        same = binary(early["same"], batch["same"])
        previous = ce(early["previous"], batch["previous"])
        order = ce(early["order"], batch["order"])
        version = binary(early["roles"][:, :, :2], batch["version"])
        losses_by_pass = [components(aux, memory, batch) for aux in history]
        role = mx.sum(sum(losses_by_pass) / len(losses_by_pass))
        improve = (
            total(
                mx.maximum(losses_by_pass[-1] - mx.stop_gradient(losses_by_pass[0]), 0),
                batch["improve"],
            )
            if len(losses_by_pass) > 1
            else zero
        )
        terms = [
            gate,
            likelihood,
            action,
            halt,
            place,
            same,
            previous,
            version,
            role,
            order,
            improve,
            *prefix_terms(model, out, batch),
        ]
        best = fields(mx.argmax(teacher["logits"], -1).astype(mx.int32))
        correct = matches(best, target)
        diagnostics = [
            total(correct, write),
            total(best[..., 0] == target[..., 0], write),
            total(correct[:, 0], write[:, 0]),
            total(correct[:, 7], write[:, 7]),
        ]
    losses = mx.stack(terms)
    optimized = losses
    if observe:
        adjusted, extra_stats, successes = grounded_terms(
            history,
            batch,
            same,
            sum(losses_by_pass) / len(history),
            teacher["logits"][:, 0],
            best[:, 0],
            correct[:, 0],
            answer,
            memory["slots"],
        )
        optimized = mx.stack([*terms[:5], *adjusted, *terms[9:]])
    probability = mx.sigmoid(route)
    observed = batch["route"] >= 0
    stats = mx.stack(
        [
            total(route >= 0, batch["route"] == 1),
            total(route >= 0, batch["route"] == 0),
            total(mx.abs(route) > 6, observed),
            *diagnostics,
            total(answer == y, y >= 0),
            total(probability, observed),
            *extra_stats,
        ]
    )
    # Supervised tuning uses the conditional answer likelihood and modest no-call pressure.
    weights = mx.array([0.1, 1.0] + [0.0] * 12 if instruction else COEFFICIENTS)
    if len(terms) != len(TERMS) + 3:
        raise ValueError("event statistics")
    measurements = [losses, stats]
    if observe:
        measurements.append(successes)
    return mx.sum(weights * optimized / denom), mx.concatenate(measurements)


def natural(model, batch, depth, denom, *, recompute=False):
    # The longest window reuses a previous context for conditioning only.
    # Each unique natural target is still scored exactly once.
    h = model.forward(batch["x"], depth, recompute=recompute).hidden
    logits = model.logits(h[:, -batch["y"].shape[1] :])
    losses = mx.fast.cross_entropy(logits, batch["y"])
    loss = mx.sum(losses.astype(mx.float32))
    return loss / denom[0], loss[None]
