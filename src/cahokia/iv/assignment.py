"""Use existing attention and action scores as learning signals, strictly after forward."""

import mlx.core as mx

from .decoder import nll


MEASURES = (
    "predecessor_correct",
    "false_link",
    "original_revised",
    "current_revised",
    "both_revised",
    "both_unchanged",
    "anchor_correct",
    "lookup_correct",
    "first_op",
    "ordered_pair",
    "ordered_op_pair",
    "unavailable_exact",
    "invalid_exact",
    "ok_exact",
    "balanced_previous",
    "balanced_version",
    "grounded_same",
    "grounded_role",
    "pair_bce_sum",
    "pair_probability_sum",
    "positive_probability_sum",
    "positive_pairs",
    "slot_cosine_sum",
    "anchor_saturated",
    "lookup_nonliteral",
)


def masked(x, valid):
    return mx.sum(mx.where(valid, x.astype(mx.float32), 0))


def identification(early, batch, binary):
    """Mean cross entropy to the owner's tokens at the first prompt attention layer."""
    raw = early["mapping"]
    start = batch["anchors"][..., 0]
    stop = batch["anchors"][..., 1]
    k = mx.arange(raw.shape[-1])
    target = (k >= start[..., None]) & (k < stop[..., None])
    centered = raw - mx.logsumexp(raw, axis=-1, keepdims=True)
    spans = -mx.sum(mx.where(target, centered, 0), axis=-1) / mx.maximum(1, stop - start)
    top = mx.argmax(raw, axis=-1).astype(mx.int32)
    hits = mx.sum(((start <= top) & (top < stop)).astype(mx.float32))
    # Scaling uses the whole 16-example update, even for a micro with zero names.
    scale = batch["name_scale"]
    name = mx.sum(spans * scale[:, None])
    return mx.where(scale[0] > 0, (binary + name) * 0.5, binary), hits


def selection(batch, read, logits, roles):
    """Regularize the actual decision read and first write against an eligible rival."""
    direct = batch["role"][:, 0]
    rival = batch["rival"]
    column = mx.arange(read.shape[0])
    lookup = read[column, mx.maximum(0, direct)]
    other = read[column, mx.maximum(0, rival[:, 0])]
    pointer = mx.logsumexp(read, -1) - lookup
    # The same marginalization as the writer loss excludes equivalent swaps.
    right = nll(logits, batch["tape"][:, 0])
    wrong = nll(logits, rival)
    margin = mx.where(direct >= 0, lookup - other, wrong - right)
    contrast = mx.logaddexp(0.0, -margin)
    # Preserve each request's original number of role labels and the global coefficient.
    size = mx.sum((batch["role"] >= 0).astype(mx.float32), axis=-1)
    adjusted = mx.where(direct >= 0, (roles + pointer) * 0.5, roles)
    adjusted = mx.where(batch["contrast"] > 0, (adjusted + size * contrast) * 0.5, adjusted)
    return mx.sum(adjusted), mx.argmax(read, -1).astype(mx.int32) == direct


def grounded_terms(history, batch, unweighted, roles, logits, best, correct, answer, slots):
    prev = batch["previous"]
    usable = prev >= 0
    revised = usable & mx.any(batch["version"] == 0, axis=-1)
    linked = usable & (prev != 32)
    prior = version = 0
    for aux in history:
        penalty = mx.fast.cross_entropy(aux["previous"].astype(mx.float32), mx.maximum(0, prev))
        raw = aux["roles"][:, :, :2]
        bits = mx.logaddexp(0.0, raw) - raw * mx.maximum(batch["version"], 0)
        prior = prior + mx.sum(penalty * batch["prior_weight"]) / len(history)
        version = version + mx.sum(bits * batch["version_weight"][..., None]) / len(history)
    same, anchor = identification(history[0], batch, unweighted)
    role, lookup = selection(batch, history[-1]["lookup"], logits, roles)
    # Report the actual commitment pass and preserve first-pass raw losses separately.
    pred = mx.argmax(history[-1]["previous"], -1)
    flags = (history[-1]["roles"][:, :, :2] >= 0).astype(mx.int32) == batch["version"]
    both = mx.all(flags, axis=-1)
    target = batch["tape"][:, 0]
    written = batch["writes"][:, 0]
    op = best[:, 0] == target[:, 0]
    ordered = (target[:, 0] == 3) | (target[:, 0] == 5)
    pair = mx.all(best[:, 1:] == target[:, 1:], axis=-1)
    complete = mx.all((batch["answer"] < 0) | (batch["answer"] == answer), axis=-1)
    fail = batch["failure"]
    ok = batch["place"][:, 0] >= 0
    probability = mx.sigmoid(history[0]["same"])
    occurrence = mx.stop_gradient(slots[:, :32])
    unit = occurrence * mx.rsqrt(mx.maximum(1e-12, mx.sum(occurrence**2, -1, keepdims=True)))
    affinity = unit @ unit.swapaxes(1, 2)
    attention = mx.softmax(history[0]["mapping"], axis=-1)
    stats = [
        masked(pred == prev, linked),
        masked(pred != 32, prev == 32),
        masked(flags[..., 0], revised),
        masked(flags[..., 1], revised),
        masked(both, revised),
        masked(both, usable & ~revised),
        anchor,
        masked(lookup, batch["role"][:, 0] >= 0),
        masked(op, written),
        masked(pair, ordered),
        masked(op & pair, ordered),
        masked(complete, fail == 1),
        masked(complete, fail == 2),
        masked(complete, ok),
        prior,
        version,
        same,
        role,
        unweighted,
        masked(probability, batch["same"] >= 0),
        masked(probability, batch["same"] == 1),
        mx.sum((batch["same"] == 1).astype(mx.float32)),
        masked(affinity, batch["same"] >= 0),
        masked(mx.max(attention, -1) > 0.9999, batch["anchors"][..., 0] >= 0),
        masked(mx.argmax(history[-1]["lookup"], -1) >= 32, batch["role"][:, 0] >= 0),
    ]
    if len(stats) != len(MEASURES):
        raise ValueError("wrong number of grounding signals")
    # The CPU groups the sixteen one-bit outcomes only after all micros have finished.
    successes = mx.where(written, correct, lookup).astype(mx.float32)
    return (same, prior, version, role), stats, successes
