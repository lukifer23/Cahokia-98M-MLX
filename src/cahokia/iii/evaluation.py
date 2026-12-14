"""Executable matched, supplied and autonomous review with an unrestricted decoder."""

import math
from time import monotonic

import mlx.core as mx

from cahokia.compute.decimal import DecimalEngine

from .batch import verify_event
from .inference import intervention, likelihoods
from .protocol import TOKENS, envelope, metadata, panel
from .scoring import grade
from .tokenizer import answer_ids


def language(
    model, corpus, depth, *, dtype=mx.bfloat16, message="native", guard=None, per_domain=None
):
    """Count every held-out text target once, using a half-window of overlap when needed."""
    width = model.config.training.context
    measured = []
    groups = {}
    for domain, group, document, size, ids in corpus.documents():
        if per_domain is not None and groups.get(domain, 0) >= per_domain:
            continue
        elapsed = monotonic()
        counted = 0
        losses = []
        while counted < len(ids) - 1:
            if guard is not None:
                guard()
            end = min(len(ids) - 1, counted + (width if not counted else width // 2))
            left = max(0, end - width)
            x = mx.array([ids[left:end]])
            y = mx.array([ids[counted + 1 : end + 1]])
            hidden = model.forward(x, depth, dtype=dtype, message_mode=message).hidden
            logits = model.logits(hidden[:, counted - left :])
            loss = mx.sum(mx.fast.cross_entropy(logits, y).astype(mx.float32)).item()
            if not math.isfinite(loss) or loss < 0:
                raise ArithmeticError("nonfinite validation loss")
            losses.append(loss)
            counted = end
        groups[domain] = groups.get(domain, 0) + 1
        measured.append(
            dict(
                domain=domain,
                group=group,
                document=document,
                bytes=size,
                labels=counted,
                nll=math.fsum(losses),
                seconds=monotonic() - elapsed,
            )
        )
    if not measured or "python" not in groups:
        raise ValueError("missing independent Python or language review stream")
    return measured


def evaluate_root(model, tokenizer, engine, review, plan, *, dtype=mx.bfloat16, guard=None):
    info = metadata(plan)
    rows = []
    for j, condition, other in plan.requests:
        event = plan.events[j]
        alternative = plan.events[other] if other is not None else None
        response = intervention(
            model,
            tokenizer,
            engine,
            event,
            condition,
            depth=review.depth,
            limit=TOKENS,
            dtype=dtype,
            other=alternative,
            message=review.message,
            guard=guard,
        )
        rows.append(
            grade(event, response, engine, expected=alternative.answer if alternative else None)
        )
    info.update(rows=rows)
    if plan.family in ("register", "edit", "fork"):
        targets = {e.member: e.answer for e in plan.events}
        info["changed_target"] = targets["base"] != targets["edit"]
    if plan.family == "echo":
        if guard:
            guard()
        j = plan.requests[0][0]
        a, b = plan.events[j], plan.events[j ^ 1]
        x, y = verify_event(engine, a), verify_event(engine, b)
        aa, ab, ba, bb = likelihoods(
            model,
            tokenizer,
            [a, b, a, b],
            [x, x, y, y],
            review.depth,
            dtype,
            message=review.message,
        )
        # Difference in pair preference with only the numerical value changed.
        mx_a = ab["sequence_nll"] - aa["sequence_nll"]
        mx_b = ba["sequence_nll"] - bb["sequence_nll"]
        # III encodes each decimal digit and the optional minus as one token.
        first, second = answer_ids(tokenizer, a.answer), answer_ids(tokenizer, b.answer)
        decision = next(i for i, (ca, cb) in enumerate(zip(first, second)) if ca != cb)
        info["contrast"] = dict(
            decision=decision,
            discrimination=(mx_a + mx_b) / 2,
            genuine_margin=mx_a,
            swapped_margin=mx_b,
            genuine=aa,
            foil=ab,
            substituted=bb,
            original=ba,
        )
    return info


def evaluate(model, corpus, review, binding, *, dtype=mx.bfloat16, guard=None, progress=None):
    engine = DecimalEngine()
    if review.split == "protected":
        from .custody import Release

        if type(corpus) is not Release or guard is None:
            raise PermissionError("unreleased final set")
        protocol = corpus.plans(model.config, engine, review, guard)
    else:
        protocol = panel(model.config, corpus.tokenizer, engine, review)
    documents = language(
        model,
        corpus,
        review.depth,
        dtype=dtype,
        message=review.message,
        guard=guard,
        per_domain=review.language_limit,
    )
    rows = []
    for plan in protocol:
        rows.append(
            evaluate_root(model, corpus.tokenizer, engine, review, plan, dtype=dtype, guard=guard)
        )
        if progress:
            progress(len(rows), len(protocol))
    trace = None
    if review.rehearsal:
        from .dynamics import rehearsal

        trace = rehearsal(model, corpus, engine, review, dtype, guard)
    return envelope(binding, review, rows, documents, rehearsal=trace)
