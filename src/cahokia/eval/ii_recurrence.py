"""Read-only diagnostics for the II checkpoint review. No changes to the active forward."""

import math
from statistics import mean

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from cahokia.compute.integers import strict_literals
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import batch, event
from cahokia.data.tokenizer import encode_text
from cahokia.model import EPSILON
from cahokia.model.ii import rms
from cahokia.training.ii import fields, objective, predicted_returns


def magnitude(x):
    return mx.sqrt(mx.mean(x.astype(mx.float32)**2))


def scalar_values(fields):
    mx.eval(list(fields.values()))
    values = {k: v.item() for k, v in fields.items()}
    if not all(math.isfinite(x) for x in values.values()):
        raise ArithmeticError("nonfinite checkpoint diagnostic")
    return values


def profile_passes(model, tokenizer, engine, case, depth):
    """Trace actual block calls on one unpadded event through its supplied marker."""
    ids = user_prompt_ids(tokenizer, case.text)
    tokens = mx.array([ids + [6]])
    output = engine.run(case.program, strict_literals(case.text))
    if output.status != "ok" or str(output.value) != case.answer:
        raise ValueError("invalid diagnostic program")
    clock = mx.array([case.clock.features()])
    returns = mx.array([output.features()])
    cache = model.new_cache(depth, capacity=tokens.shape[1])
    states = model.hidden(tokens, depth, positions=mx.array([len(ids)]), clock=clock, returns=returns, cache=cache)
    anchor = model.input_embeddings(tokens).astype(mx.bfloat16)
    tags = mx.zeros(tokens.shape, mx.int32)
    reset = tags.astype(mx.bool_)
    for block in model.blocks[:5]:
        anchor = block(anchor, tags, reset, None, 0, False)[0]
    contribution = model.reader(returns).astype(anchor.dtype)[:, None]
    result = mx.where((tokens == 6)[..., None], contribution, 0)
    metrics = {"anchor_rms": magnitude(anchor), "result_rms": magnitude(contribution),
               "result_to_marker_anchor": magnitude(contribution)/magnitude(anchor[:, -1])}
    # The affine clock has no bias. Report the external and deterministic pass terms separately.
    external = model.clock(mx.concatenate((mx.zeros((1, 3)), clock), axis=1))
    metrics["external_clock_rms"] = magnitude(external)
    outputs, encodings = [], []
    prior = None
    for j in range(depth):
        def put(name, value):
            metrics[f"pass_{j+1}_{name}"] = value

        step = mx.array([[math.log1p(j), math.sin(j), math.cos(j)]])
        encoding = model.clock(mx.concatenate((step, clock), axis=1)).astype(anchor.dtype)[:, None]
        encodings.append(encoding)
        x = anchor + encoding
        put("clock_rms", magnitude(encoding))
        if prior is not None:
            message = mx.tanh(model.message).astype(x.dtype) * rms(prior-anchor)
            put("message_rms", magnitude(message))
            put("message_to_anchor", magnitude(message)/magnitude(anchor))
            x = x + message
            put("result_to_residual", magnitude(contribution)/magnitude(x[:, -1]))
            x = x + result
        delta = model.blocks[5]
        z = rms(x)[..., delta._gate_start:delta._gate_start+64].astype(mx.float32)
        bias = -mx.log(mx.exp(math.log(2)/mx.array([16., 64., 256.]*4)) - 1)
        alpha = z[..., :32] @ delta.gate[0] + bias
        beta = mx.sigmoid(z[..., 32:] @ delta.gate[1])
        negative_log = mx.logaddexp(0., -alpha)
        for name, tensor in (("retention", mx.exp(-negative_log)), ("write", beta),
                             ("half_life", math.log(2) / mx.maximum(negative_log, 1e-12))):
            ordered = mx.sort(tensor.reshape(-1))
            for p in (5, 50, 95):
                put(f"{name}_p{p}", ordered[(ordered.size-1)*p//100])
        put("retention_floor_count", mx.sum(negative_log < 1e-12))
        h, memory = delta(x, tags, reset, None, 0, False)
        put("delta_norm", mx.linalg.norm(memory))
        put("cache_state_error", mx.max(mx.abs(memory-cache.slots[5+2*j])))
        h = model.blocks[6](h, tags, reset, None, 0, False)[0]
        put("hidden_rms", magnitude(h))
        put("anchor_displacement", magnitude(h-anchor))
        if prior is not None:
            a, b = prior.astype(mx.float32), h.astype(mx.float32)
            put("displacement", magnitude(b-a))
            put("cosine", mx.mean(a*b)/(magnitude(a)*magnitude(b)))
            put("norm_ratio", magnitude(b)/magnitude(a))
        prior = h
        outputs.append(h)

    def suffix(h):
        if depth == 1:
            h = h + result
        for block in model.blocks[7:]:
            h = block(h, tags, reset, None, 0, False)[0]
        return mx.fast.rms_norm(h, model.final_norm.astype(h.dtype), EPSILON)

    if depth == 1:
        metrics["pass_1_result_to_residual"] = magnitude(contribution)/magnitude(h[:, -1])
    final = suffix(h)
    if not mx.array_equal(final, states).item():
        raise ArithmeticError("instrumented pass differs from production")
    if any(metrics[f"pass_{i+1}_cache_state_error"].item() != 0 for i in range(depth)):
        raise ArithmeticError("delta state differs from production")

    # Differentiate the next answer-token loss through each message. The
    # supplied execution is fixed. This measures activation sensitivity, not
    # independent parameter gradients for a tied block.
    label = mx.array([encode_text(tokenizer, case.answer)[0]])

    def answer_loss(last):
        return mx.sum(mx.fast.cross_entropy(model.logits(suffix(last)[:, -1]), label))

    sensitivity = mx.grad(answer_loss)(outputs[-1])
    for j in reversed(range(depth)):
        metrics[f"pass_{j+1}_answer_gradient_rms"] = magnitude(sensitivity)
        if j:
            def projected_loss(previous, incoming=sensitivity, step=encodings[j]):
                message = mx.tanh(model.message).astype(anchor.dtype) * rms(previous-anchor)
                x = anchor + step + message + result
                for layer in model.blocks[5:7]:
                    x = layer(x, tags, reset, None, 0, False)[0]
                return mx.sum(x.astype(mx.float32) * incoming.astype(mx.float32))

            sensitivity = mx.grad(projected_loss)(outputs[j-1])
    return scalar_values(metrics)


def _event_terms(model, depth, tokens, targets, mask, clock, marker, returns, labels, counts):
    """Independent reconstruction using fused CE for the three instruction heads."""
    states, scores = model.forward(tokens, depth, clock=clock, positions=marker, returns=returns)
    nll = mx.fast.cross_entropy(model.logits(states), targets)
    terms = {}
    for name, selected in (("assistant", mask), ("marker", mask & (targets == 6)),
                           ("nonmarker", mask & (targets != 6))):
        terms[name+"_targets"] = mx.sum(selected)
        terms[name+"_sum"] = mx.sum(mx.where(selected, nll, 0.))
    for i, part in enumerate(fields(scores, counts)):
        name = ("opcode", "lhs", "rhs")[i]
        label = labels[..., i]
        loss = mx.fast.cross_entropy(part, mx.maximum(label, 0))
        terms[name+"_targets"] = mx.sum(label >= 0)
        terms[name+"_sum"] = mx.sum(mx.where(label >= 0, loss, 0.))
    heads = ("opcode", "lhs", "rhs")
    terms["fields_nll"] = sum(terms[k+"_sum"] for k in heads) / sum(terms[k+"_targets"] for k in heads)
    for name in ("assistant", "marker", "nonmarker", *heads):
        terms[name+"_nll"] = terms[name+"_sum"] / terms[name+"_targets"]
    return terms["assistant_nll"] + terms["fields_nll"], terms


def event_losses(model, depth, inputs):
    """Compare like execution paths. MLX can select a different BF16 forward during autodiff."""
    production = objective(model, depth)

    def measured(*args):
        return _event_terms(model, depth, *args)

    inference, _ = measured(*inputs)
    plain = production(*inputs)
    (reconstructed, terms), _ = nn.value_and_grad(model, measured)(*inputs)
    total, gradients = nn.value_and_grad(model, production)(*inputs)
    values = scalar_values(dict(terms, differentiated_nll=total, forward_nll=plain,
                                forward_error=mx.abs(inference-plain), differentiated_error=mx.abs(reconstructed-total)))
    if max(values["forward_error"], values["differentiated_error"]) > 1e-4:
        raise ArithmeticError("event objective decomposition changed within an execution path")
    groups = {}
    for key, leaf in tree_flatten(gradients):
        category = "shared" if key.startswith(("blocks.5.", "blocks.6.")) else key.split(".")[0]
        groups[category] = groups.get(category, 0.) + mx.sum(leaf.astype(mx.float32)**2)
    values["gradient_l2"] = scalar_values({k: mx.sqrt(v) for k, v in groups.items()})
    return values


def binding_retention(model, tokenizer, depth, check):
    """Paired log odds for replacing one of two bindings. Both candidates share the same length."""
    output = []
    names = ("strand", "stand", "grain", "train", "trail", "trial", "fleet", "feet")
    answers = [encode_text(tokenizer, a) for a in ("3", "7")]
    if any(len(a) != 1 for a in answers):
        raise ValueError("single-token binding candidates required")
    for delay in (0, 8, 32, 96):
        margins, distances = [], []
        for i, name in enumerate(names):
            distractor = names[i ^ 1]
            filler = "".join(f" Set {distractor} to {j % 2 + 4}." for j in range(delay))
            pair = []
            for old, new in ((7, 3), (3, 7)):
                prefix = f"Set {name} to {old}. Replace {name} with {new}."
                ids = user_prompt_ids(tokenizer, prefix + filler + f" Read {name}.")
                if len(ids) > model.config.context_limit:
                    raise ValueError("binding probe exceeds context")
                distances.append(len(ids) - len(encode_text(tokenizer, prefix)))
                logits = model(mx.array([ids]), depth, last_only=True)[0, -1].astype(mx.float32)
                pair.append((logits[answers[0][0]]-logits[answers[1][0]]).item())
            margins.append((pair[0], -pair[1]))
            check()
        output.append(dict(distractors=delay, pairs=len(margins), mean_token_gap=mean(distances),
                           both_preferred=sum(a > 0 and b > 0 for a, b in margins),
                           mean_new_over_old=mean((a+b)/2 for a, b in margins), margins=margins))
    return output


def recurrence(model, tokenizer, engine, depth, check):
    events = [event("development", i) for i in range(16)]
    canonical = batch(tokenizer, engine, events)
    predicted = predicted_returns(model, depth, canonical, events, engine)
    result = {"depth": depth, "cases": len(events), "passes": []}
    for name, inputs in (("canonical", canonical), ("predicted", predicted)):
        result[name] = event_losses(model, depth, inputs)
        check()
    for case in events:
        if case.program:
            result["passes"].append(profile_passes(model, tokenizer, engine, case, depth))
            check()
    result["bindings"] = binding_retention(model, tokenizer, depth, check)
    return result
