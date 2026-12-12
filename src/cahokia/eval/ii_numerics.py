"""Numerical checks on the sole restored II model. No optimizer mutation or data cursor changes."""

import time

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from cahokia.compute.integers import strict_literals
from cahokia.config import execution_order
from cahokia.data.chat import user_prompt_ids
from cahokia.data.context import ii_windows
from cahokia.data.events import event
from cahokia.data.stream import open_tokens
from cahokia.training import read_batch
from cahokia.training.long_document import document_hidden, document_objective


def relative(reference, other):
    x, y = reference.astype(mx.float32), other.astype(mx.float32)
    return (mx.linalg.norm(x-y) / mx.linalg.norm(x)).item()


def compare_backward(model, x, y, depth, check):
    """Two complete 1,024 tiles plus an irregular tail. Compare every trainable leaf."""
    hidden = relative(model.hidden(x, depth), document_hidden(model, x, depth))
    if not hidden < .02:
        raise ArithmeticError(f"document forward discrepancy {hidden}")
    check()

    def packed(tokens, targets):
        return mx.mean(mx.fast.cross_entropy(model(tokens, depth), targets))

    def measure(loss):
        nll, grads = nn.value_and_grad(model, loss)(x, y)
        mx.eval(nll, grads)
        check()
        return nll.item(), dict(tree_flatten(grads))

    a, baseline = measure(packed)
    b, tiled = measure(document_objective(model, depth))
    if baseline.keys() != tiled.keys() or baseline.keys() != model.parameter_inventory().keys():
        raise ValueError("document path gradient schema mismatch")
    errors, norms, dot, other = [], [], [], []
    for k, ref in baseline.items():
        r, t = ref.astype(mx.float32), tiled[k].astype(mx.float32)
        errors.append(mx.sum((r-t)**2))
        norms.append(mx.sum(r*r))
        other.append(mx.sum(t*t))
        dot.append(mx.sum(t*r))
    e, n, m, d = [mx.sum(mx.stack(v)) for v in (errors, norms, other, dot)]
    grad, cosine = mx.sqrt(e/n).item(), (d/mx.sqrt(n*m)).item()
    if not (grad < .05 and cosine > .998 and abs(a-b) < .01):
        raise ArithmeticError(f"inspect document gradients {grad}, {cosine}, losses {a}, {b}")
    return dict(hidden_relative=hidden, packed_nll=a, tiled_nll=b, gradient_relative=grad,
                gradient_cosine=cosine, leaves=len(baseline))


def compare_cache(model, x, depth, tokenizer, engine):
    """Place the supplied execution after window wrap and a reset. Compare every tail position."""
    case = event("development", 2)
    output = engine.run(case.program, strict_literals(case.text))
    if output.status != "ok" or str(output.value) != case.answer:
        raise ArithmeticError("unexpected probe return")
    clock = mx.array([case.clock.features()])
    ids = user_prompt_ids(tokenizer, case.text)
    prefix = mx.concatenate((x[:, :131], mx.array([[0]]), x[:, 133:393], mx.array([ids])), axis=1)
    pos = prefix.shape[1]
    tokens = mx.concatenate((prefix, mx.array([[6]]), x[:, 393:398]), axis=1)
    features = mx.array([output.features()])
    h, scores = model.forward(tokens, depth, positions=mx.array([pos]), returns=features, clock=clock)
    changed = mx.concatenate((mx.full((1, 131), 17, mx.int32), tokens[:, 131:]), axis=1)
    alt, alternative = model.forward(changed, depth, positions=mx.array([pos]), returns=features, clock=clock)
    if not (mx.array_equal(h[:, 131:], alt[:, 131:]).item() and mx.array_equal(scores, alternative).item()):
        raise ArithmeticError("packed reset leakage")
    cache = model.new_cache(depth, capacity=tokens.shape[1])
    start = time.monotonic()
    first = model.hidden(prefix[:, :255], depth, clock=clock, cache=cache)
    mx.eval(first)
    elapsed = time.monotonic()-start
    pieces = [first]
    start = time.monotonic()
    for i in range(255, tokens.shape[1]):
        args = {"positions": mx.array([0]), "returns": features} if i == pos else {}
        state, writer = model.forward(tokens[:, i:i+1], depth, clock=clock, cache=cache, **args)
        if i == pos:
            observed = writer
        mx.eval(state)
        pieces.append(state)
    seconds = time.monotonic()-start
    tail = mx.concatenate(pieces[1:], axis=1)
    errors = [relative(h[:, 255:], tail), relative(scores, observed), relative(h[:, pos], tail[:, pos-255])]
    if not all(error < .05 for error in errors):
        raise ArithmeticError(f"cache discrepancy {errors}")
    for slot, index in enumerate(execution_order(depth)):
        kind = model.config.layout[index]
        if kind in ("G", "S"):
            k, v, tags = cache.slots[slot]
            expected = 256 if kind == "S" else tokens.shape[1]
            if (k.shape[2], v.shape[2], tags.shape[1]) != (expected,)*3:
                raise ValueError("unexpected attention cache extent")
    return dict(tail_relative=errors[0], writer_relative=errors[1], marker_relative=errors[2],
                prefill_positions=255, prefill_seconds=elapsed, incremental_positions=len(pieces)-1,
                incremental_seconds=seconds,
                logical_slot_bytes=sum(v.nbytes for _, v in tree_flatten(cache.slots)))


def numerics(model, parts, tokenizer, engine, depth, check):
    start = ii_windows(parts, 4096)[4096].at(0)
    with open_tokens(parts) as tokens:
        x, y = read_batch(tokens, start, 2053)
    if mx.any(x[:, 1:] == 0).item():
        raise ArithmeticError("unexpected document boundary")
    mx.clear_cache()
    mx.reset_peak_memory()
    gradients = compare_backward(model, x, y, depth, check)
    check()
    cached = compare_cache(model, x, depth, tokenizer, engine)
    check()
    return dict(depth=depth, length=x.shape[1], peak_bytes=mx.get_peak_memory(), **gradients, **cached)
