"""Read-only, same-model numerical qualification before admitting the 16-key solve."""

import math
import time
from statistics import median

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from cahokia.data.events import batch
from cahokia.data.stream import open_tokens
from cahokia.eval import ii_serialization as serial
from cahokia.eval.ii_numerics import compare_cache, relative
from cahokia.eval.ii_readout_cache import compare, isolate_delta
from cahokia.eval.ii_readout_panel import FROZEN, panel
from cahokia.training import read_batch
from cahokia.training.ii import check_causality, objective


def gradient_check(model, data, depth, check):
    """Differentiate every leaf, comparing the candidate with literal recurrence on real rows."""
    def compare_loss(explicit):
        # reference=True also switches attention from fused SDPA to explicit FP32.
        # Hold it fixed to identify the effect of delta replacement alone.
        model.set_delta_size(1 if explicit else 16)
        def loss(x, y, mask, clock, marker, payload, *unused):
            z = model(x, depth, clock=clock, positions=marker, returns=payload)
            return mx.sum(mx.where(mask, mx.fast.cross_entropy(z, y), 0.))/mx.sum(mask)
        value, grad = nn.value_and_grad(model, loss)(*data)
        mx.eval(value, grad)
        check()
        return value.item(), dict(tree_flatten(grad))

    x, y, mask, clock, marker, payload, *_ = data
    baseline = model(x,depth,clock=clock,positions=marker,returns=payload,reference=True)
    all_explicit = (mx.sum(mx.where(mask,mx.fast.cross_entropy(baseline,y),0.))/mx.sum(mask)).item()
    a, left = compare_loss(True)
    b, right = compare_loss(False)
    if left.keys() != right.keys() or len(left) != 114:
        raise ArithmeticError("gradient inventory mismatch")
    dot = sum(mx.sum(left[k]*right[k]) for k in left)
    x = sum(mx.sum(g*g) for g in left.values())
    y = sum(mx.sum(g*g) for g in right.values())
    diff = sum(mx.sum((left[k]-right[k])**2) for k in left)
    error, cosine = mx.sqrt(diff/x).item(), (dot/mx.sqrt(x*y)).item()
    if not (error < .05 and cosine > .998 and abs(a-b) < .01):
        raise ArithmeticError(f"gradient mismatch depth {depth}: {a} {b} {error} {cosine}")
    return dict(relative=error, cosine=cosine, explicit_attention=all_explicit, explicit=a, repaired=b)


def benchmark(model, x, y, events, check):
    """Compiled value-and-gradient only, alternating order, no optimizer invocation."""
    timings = {}
    for name, args, loss in (("text", (x,y), lambda u,v: mx.mean(mx.fast.cross_entropy(model(u,2),v))),
                             ("events", events, objective(model,2))):
        programs, observations = {}, {32:[], 16:[]}
        for size in (32,16):
            model.set_delta_size(size)
            programs[size] = mx.compile(nn.value_and_grad(model,loss),inputs=model.state,outputs=model.state)
            mx.eval(programs[size](*args))
            check()
        for size in (32,16,16,32)*3:
            model.set_delta_size(size)
            start = time.monotonic()
            value, grad = programs[size](*args)
            mx.eval(value,grad)
            observations[size].append(time.monotonic()-start)
            if not math.isfinite(value.item()):
                raise ArithmeticError("nonfinite timing observation")
            del grad
            check()
        ratio = median(observations[16])/median(observations[32])
        timings[name] = dict(seconds=observations, ratio=ratio)
        print(name, timings[name], flush=True)
    model.set_delta_size(16)
    return timings


def qualify(model, parts, tok, engine, check):
    key, trials = panel(tok,check)
    if key != FROZEN:
        raise ValueError("unrecognized readout protocol")
    cases = [t.case for t in trials if t.group == "novel"]
    probe = batch(tok,engine,cases[:16])
    model.set_delta_size(32)
    kernel = isolate_delta(model,probe,backward=True)
    if not (kernel["sizes"]["16"]["state"] < 1e-5 and max(kernel["vjp"]["including_tail/16"]) < 1e-5):
        raise ArithmeticError("unstable delta derivative or carry")
    rows = []
    for size in (32,16):
        model.set_delta_size(size)
        for i in (0,1,7,15):
            for depth in (1,2,3):
                obs = compare(model,probe,i,depth,precision="bf16",sequential=False)
                rows.append(dict(index=i, size=size, **obs))
                if size == 16 and not obs["passed"]:
                    raise ArithmeticError(f"failed complete row {obs}")
                check()
    if sum(not row["passed"] for row in rows if row["size"]==32) != 9:
        raise ValueError("historical failure did not reproduce")
    held = serial.exclusions(tok,check)
    receipt = serial.inspect(tok,engine,held,check)["windows"][160]
    from cahokia.runtime.ii22 import PREFIX
    if receipt["sha256"] != PREFIX:
        raise ValueError("prospective prefix changed")
    candidate = serial.materialize(tok,engine,serial.examples(0,held[0]))
    causal = check_causality(model,candidate)
    with open_tokens(parts) as tokens:
        x,y = read_batch(tokens,298795008-4096,1024)
    checks = {}
    for d in (1,2,3):
        print("checking depth",d,flush=True)
        grad = gradient_check(model,tuple(a[:2] for a in probe),d,check)
        wrap = compare_cache(model,x,d,tok,engine)
        # Repetition is intentionally *unmasked* here, with two irregular document resets.
        stress = mx.concatenate((x[:,:43],mx.zeros((1,1),mx.int32),mx.full((1,137),11,mx.int32),
                                 mx.zeros((1,1),mx.int32),x[:,204:275]),axis=1)
        ref = model.hidden(stress,d,reference=True)
        out = model.hidden(stress,d)
        cache = model.new_cache(d,capacity=stress.shape[1])
        pieces = [model.hidden(stress[:,i:j],d,cache=cache) for i,j in ((0,19),(19,128),(128,181),(181,253))]
        errors = [relative(ref,out),relative(out,mx.concatenate(pieces,axis=1))]
        if not all(v<.05 for v in errors):
            raise ArithmeticError(f"irregular reset mismatch {errors}")
        checks[d] = dict(gradient=grad, cache=wrap, stress=errors)
        check()
    timing = benchmark(model,x,y,candidate,check)
    candidate_loss = serial.qualify(model,tok,engine,check)
    return dict(prefix=receipt, causal=causal, candidate=candidate_loss, depths=checks,
                kernel=kernel, rows=rows, timing=timing)
