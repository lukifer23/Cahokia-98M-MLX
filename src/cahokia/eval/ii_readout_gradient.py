"""Real differentiated losses, no optimizer call. Only the analytical reader delta uses saved moments."""

import math
from collections import defaultdict

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import batch
from cahokia.data.tokenizer import encode_text
from cahokia.eval.ii_recurrence import _event_terms
from cahokia.eval.ii_signal import compare_gradients
from cahokia.training.ii import objective


def groups(model, gradients):
    leaves = dict(tree_flatten(model.trainable_parameters()))
    norms, dimensions = {}, {}
    members = defaultdict(list)
    for key, g in tree_flatten(gradients):
        weight = leaves.pop(key)
        if weight.shape != g.shape:
            raise ArithmeticError("gradient layout changed")
        dimensions[key] = weight.size
        name = key.split(".")[0]
        if name == "blocks":
            name = "shared" if key.startswith(("blocks.5.", "blocks.6.")) else "unshared"
        members[name].append(key)
        norms[key] = mx.stack([mx.sum(mx.square(x.astype(mx.float32))) for x in (weight, g)])
    if leaves:
        raise ValueError("missing gradients")
    mx.eval(norms)
    values = {k: v.tolist() for k, v in norms.items()}

    def describe(keys):
        n = sum(dimensions[k] for k in keys)
        p, g = [sum(values[k][i] for k in keys) for i in (0, 1)]
        return dict(n=n, rms=math.sqrt(g/n), relative=math.sqrt(g/p) if p else None,
                    weight_rms=math.sqrt(p/n), norm=math.sqrt(g))

    return describe(norms), {k: describe(v) for k, v in members.items()}, {k: describe([k]) for k in norms}


def reader_estimate(model, optimizer, grad, scale):
    adam = optimizer.optimizers[2]
    if adam.bias_correction or adam.weight_decay or tuple(adam.betas) != (.9, .95):
        raise ValueError("reader estimate requires qualified uncorrected Adam")
    state = optimizer.state["states"][2]["reader"]["weight"]
    if adam.step.item() != 76804:
        raise ValueError("wrong optimizer age")
    estimate = {}
    for name, section in (("decimal", slice(0, 30)), ("zero", slice(30, 31)), ("sign", slice(31, 32)),
                          ("metadata", slice(32, 48))):
        x = grad["reader"]["weight"][:, section]
        w = model.reader.weight[:, section]
        m, v = [state[k][:, section] for k in ("m", "v")]

        def delta(factor):
            g = x*factor
            return adam.learning_rate*(.9*m+.1*g)/(mx.sqrt(.95*v+.05*g*g)+adam.eps)

        def rms(a):
            return mx.sqrt(mx.mean(mx.square(a))).item()

        estimate[name] = dict(grad=rms(x), moment=rms(m), variance=rms(v), weight=rms(w),
                              clipped=rms(delta(scale)), unclipped=rms(delta(1)), carried=rms(delta(0)))
    return estimate


def gradients(model, optimizer, cases, tokenizer, engine, check):
    results = []
    minus, = encode_text(tokenizer, "-")
    for index in (0, 16):
        group = cases[index:index+16]
        inputs = batch(tokenizer, engine, group)
        tokens, targets, mask, clock, marker, returns, labels, counts = inputs
        for i, case in enumerate(group):
            p = user_prompt_ids(tokenizer, case.text)
            suffix = [6]+encode_text(tokenizer, case.answer)+[5]
            end = len(p)+len(suffix)-1
            if (marker[i].item() != len(p) or tokens[i, :end].tolist() != p+suffix[:-1]
                    or targets[i, len(p)-1:end].tolist() != suffix
                    or mask[i].tolist() != [False]*(len(p)-1)+[True]*len(suffix)+[False]*(128-end)
                    or (suffix[1] == minus) != case.answer.startswith("-")):
                raise ArithmeticError("assistant alignment mismatch")
        numeric = mask & (targets != 6) & (targets != 5) & (targets != minus)
        selections = dict(marker=mask & (targets == 6), answer=mask & (targets != 6),
                          sign=mask & (targets == minus), magnitude=numeric, turn=mask & (targets == 5),
                          continuation=numeric & (mx.cumsum(numeric.astype(mx.int32), axis=1) > 1))
        report = {}

        def describe(name, loss, n):
            if n == 0:
                report[name] = dict(n=0)
                return None
            value, gradient = nn.value_and_grad(model, loss)(*inputs)
            mx.eval(value, gradient)
            full, grouped, parameters = groups(model, gradient)
            if not math.isfinite(value.item()) or not 0 < full["norm"] < math.inf:
                raise ArithmeticError("invalid gradient")
            scale = min(1., 1/full["norm"])
            report[name] = dict(n=n, nll=value.item(), scale=scale, full=full, groups=grouped)
            if name in ("objective", "answer"):
                report[name]["parameters"] = parameters
            if name == "objective":
                report[name]["estimate"] = reader_estimate(model, optimizer, gradient, scale)
            elif name in ("marker", "fields"):
                if grouped["reader"]["norm"]:
                    raise ArithmeticError("earlier supervision reached return")
            elif grouped["writer"]["norm"]:
                raise ArithmeticError("discrete execution backpropagated to writer")
            check()
            return gradient

        def tape(*args):
            _, terms = _event_terms(model, 2, *args)
            return terms["fields_nll"]

        def selected(name):
            def loss(x, y, active, c, pos, payload, instructions, sizes):
                states, _ = model.forward(x, 2, clock=c, positions=pos, returns=payload)
                ce = mx.fast.cross_entropy(model.logits(states), y)
                return mx.sum(mx.where(selections[name], ce, 0.))/mx.sum(selections[name])
            return describe(name, loss, mx.sum(selections[name]).item())

        n_fields = mx.sum(labels >= 0).item()
        describe("objective", objective(model, 2), len(group))
        answer = selected("answer")
        alignment = {"fields": compare_gradients(answer, describe("fields", tape, n_fields))}
        for name in ("marker", "sign", "magnitude", "continuation", "turn"):
            g = selected(name)
            if g is not None:
                alignment[name] = compare_gradients(answer, g)
            del g
        del answer
        weighted = sum(report[k]["n"]*report[k]["nll"] for k in ("marker", "answer"))
        if abs(weighted/mx.sum(mask).item()+report["fields"]["nll"]-report["objective"]["nll"]) > 1e-4:
            raise ArithmeticError("component normalization differs")
        results.append(dict(terms=report, alignment_to_answer=alignment))
    return dict(batches=results)
