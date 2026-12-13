"""Exclusive review only. Check clock resolution and compare gradients without taking a step."""

import math
from collections import Counter, defaultdict

from cahokia.compute.integers import strict_literals
from cahokia.compute.program import Execution, decode
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import batch
from cahokia.eval import ii_crossed, temporal
from cahokia.eval.ii_message import MessageView


def resolution(model, tokenizer, engine, depth, check):
    """Compare unchanged prompts. A forced marker receives zero features in both record variants."""
    import mlx.core as mx
    from cahokia.eval.ii_recurrence import scalar_values

    header = temporal.identity(tokenizer, engine)
    view = MessageView(model, "native")
    groups = defaultdict(lambda: defaultdict(Counter))

    def observe(case):
        ids = user_prompt_ids(tokenizer, case.text)
        params = dict(clock=mx.array([case.clock.features()]))
        if case.program:
            params.update(positions=mx.array([len(ids)]), returns=mx.zeros((1, 48)))
            ids = ids+[6]
        tokens = mx.array([ids])
        trace = {"features": params["clock"]}
        states, writer = view.forward(tokens, depth, trace=trace, **params)
        expected, scores = model.forward(tokens, depth, **params)
        if not mx.array_equal(expected, states).item() or (case.program and not mx.array_equal(scores, writer).item()):
            raise ArithmeticError("controlled time trace diverged from native forward")
        trace["answer_logits"] = model.logits(states[:, -1:])
        if case.program:
            trace["writer"] = writer
            trace["call_logits"] = model.logits(states[:, -2:-1])
        mx.eval(list(trace.values()))
        return trace

    for scenario in temporal.scenarios():
        baseline = observe(scenario.variants["equal"])
        for name in ("before", "after"):
            case = scenario.variants[name]
            sample = observe(case)
            if sample.keys() != baseline.keys():
                raise ValueError("mismatched temporal trace")
            group = groups[case.family+"/"+name]
            values = {}
            for key, reference in baseline.items():
                a, b = reference.astype(mx.float32), sample[key].astype(mx.float32)
                diff = a-b
                values[key+"/l2"] = mx.linalg.norm(diff.reshape(-1))
                values[key+"/max"] = mx.max(mx.abs(diff))
                values[key+"/changed"] = mx.sum(a != b)
                if key.endswith("logits"):
                    values[key+"/greedy_flip"] = mx.sum(mx.argmax(a, axis=-1) != mx.argmax(b, axis=-1))
            for key, value in scalar_values(values).items():
                layer, metric = key.split("/")
                group[layer][metric+"_sum"] += value
                if metric == "changed":
                    group[layer].update(n=1, identical=int(value == 0))
            if case.program:
                args = strict_literals(case.text)
                first, second = (decode(t["writer"][0].tolist(), len(args)) for t in (baseline, sample))
                group["writer"]["tape_changed"] += first != second
            check()
    return dict(sha256=header["sha256"], depth=depth, groups=groups)


def classify(result, answer):
    if result.status != "ok":
        return "invalid"
    return "correct" if str(result.value) == answer else "incorrect"


def actual_returns(model, depth, inputs, cases, engine):
    """Check the actual production path against a second prefix decode, including invalid results."""
    import mlx.core as mx
    from cahokia.training.ii import predicted_returns

    chosen = predicted_returns(model, depth, inputs, cases, engine)
    tokens, _, _, clock, positions, returns, _, _ = inputs
    prefix = mx.where(mx.arange(tokens.shape[1]) <= positions[:, None], tokens, 1)
    _, scores = model.forward(prefix, depth, clock=clock, positions=positions, returns=mx.zeros_like(returns))
    groups = defaultdict(list)
    for i, (case, fields, observed) in enumerate(zip(cases, scores.tolist(), chosen[5].tolist(), strict=True)):
        if not case.program:
            if any(observed):
                raise ValueError("return on a direct question")
            continue
        args = strict_literals(case.text)
        result = engine.run(decode(fields, len(args)), args)
        if result.features() != observed:
            raise ArithmeticError("production return mismatch")
        groups[classify(result, case.answer)].append(i)
    return chosen, groups


def compare_gradients(a, b):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from cahokia.eval.ii_recurrence import scalar_values

    fields = {}
    right = dict(tree_flatten(b))
    for name, x in tree_flatten(a):
        y = right.pop(name)
        group = "shared" if name.startswith(("blocks.5.", "blocks.6.")) else name.split(".")[0]
        if group not in ("writer", "reader", "message", "shared", "embedding", "clock"):
            continue
        x, y = x.astype(mx.float32), y.astype(mx.float32)
        for label, value in (("base", x*x), ("other", y*y), ("dot", x*y), ("difference", (x-y)**2)):
            key = group+"/"+label
            fields[key] = fields.get(key, 0.) + mx.sum(value)
    if right:
        raise ValueError("unmatched gradient leaves")
    measured = scalar_values(fields)
    out = {}
    for key in ("writer", "reader", "message", "shared", "embedding", "clock"):
        p, q, xy, delta = (measured[key+"/"+field] for field in ("base", "other", "dot", "difference"))
        out[key] = dict(base_l2=math.sqrt(p), other_l2=math.sqrt(q), difference_l2=math.sqrt(delta),
                        cosine=xy/math.sqrt(p*q) if p and q else None)
    return out


def gradient_pair(model, depth, check):
    """Differentiate paired inputs with the same marker and field targets."""
    import mlx.core as mx
    import mlx.nn as nn
    from cahokia.eval.ii_recurrence import _event_terms, scalar_values
    from cahokia.training.ii import objective

    production = nn.value_and_grad(model, objective(model, depth))

    def decomposed(*args):
        return _event_terms(model, depth, *args)

    def measure(inputs):
        total, gradients = production(*inputs)
        mx.eval(total, gradients)
        # Compare within the differentiated BF16 path, as in the original recurrence probe.
        (reconstructed, terms), _ = nn.value_and_grad(model, decomposed)(*inputs)
        summary = scalar_values(dict(terms, objective=total, error=mx.abs(total-reconstructed)))
        if summary["error"] > 1e-4:
            raise ArithmeticError("gradient probe changed the training loss")
        check()
        return summary, gradients

    def answer_loss(tokens, targets, mask, clock, marker, returns, labels, counts):
        # Condition on required calls only. Exclude common marker and tape gradients,
        # which could make opposing answer gradients look aligned in the total objective.
        states, _ = model.forward(tokens, depth, clock=clock, positions=marker, returns=returns)
        losses = mx.fast.cross_entropy(model.logits(states), targets)
        selected = mask & (targets != 6)
        return mx.sum(mx.where(selected, losses, 0.)) / mx.sum(selected)

    def answers(inputs, summary):
        loss, gradients = nn.value_and_grad(model, answer_loss)(*inputs)
        mx.eval(loss, gradients)
        if not math.isclose(loss.item(), summary["nonmarker_nll"], abs_tol=1e-4):
            raise ArithmeticError("answer-only loss disagrees with differentiated component")
        check()
        return gradients

    def paired(original, intervention, *, isolate_answers=False):
        baseline, a = measure(original)
        changed, b = measure(intervention)
        if any(baseline[k] != changed[k] for k in ("marker_targets", "opcode_targets", "lhs_targets", "rhs_targets")):
            raise ValueError("removed marker or field labels")
        alignment = compare_gradients(a, b)
        check()
        record = dict(canonical=baseline, alternative=changed, gradients=alignment)
        if isolate_answers:
            del a, b
            record["answer_gradients"] = compare_gradients(answers(original, baseline),
                                                            answers(intervention, changed))
            check()
        return record

    return paired


def objective_signal(model, tokenizer, engine, depth, check):
    """Compare canonical and predicted inputs on the same rows. Zero-size strata stay empty."""
    import mlx.core as mx

    panel = ii_crossed.identity(tokenizer, engine)
    paired = gradient_pair(model, depth, check)
    observations = []
    for start, cases in ii_crossed.development_batches():
        inputs = batch(tokenizer, engine, cases)
        selected, groups = actual_returns(model, depth, inputs, cases, engine)
        result = dict(start=start, full=paired(inputs, selected))
        for label in ("correct", "incorrect", "invalid"):
            indices = groups[label]
            result[label] = {"n": len(indices)}
            if indices:
                take = mx.array(indices)
                result[label]["comparison"] = paired(tuple(t[take] for t in inputs),
                                                     tuple(t[take] for t in selected), isolate_answers=True)
        calls = [bool(c.program) for c in cases]
        unavailable = mx.array([Execution("unavailable").features() if call else [0.]*48 for call in calls])
        result["unavailable"] = paired(inputs, (*inputs[:5], unavailable, *inputs[6:]))
        bad = set(groups["incorrect"]+groups["invalid"])
        if bad:
            mask = selected[2] & (mx.array([i not in bad for i in range(len(cases))])[:, None] | (selected[1] == 6))
            masked = (*selected[:2], mask, *selected[3:])
            result["mask_sensitivity"] = paired(inputs, masked)
        observations.append(result)
        check()
    return dict(depth=depth, sha256=panel["sha256"], batches=observations)


def execution_profile(model, tokenizer, engine, depth, check):
    """Fixed supplied-marker computation costs and verified counterfactual returns on unchanged inputs."""
    import statistics
    import time
    import mlx.core as mx
    from cahokia.eval import ii_transfer
    from cahokia.eval.ii_supervision import shorter

    panel = ii_transfer.identity(tokenizer, engine)
    cases = [v["edit"] for v in ii_transfer.scenarios() if v["edit"].family == "chain"]
    operands = [strict_literals(c.text) for c in cases]
    inputs = batch(tokenizer, engine, cases)
    tokens, _, _, clock, marker, returns, _, _ = inputs
    prefix = mx.where(mx.arange(tokens.shape[1]) <= marker[:, None], tokens, 1)
    blank = mx.zeros_like(returns)
    mx.eval(prefix, blank, inputs)
    costs = defaultdict(list)
    for trial in range(12):
        start = time.perf_counter()
        _, scores = model.forward(prefix, depth, clock=clock, positions=marker, returns=blank)
        mx.eval(scores)
        device = time.perf_counter()
        rows = scores.tolist()
        host = time.perf_counter()
        programs = [decode(r, len(xs)) for r, xs in zip(rows, operands, strict=True)]
        decoded = time.perf_counter()
        selected = [engine.run(p, xs) for p, xs in zip(programs, operands, strict=True)]
        executed = time.perf_counter()
        payload = mx.array([r.features() for r in selected])
        mx.eval(payload)
        ready = time.perf_counter()
        mx.eval(model.reader(payload))
        end = time.perf_counter()
        if trial >= 2:
            for name, seconds in dict(proposal=device-start, host=host-device, decode=decoded-host,
                                      checked_wasm=executed-decoded, features=ready-executed,
                                      projection=end-ready).items():
                costs[name].append(seconds)
        check()
    paired = gradient_pair(model, depth, check)
    equivalent = [engine.run(shorter(len(xs)), xs) for xs in operands]
    invalid = [engine.run((), xs) for xs in operands]
    for c, xs, result, bad in zip(cases, operands, equivalent, invalid, strict=True):
        if (result.status != "ok" or result.value != min(xs) or str(result.value) != c.answer
                or len(result.trace) != len(c.program)-1 or bad.status != "invalid"):
            raise ArithmeticError("incorrect execution intervention")

    def contrast(alts):
        matrix = mx.array([r.features() for r in alts])
        return paired(inputs, (*inputs[:5], matrix, *inputs[6:]), isolate_answers=True)

    return dict(depth=depth, sha256=panel["sha256"], n=len(cases), trials=10,
                seconds={k: statistics.median(v) for k, v in costs.items()},
                shorter=contrast(equivalent), invalid=contrast(invalid))
