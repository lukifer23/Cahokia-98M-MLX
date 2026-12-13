"""Read-only interventions on ii-2h. All inference uses the restored model's existing calls."""

import time
from dataclasses import replace

import mlx.core as mx

from cahokia.compute.decimal import DecimalReturn
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import batch
from cahokia.data.tokenizer import encode_text
from cahokia.eval.ii_diagnostics import forced_answer
from cahokia.eval.ii_message import MessageView
from cahokia.eval.ii_probes import digits
from cahokia.eval.ii_readout_panel import FROZEN, NEUTRAL, gain, panel, verified, visible
from cahokia.eval.ii_readout_cache import compare


def scalars(values):
    mx.eval(list(values.values()))
    return {k: v.item() for k, v in values.items()}


def distance(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    rms = lambda x: mx.sqrt(mx.mean(mx.square(x)))
    x, y = rms(a), rms(b)
    return dict(rms=x, delta=rms(a-b), relative=rms(a-b)/mx.maximum(x, 1e-12),
                cosine=mx.mean(a*b)/mx.maximum(x*y, 1e-12))


def trace(model, case, ids, payload, depth):
    tokens = mx.array([ids+[6]])
    args = dict(positions=mx.array([len(ids)]), returns=mx.array([payload]),
                clock=mx.array([case.clock.features()]))
    stages = {}
    hidden, writer = MessageView(model, "native").forward(tokens, depth, trace=stages, **args)
    native, scores = model.forward(tokens, depth, **args)
    if not mx.array_equal(native, hidden).item() or not mx.array_equal(writer, scores).item():
        raise ArithmeticError("instrumented replay disagrees with native forward")
    x = {k: v[:, -1] for k, v in stages.items() if k in ("anchor", "suffix_input", "suffix_output")
         or k.endswith(("_hidden", "_message", "_input"))}
    y = model.reader(args["returns"])
    x.update(projected=y, bf16=y.astype(mx.bfloat16), normalized=hidden[:, -1],
             logits=model.logits(hidden[:, -1:]))
    mx.eval(x)
    return x, writer


def trajectory(a, b, depth):
    values = {}
    for key, x in a.items():
        values.update({key+"/"+k: v for k, v in distance(x, b[key]).items()})
    for j in range(2, depth+1):
        change = distance(a[f"pass_{j-1}_hidden"], a[f"pass_{j}_hidden"])
        values.update({f"step_{j}/"+k: v for k, v in change.items()})
    values["result_ratio"] = values["bf16/rms"]/values["anchor/rms"]
    values["flip"] = mx.argmax(a["logits"]) != mx.argmax(b["logits"])
    return scalars(values)


def conditional(model, depth, ids, labels, reading, payload, *, cache_check):
    prefix = ids if payload is None else ids+[6]
    start = len(prefix)-1
    args = {} if payload is None else dict(positions=mx.array([start]), returns=mx.array([payload]))
    hidden = model.hidden(mx.array([prefix+labels[:-1]]), depth, clock=reading, **args)
    logits = model.logits(hidden)[:, start:]
    targets = mx.array([labels])
    nll = mx.fast.cross_entropy(logits, targets)
    scores = logits[0].astype(mx.float32)
    prob = mx.softmax(scores, axis=-1)
    reference = mx.exp(-mx.fast.cross_entropy(scores, targets[0]))
    gold = prob[mx.arange(len(labels)), targets[0]]
    if not mx.allclose(reference, gold, rtol=2e-5, atol=1e-7).item():
        raise ArithmeticError("token probabilities disagree with independent FP32 CE")
    ranks = 1+mx.sum(scores[0] > scores[0, labels[0]])+mx.sum(scores[0, :labels[0]] == scores[0, labels[0]])
    metrics = scalars(dict(nll=mx.sum(nll), rank=ranks, target_top=mx.argmax(scores[0]) == labels[0]))
    metrics.update(prob=gold.tolist(), stop_p=prob[:, 5].tolist())
    if cache_check:
        cache = model.new_cache(depth, capacity=len(prefix)+len(labels))
        blocks = [model.hidden(mx.array([ids]), depth, clock=reading, cache=cache)[:, -1:]]
        if payload is not None:
            blocks = [model.hidden(mx.array([[6]]), depth, clock=reading, cache=cache,
                                   positions=mx.array([0]), returns=args["returns"])]
        for token in labels[:-1]:
            blocks.append(model.hidden(mx.array([[token]]), depth, clock=reading, cache=cache))
        cached = mx.concatenate(blocks, axis=1)
        full = hidden[:, start:].astype(mx.float32)
        rel = mx.linalg.norm(full-cached.astype(mx.float32), axis=-1)/mx.linalg.norm(full, axis=-1)
        cached_logits = model.logits(cached)
        mx.eval(rel, cached_logits)
        if not mx.max(rel).item() < .05:
            raise ArithmeticError("cached answer violates existing hidden RMS bound")
        metrics.update(cache_relative=rel[0].tolist(),
                       cache_flips=mx.sum(mx.argmax(logits, -1) != mx.argmax(cached_logits, -1)).item())
    return metrics


def decode_answer(model, tokenizer, ids, reading, payload, depth):
    cache = model.new_cache(depth, capacity=len(ids)+32)
    mx.eval(reading)
    start = time.monotonic()
    output = model(mx.array([ids]), depth, clock=reading, cache=cache, last_only=True)
    mx.eval(output)
    if payload is not None:
        output = model(mx.array([[6]]), depth, clock=reading, cache=cache, last_only=True,
                       positions=mx.array([0]), returns=mx.array([payload]))
    answer, turns = [], []
    stop = "budget"
    for i in range(31):
        scores = output[0, -1].astype(mx.float32)
        token, end = mx.argmax(scores), mx.softmax(scores)[5]
        mx.eval(token, end)
        token = token.item()
        turns.append(end.item())
        if token < 10:
            stop = "turn" if token == 5 else "invalid-control"
            break
        answer.append(token)
        if i < 30:
            output = model(mx.array([[token]]), depth, clock=reading, cache=cache, last_only=True)
    return tokenizer.decode(answer), stop, turns, time.monotonic()-start


def score(model, tokenizer, case, other, depth, payload, *, check_cache=False):
    ids = user_prompt_ids(tokenizer, case.text)
    reading = mx.array([case.clock.features()])
    labels = encode_text(tokenizer, case.answer)+[5]
    target = conditional(model, depth, ids, labels, reading, payload, cache_check=check_cache)
    foil = conditional(model, depth, ids, encode_text(tokenizer, other.answer)+[5],
                       reading, payload, cache_check=False)
    text, stop, turns, seconds = decode_answer(model, tokenizer, ids, reading, payload, depth)
    validity = digits(text, case.answer)
    actual = text.lstrip("-") if validity["integer"] else ""
    expected = case.answer.lstrip("-")
    return dict(**target, margin=foil["nll"]-target["nll"], reply=text, stop=stop, turns=turns,
                terminated=stop=="turn", exact=stop=="turn" and text==case.answer,
                foil_exact=stop=="turn" and text==other.answer,
                integer=validity["integer"], sign=validity["integer"]-validity["sign_errors"],
                magnitude=actual==expected, length=len(actual)==len(expected), short=len(actual)<len(expected),
                long=len(actual)>len(expected), places=[int(j < len(actual) and actual[-1-j]==d)
                                                      for j, d in enumerate(reversed(expected))],
                negative=case.answer.startswith("-"), seconds=seconds)


def contrasts(model, tokenizer, engine, trial, depth, check):
    c, other = trial.case, trial.foil
    a, b = verified(engine, c), verified(engine, other)
    if a.features()[32:] != b.features()[32:]:
        raise ValueError("metadata changed")
    ids = user_prompt_ids(tokenizer, c.text)
    rows, original = {}, None
    for factor in ((1, 0, 4) if depth == 2 else (1,)):
        stages = []
        for label, result in (("true", a), ("swap", b)):
            payload = gain(result, factor)
            path, writer = trace(model, c, ids, payload, depth)
            if original is None:
                original = writer
            if not mx.array_equal(writer, original).item():
                raise ArithmeticError("return affected the writer")
            stages.append(path)
            row = score(model, tokenizer, c, other, depth, payload, check_cache=trial.group=="novel")
            if factor == 1 and label == "true":
                native, response = forced_answer(model, tokenizer, c, depth, a)
                if (native["nll"] != row["nll"] or response != (row["reply"], row["stop"])):
                    raise ArithmeticError("A1 failed native parity")
            rows[f"A{factor}/{label}"] = row
            check()
        rows[f"A{factor}/trace"] = trajectory(*stages, depth)
        if (factor == 0 and trial.group != "zero" and
                (gain(a, 0) != gain(b, 0) or rows["A0/trace"]["logits/delta"] != 0
                 or rows["A0/true"]["nll"] != rows["A0/swap"]["nll"]
                 or rows["A0/true"]["reply"] != rows["A0/swap"]["reply"])):
            raise ArithmeticError("foil leaked through removed magnitude")
    if depth == 2 and trial.group == "novel":
        neutral = replace(c, text=NEUTRAL)
        for key, features in (("native", gain(a, 1)), ("swap", gain(b, 1)), ("zero", gain(a, 0)),
                              ("missing", DecimalReturn("unavailable").features()), ("copy", None)):
            prompt = replace(c, text=visible(c.answer), program=()) if key=="copy" else neutral
            rows["B/"+key] = score(model, tokenizer, prompt, other, depth, features, check_cache=True)
            check()
    return dict(root=trial.root, group=trial.group, depth=depth, rows=rows)


def polarity(model, tokenizer, engine, cases, check):
    """Follow-up at Standard. Pair both signs of the very same magnitude on a neutral prefix."""
    from cahokia.compute.integers import strict_literals
    from cahokia.eval.temporal import summarize

    samples = []
    for case in cases:
        x,y = strict_literals(case.text)
        action = "plus" if case.program[0][0] == 2 else "minus"
        inverse = replace(case, text=f"Compute {-x} {action} {-y}.", answer=str(-int(case.answer)))
        a,b = sorted((case,inverse), key=lambda c:int(c.answer))
        left,right = [verified(engine,c).features() for c in (a,b)]
        if [i for i in range(48) if left[i] != right[i]] != [31]:
            raise ValueError("not a pure sign change")
        obs = {}
        for tag, features in (("negative",left),("positive",right)):
            row = score(model, tokenizer, replace(a,text=NEUTRAL), b, 2, features)
            obs[tag] = row
            check()
        n, p = obs["negative"], obs["positive"]
        samples.append(dict(negative_minus=n["prob"][0], positive_minus=p["prob"][0],
                            negative_generated=n["reply"].startswith("-"),
                            positive_generated=p["reply"].startswith("-"),
                            change=n["prob"][0]-p["prob"][0],
                            margin=n["margin"]-p["margin"],
                            changed=(n["reply"],n["stop"])!=(p["reply"],p["stop"]),
                            both=n["exact"] and p["foil_exact"]))
    return dict(roots=len(samples), counts={k:sum(s[k] for s in samples) for k in
                ("negative_generated","positive_generated","changed","both")},
                paired=summarize([{k:r[k] for k in ("negative_minus","positive_minus","change","margin")}
                                  for r in samples],seed="ii22-sign-v1"))


def measure(model, optimizer, tokenizer, engine, check, emit, mode):
    identity, trials = panel(tokenizer, check)
    if identity != FROZEN:
        raise ValueError("diagnostic panel changed")
    cases = [t.case for t in trials if t.group == "novel"]
    example = batch(tokenizer, engine, cases[:16])
    if mode == "cache":
        from cahokia.eval.ii_readout_cache import isolate_delta, localize
        emit(dict(protocol=identity, cache_diagnostic=localize(model, example, check),
                  delta=isolate_delta(model, example)))
        return
    # Diagnostic evidence only. A failing all-position check still blocks qualification.
    # Preserve all three full-row outcomes and separately test every active answer prefix.
    errors = [compare(model, example, 0, depth, precision="bf16", sequential=False)
              for depth in (1, 2, 3)]
    emit(dict(protocol=identity, causal=errors, full_cache_pass=all(r["passed"] for r in errors)))
    if any(max(r["writer"], r["prefix"], r["answer"], r["marker"]) >= .05 for r in errors):
        raise ArithmeticError("active path disagreement")
    ordinary = example[0][:1, :example[4][0].item()]
    for depth in (1, 2, 3):
        expected = model.hidden(ordinary, depth)
        for factor in (0, 1, 4):
            features = gain(verified(engine, cases[0]), factor)
            observed = model.hidden(ordinary, depth, positions=mx.array([0]), returns=mx.array([features]))
            if not mx.array_equal(expected, observed).item():
                raise ArithmeticError("gain leaked into unmarked positions")
    if mode == "gain":
        for t in trials:
            for depth in ((2, 1, 3) if t.group=="novel" else (2,)):
                check()
                emit(dict(readout=contrasts(model, tokenizer, engine, t, depth, check)))
    elif mode == "stability":
        from cahokia.eval.ii_readout_cache import isolate_delta, replay
        emit(dict(readout=dict(kernel=isolate_delta(model,example,backward=True),
                               rows=replay(model,example,check))))
    elif mode == "candidate":
        from cahokia.eval.ii_serialization import qualify
        emit(dict(readout=qualify(model, tokenizer, engine, check)))
    elif mode == "polarity":
        emit(dict(readout=polarity(model, tokenizer, engine, cases, check)))
    elif mode == "timing":
        from cahokia.eval.ii_signal import resolution
        for depth in (1,2,3):
            emit(dict(readout=resolution(model, tokenizer, engine, depth, check)))
    elif mode == "gradients":
        from cahokia.eval.ii_readout_gradient import gradients
        emit(dict(readout=gradients(model, optimizer, cases, tokenizer, engine, check)))
    else:
        raise ValueError("unregistered readout")
    check()
    emit(dict(peak_bytes=mx.get_peak_memory()))
