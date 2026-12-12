"""End-to-end decisions from actual Cahokia II outputs. No labels enter the decoder."""

import time
from collections import defaultdict
from dataclasses import asdict

import mlx.core as mx

from cahokia.compute.program import Execution, decode, literals
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import event


def generate(model, tokenizer, engine, text, clock, depth=2, budget=32):
    start = time.monotonic()
    ids = user_prompt_ids(tokenizer, text)
    if budget < 1 or len(ids) + budget > model.config.context_limit:
        raise ValueError("request exceeds model capacity")
    cache = model.new_cache(depth, capacity=len(ids) + budget)
    reading = mx.array([clock.features()])
    try:
        values = literals(text)
    except ValueError:
        values = None
    program = result = None
    execution_seconds = 0.

    def execute(writer):
        nonlocal program, result, execution_seconds
        before = time.monotonic()
        if values is None:
            program, result = (), Execution("unavailable")
        else:
            program = decode(writer[0].tolist(), len(values))
            result = engine.run(program, values)
        execution_seconds = time.monotonic() - before
        return mx.array([result.features()])

    logits = model(mx.array([ids]), depth, cache=cache, clock=reading, last_only=True)
    response = []
    stop = "budget"
    for i in range(budget):
        token = mx.argmax(logits[0, -1]).item()
        if i == 0:
            first = time.monotonic()
        if token == 5:
            stop = "turn"
            break
        args = {}
        if token == 6 and result is None:
            args.update(positions=mx.array([0]), execute=execute)
        elif token < 10:
            stop = "invalid-control"
            break
        else:
            response.append(token)
        if i + 1 < budget or args:
            logits = model(mx.array([[token]]), depth, cache=cache, clock=reading,
                           last_only=True, **args)
            mx.eval(logits)
    return {"answer": tokenizer.decode(response), "program": program,
            "execution": asdict(result) if result else None, "stop": stop, "generated": i+1,
            "time_to_first": first - start, "seconds": time.monotonic() - start,
            "execution_seconds": execution_seconds}


def evaluate_events(model, tokenizer, engine, *, depth, count):
    if count < 1:
        raise ValueError("at least one event required")
    groups = defaultdict(lambda: dict(cases=0, calls=0, required=0, false_calls=0, canonical=0,
                                     execution_ok=0, correct_value=0, terminated=0, exact=0,
                                     seconds=0., time_to_first=0., execution_seconds=0.))
    for i in range(count):
        case = event("development", i)
        result = generate(model, tokenizer, engine, case.text, case.clock, depth)
        call = result["program"] is not None
        ok = call and result["execution"]["status"] == "ok"
        for group in ("all", case.family):
            row = groups[group]
            row["cases"] += 1
            row["required"] += int(bool(case.program))
            row["calls"] += int(call)
            row["false_calls"] += int(call and not case.program)
            row["canonical"] += int(bool(case.program) and result["program"] == case.program)
            row["execution_ok"] += int(ok)
            row["correct_value"] += int(ok and bool(case.program) and str(result["execution"]["value"]) == case.answer)
            row["terminated"] += int(result["stop"] == "turn")
            row["exact"] += int(result["stop"] == "turn" and result["answer"] == case.answer)
            for key in ("seconds", "time_to_first", "execution_seconds"):
                row[key] += result[key]
    return dict(groups)
