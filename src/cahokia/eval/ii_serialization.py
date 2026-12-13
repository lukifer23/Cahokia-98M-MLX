"""Offline, verified serialization examples. No import from any campaign training module."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

from cahokia.compute.integers import strict_literals
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import BATCH, LENGTH, Event, batch
from cahokia.data.ii_places import readings, structured, timing
from cahokia.data.tokenizer import encode_text
from cahokia.eval import ii_support
from cahokia.eval.ii_places import transfer
from cahokia.eval.ii_places_audit import verify_direct
from cahokia.eval.ii_readout_panel import CURSOR, FROZEN, NEUTRAL, panel, verified, visible
from cahokia.eval.ii_supervision import availability
from cahokia.eval.ii_transfer import labels

SEED = "ii22-serialization-v1"
VERSION = "ii22-serialization-v2"
PROMPTS = ("Report the returned integer.", "Give the signed result.", "State the result using digits.")


@dataclass(frozen=True)
class Presentation:
    case: Event
    # A neutral row hides all source operands and suppresses marker and program labels.
    neutral: str = ""


def exclusions(tokenizer, check):
    """Only reject collisions. No development examples enter the generator."""
    identity, trials = panel(tokenizer, check)
    if identity != FROZEN:
        raise ValueError("readout protocol changed")
    _, records, seen, _, forbidden = ii_support.consumed(tokenizer, CURSOR, check)
    values = set()

    def reject(text):
        forbidden.add(tuple(user_prompt_ids(tokenizer, text)))

    reject(NEUTRAL)
    for t in trials:
        for case in (t.case, t.foil):
            reject(case.text)
            if t.group == "novel":
                values.add(int(case.answer))
                reject(visible(case.answer))
    for _, pair in (*ii_support.action_pairs(), *ii_support.value_pairs(records, seen), *transfer()):
        for case in pair:
            reject(case.text)
            if int(case.answer) not in seen:
                values.add(int(case.answer))
    return frozenset(values), forbidden


def decomposition(n, op, rng, clock):
    # Mix comparable summands and cancellation. Neither operand approximates a large answer.
    for _ in range(128):
        x = rng.randint(500, 32000)*rng.choice((-1, 1))
        if abs(n) > 1000 and rng.randrange(2):
            x = n//2+rng.randint(-abs(n)//4, abs(n)//4)
        y = n-x if op == 2 else x-n
        if max(abs(x), abs(y)) < 70000 and min(abs(abs(t)-abs(n)) for t in (x,y)) > 100:
            action = "plus" if op == 2 else "minus"
            return Event("payload", f"Compute {x} {action} {y}.", clock, str(n), ((op, 0, 1),))
    raise ValueError("no qualifying operand pair")


def cluster(j, forbidden):
    rng = random.Random(f"{SEED}/train/group/{j}")
    # Rotate each eight-group block. Otherwise every zero falls on a populated clock.
    clock = readings(rng)[(j//2 + 2*(j%2) + j//8)%4]
    prompt, op = rng.choice(PROMPTS), rng.choice((2, 3))
    # Start with 1–3 places. Cycle all five thereafter, including carry transitions.
    length = 1 + (j%3 if j < 48 else (j-48)%5)
    lo, hi = 10**(length-1), min(10**length-1, 69999)
    for attempt in range(128):
        n = rng.randint(lo, hi-1)
        if not attempt and j%7 == 0 and length < 5:
            n = hi
        a = -n if rng.randrange(2) else n
        step = -1 if a < 0 else 1
        targets = [a, a+step, -a, 0 if j%8 == 0 else -a-step]
        if not forbidden.intersection(targets):
            break
    else:
        raise ValueError("no admissible values")
    rng.shuffle(targets)
    return [Presentation(decomposition(v, op, rng, clock), prompt) for v in targets]


def integrated(i, rng):
    clocks = list(readings(rng))
    rng.shuffle(clocks)
    if i%2:
        yield from structured(i//2, rng, clocks)
    else:
        a,b = rng.sample(range(-450,451), 2)
        first = rng.randrange(2)
        x, y = (a,b) if not first else (b,a)
        left, right = ("first","second") if not first else ("second","first")
        keys = rng.sample(("pine","cedar","oak","elm","ash","birch"), 4)
        rules = [left+" entry", right+" entry", left+" plus "+right, left+" minus "+right]
        clauses = [k+" means "+rule for k,rule in zip(keys,rules,strict=True)]
        rng.shuffle(clauses)
        prefix = f"Amounts {a} and {b}. "+". ".join(clauses)+rng.choice((". Give ", ". Return "))
        for k,v in enumerate((x,y,x+y,x-y)):
            tape = ((k,first,1-first),) if k>=2 else ()
            yield Event("rules", prefix+keys[k]+".", clocks[0], str(v), tape)
    yield from timing(i, rng)


def examples(i, forbidden):
    if type(i) is not int or not 0 <= i < 256:
        raise ValueError("outside bounded candidate")
    rows = cluster(2*i, forbidden)+cluster(2*i+1, forbidden)
    rng = random.Random(f"{SEED}/train/integrated/{i}")
    for _ in range(128):
        cases = list(integrated(i,rng))
        if all(c.answer == "unknown" or int(c.answer) not in forbidden for c in cases):
            return tuple(rows+[Presentation(c) for c in cases])
    raise ValueError("integrated value exclusion exhausted")


def materialize(tokenizer, engine, rows):
    """Production batch semantics except an execution-only source for the supplied rows."""
    import mlx.core as mx

    if len(rows) != BATCH:
        raise ValueError("incomplete batch")
    raw = batch(tokenizer, engine, [row.case for row in rows])
    fields = [a.tolist() for a in raw]
    for i, row in enumerate(rows):
        if not row.neutral:
            continue
        if row.neutral not in PROMPTS or row.case.family != "payload":
            raise ValueError("unexpected neutral context")
        result = verified(engine, row.case)
        ids = user_prompt_ids(tokenizer, row.neutral)
        # Use the independently executed value only as a teacher-forced label.
        answer = encode_text(tokenizer, str(result.value))+[5]
        full = ids+[6]+answer
        padding = LENGTH+1-len(full)
        if padding < 0:
            raise ValueError("overlong neutral answer")
        fields[0][i] = full[:-1]+[1]*padding
        fields[1][i] = full[1:]+[1]*padding
        fields[2][i] = [False]*len(ids)+[True]*len(answer)+[False]*padding
        fields[4][i] = len(ids)
        fields[6][i] = [[-1]*3 for _ in range(8)]
        fields[7][i] = 0
    return tuple(mx.array(f,dtype=a.dtype) for f,a in zip(fields,raw,strict=True))


def inspect(tokenizer, engine, exclusions, check):
    forbidden, held = exclusions
    identity = hashlib.sha256(VERSION.encode())
    values, pairs, inputs = set(), defaultdict(set), set()
    totals, lengths, clocks = Counter(), defaultdict(Counter), defaultdict(Counter)
    snapshots = {}
    for i in range(256):
        rows = examples(i, forbidden)
        if rows != examples(i, forbidden) or len(rows) != BATCH:
            raise ValueError("candidate replay failure")
        for row in rows:
            c = row.case
            text = row.neutral or c.text
            ids = tuple(user_prompt_ids(tokenizer,text))
            if ids in held or tuple(user_prompt_ids(tokenizer,c.text)) in held:
                raise ValueError("development overlap")
            returned = verified(engine,c) if c.program else None
            if (not returned or c.family == "threshold") and verify_direct(c) != c.answer:
                raise ValueError("incorrect direct or timed target")
            if c.answer != "unknown" and (int(c.answer) in forbidden or abs(int(c.answer)) >= 70000):
                raise ValueError("reserved answer")
            key = (ids, c.clock, tuple(returned.features()) if row.neutral else ())
            if key in inputs:
                raise ValueError("duplicate model input")
            inputs.add(key)
            group = "neutral" if row.neutral else "program" if returned else "direct"
            clocks[group][availability(c.clock)] += 1
            if row.neutral and c.answer == "0":
                clocks["neutral_zero"][availability(c.clock)] += 1
            targets = encode_text(tokenizer,c.answer)
            n = len(ids)+int(bool(c.program))+len(targets)
            if n > LENGTH or tokenizer.decode(targets) != c.answer:
                raise ValueError("bad serialization")
            totals["longest"] = max(n, totals["longest"])
            totals["padding"] += LENGTH-n
            totals[group] += 1
            totals["targets"] += len(targets)+1+int(group=="program")
            totals["fields"] += 0 if row.neutral else sum(1 for _ in labels(c.program))
            if returned:
                xs = strict_literals(c.text)
                v = returned.value
                pairs[v].add(xs)
                values.add(v)
                lengths[group][len(str(abs(v)))] += 1
                totals[group+"_negative"] += v < 0
                totals[group+"_zero"] += v == 0
                if abs(v)>=10000:
                    totals["five_close"] += any(abs(abs(t)-abs(v))<=100 for t in xs)
                if row.neutral and strict_literals(text):
                    raise ValueError("visible number in neutral prefix")
            identity.update(json.dumps((asdict(row), ids, targets,
                            None if not returned else returned.features()),sort_keys=True).encode())
        if i+1 in (32, 80, 160, 256):
            for group in ("neutral", "neutral_zero"):
                if len(clocks[group]) != 4 or len(set(clocks[group].values())) != 1:
                    raise ValueError("clock availability shortcut")
            snapshots[i+1] = dict(sha256=identity.hexdigest(), rows=len(inputs), distinct=len(values),
                                  decompositions=sum(len(s)>1 for s in pairs.values()), counts=dict(totals),
                                  lengths={k:dict(v) for k,v in lengths.items()},
                                  clocks={k:dict(v) for k,v in clocks.items()})
        check()
    return dict(version=VERSION, blocked=len(forbidden), windows=snapshots)


def qualify(model, tokenizer, engine, check):
    """Differentiate the frozen objective at the retained state. Never apply a gradient."""
    import mlx.core as mx
    import mlx.nn as nn
    from cahokia.training.ii import objective
    from cahokia.eval.ii_readout_gradient import groups

    blocked, _ = exclusions(tokenizer, check)
    rows = examples(79, blocked)
    data = materialize(tokenizer,engine,rows)
    x, y, mask, clock, marker, payload, fields, sizes = data
    for i, row in enumerate(rows):
        p = marker[i].item()
        if row.neutral:
            pos = len(user_prompt_ids(tokenizer,row.neutral))
            target = encode_text(tokenizer,row.case.answer)+[5]
            if (p != pos or x[i,p].item()!=6 or mask[i,:p].any().item()
                    or y[i,p:p+len(target)].tolist()!=target or mx.sum(mask[i]).item()!=len(target) or fields[i].max().item()!=-1
                    or payload[i].tolist()!=verified(engine,row.case).features() or sizes[i].item()):
                raise ArithmeticError("incorrect neutral mask, execution or label")
    original = batch(tokenizer,engine,[row.case for row in rows])
    if any(not mx.array_equal(a[8:],b[8:]).item() for a,b in zip(original,data,strict=True)):
        raise ArithmeticError("changed integrated labels")
    scores = []
    for depth in (1, 2, 3):
        h,w = model.forward(x, depth, clock=clock, positions=marker, returns=payload)
        for base in (0,4):
            p = marker[base].item()
            for i in range(base+1,base+4):
                if (not mx.array_equal(x[i,:p+1],x[base,:p+1]).item()
                        or not mx.array_equal(clock[i],clock[base]).item()
                        or not mx.array_equal(payload[i,32:],payload[base,32:]).item()
                        or not mx.array_equal(h[i,:p],h[base,:p]).item()
                        or not mx.array_equal(w[i],w[base]).item()):
                    raise ArithmeticError("nonvalue difference or writer leak")
        loss, gradient = nn.value_and_grad(model,objective(model,depth))(*data)
        mx.eval(loss, gradient)
        full, named, _ = groups(model, gradient)
        if not (0 < loss.item() < float("inf") and 0 < full["norm"] < float("inf")
                and all(named[k]["norm"] for k in ("reader","writer"))):
            raise ArithmeticError("invalid candidate gradient")
        scores.append(dict(depth=depth, nll_plus_fields=loss.item(), norm=full["norm"],
                           reader=named["reader"]["norm"], writer=named["writer"]["norm"]))
        del gradient
        check()
    return dict(version=VERSION, batch=79, depths=scores, targets=mx.sum(mask).item(), fields=mx.sum(fields>=0).item())
