"""Exploratory development panels. Never sampled by a training worker."""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from itertools import product

from cahokia.compute.integers import strict_literals
from cahokia.compute.program import literals
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import Clock, Event, LENGTH, event
from cahokia.data.tokenizer import encode_text
from cahokia.eval import ii_probes
from cahokia.eval.ii_supervision import availability, vector

VERSION = "ii-crossed-reader-v1"
FROZEN = "fe8957333cc74514150c96e1763613da6e7d418eedca1afe65bf9106ac98b980"
OBJECTIVE_START = 16_384
ROOTS = (3, -5, 12, -21, 38, -44, 57, -79)


def clocks(i):
    rng = random.Random(f"{VERSION}/clock/{i}")
    base = Clock(rng.randrange(1700000000, 1900000000), rng.randrange(600), 0 if i < 2 else rng.randrange(1, 256))
    return base, replace(base, elapsed=None), replace(base, utc=None), Clock(event=base.event)


def crossed():
    """Counterbalance the position of the queried name. Direct reads vary only the distractor range."""
    for i, value in enumerate(ROOTS):
        for family, extended, paraphrase in product(("add", "lookup"), range(2), range(2)):
            if family == "add":
                shift = (130+i if extended else 9+i)*(-1 if value < 0 else 1)
                a, b = value+shift, -shift
                template = "Compute add for {} and {}. Give digits." if not paraphrase else "How much is {} plus {}?"
                text = template.format(a, b)
                program = ((2, 0, 1),)
            else:
                distractor = (145 if extended else 11)+i
                left, right = (distractor, value) if i % 4 in (1, 2) else (value, distractor)
                key = "larch" if left == value else "beech"
                text = (f"larch holds {left}. beech holds {right}. What does {key} hold?" if not paraphrase
                        else f"Stored under larch is {left}, under beech is {right}. Read {key}.")
                program = ()
            yield (i, family, extended, paraphrase), tuple(Event(family, text, clock, str(value), program)
                                                          for clock in clocks(i))


def rotations():
    """Key order and meaning order rotate independently in each root. Query every key."""
    for i in range(4):
        rng = random.Random(f"{VERSION}/positions/{i}")
        a, b = rng.sample(range(4, 60), 2)
        a *= (-1)**i
        b *= (-1)**(i//2)
        keys = rng.sample("QRST", 4)
        meanings = ("first", "second", "sum", "first minus second")
        for k, m, pos in product(range(4), repeat=3):
            mapping = ", ".join(f"{keys[(j+k)%4]} means {meanings[(j+m)%4]}" for j in range(4))
            key, role = keys[(pos+k)%4], (pos+m)%4
            answer = (a, b, a+b, a-b)[role]
            text = f"Values in order are {a} and {b}. {mapping}. Report {key}."
            c = Event("rotation", text, clocks(i)[0], str(answer), ((role, 0, 1),) if role >= 2 else ())
            yield (i, k, m, pos), c


def position_baseline(cases):
    cells = defaultdict(Counter)
    for case in cases:
        keys = re.findall(r"\b([A-Z]) means\b", case.text)
        query, = re.findall(r"\b([A-Z])[.?]$", case.text)
        cells[keys.index(query)][case.program[0][0] if case.program else 0] += 1
    return dict(n=sum(c.total() for c in cells.values()), calls=sum(c[2]+c[3] for c in cells.values()),
                best_call=sum(max(c[0], c[2]+c[3]) for c in cells.values()),
                best_opcode=sum(max(c[2], c[3]) for c in cells.values()), by_position=cells)


def calculation(a, b, op, clock, *, load=False):
    action = "add" if op == 2 else "sub"
    if load:
        text = f"Load {a}. Then add {b}."
        p = ((1, 0, 32), (2, 32, 1))
    else:
        text = f"Report {action} for {a} and {b}."
        p = ((op, 0, 1),)
    return Event("number", text, clock, str(a+b if op == 2 else a-b), p)


def contrasts():
    """The third case always provides an independently verifiable foil, even for equal-value pairs."""
    for i, v in enumerate(ROOTS):
        sign = -1 if v < 0 else 1
        clock = clocks(i)[0]
        dec, binary = 10**(1+(i//2)%2), 2**(2+i//2)
        for j, (name, x, y) in enumerate((
                ("adjacent", v, v+1), ("low_bit", v, v ^ (1 << (1+i%3))),
                ("opposite", v, -v), ("same_sign", v, v+sign*17),
                ("zero", 0, sign), ("decimal", sign*(dec-1), sign*dec),
                ("binary", sign*(binary-1), sign*binary),
                ("equivalent", v, v), ("opcode", v, v), ("length", v, v))):
            left = sign*(20+i+j)
            if left in (x, y) or 2*left == x:
                left += 7*sign
            a = calculation(left, x-left, 2, clock)
            if name == "equivalent":
                b = calculation(x-left, left, 2, clock)
                b = replace(b, text=b.text.replace("Report add", "Report the sum in reverse order"),
                            program=((2, 1, 0),))
            elif name == "opcode":
                b = calculation(left, left-y, 3, clock)
            else:
                b = calculation(left, y-left, 2, clock, load=name == "length")
            foil = b if x != y else calculation(left, x+1-left, 2, clock)
            yield (name, i), (a, b, foil)


def development_batches():
    for start in (OBJECTIVE_START, OBJECTIVE_START+16):
        yield start, tuple(event("development", j) for j in range(start, start+16))


def checked(case, engine):
    args = strict_literals(case.text)
    if args != literals(case.text):
        raise ValueError("operand grammar mismatch")
    if not case.program:
        return None
    out = engine.run(case.program, args)
    if out.status != "ok" or str(out.value) != case.answer:
        raise ArithmeticError("independent verification failed")
    return out


def identity(tokenizer, engine):
    digest = hashlib.sha256(VERSION.encode())
    lengths = []
    def add(label, case):
        out = checked(case, engine)
        ids, target = user_prompt_ids(tokenizer, case.text), encode_text(tokenizer, case.answer)
        lengths.append(len(ids)+int(bool(case.program))+len(target))
        features = vector(out) if out else None
        data = [label, asdict(case), case.clock.features(), ids, target, features]
        digest.update(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
        return features

    cells = {}
    for key, group in crossed():
        i, family, extended, _ = key
        if {availability(c.clock) for c in group} != {"both", "neither", "utc", "elapsed"}:
            raise ValueError("missing clock condition")
        for c in group:
            args = literals(c.text)
            if (max(map(abs, args)) > 99) != bool(extended) or (not c.program and int(c.answer) not in args):
                raise ValueError("bad operand contrast")
            signature = add(key, c), encode_text(tokenizer, c.answer)
            if cells.setdefault((i, family), signature) != signature or c.text != group[0].text:
                raise ValueError("return, target or prompt changed")
    for key, case in rotations():
        add(key, case)
    for key, group in contrasts():
        a, b, _ = [add((key, j), c) for j, c in enumerate(group)]
        name, i = key
        if (a[32:] != b[32:]) != (name in ("opcode", "length")):
            raise ValueError("metadata confound")
        if (a[:32] == b[:32]) != (name in ("opcode", "length", "equivalent")):
            raise ValueError("value confound")
    for start, group in development_batches():
        for i, c in enumerate(group):
            add((start, i), c)
    if max(lengths) > LENGTH:
        raise ValueError("oversized exploratory example")
    if digest.hexdigest() != FROZEN:
        raise ValueError("changed crossed panel or tokenizer")
    return dict(version=VERSION, sha256=digest.hexdigest(), longest=max(lengths),
                crossed=sum(len(g) for _, g in crossed()), pairs=sum(1 for _ in contrasts()),
                original=position_baseline(c for _, c in ii_probes.bindings()),
                rotated=position_baseline(c for _, c in rotations()))


def response_metrics(info, text, case, out, foil_loss, foil_length):
    target = case.answer
    quality = ii_probes.digits(text, target)
    error = abs(abs(int(text))-abs(int(target))) if quality["integer"] else 0
    margin = foil_loss-info["nll"]
    return dict(n=1, exact=int(info["exact"]), terminated=int(info["stop"] == "turn"),
                echoed=int(info["returned_value_echo"]), magnitude_error_sum=error,
                digits_value_match=int(text == str(out.value)), nll=info["nll"], tokens=info["targets"],
                foil_nll=foil_loss, foil_tokens=foil_length, margin=margin,
                prefer_target=int(margin > 0), ties=int(margin == 0), **quality)


def evaluate(model, tokenizer, engine, depth, check):
    """Paired contrasts on one loaded checkpoint. Keep greedy and supplied conditions separate."""
    import mlx.core as mx
    from cahokia.eval.ii import generate
    from cahokia.eval.ii_diagnostics import forced_answer, sequence_nll

    panel = identity(tokenizer, engine)
    cells, rotation, interventions = (defaultdict(Counter) for _ in range(3))

    def greedy(c):
        row = generate(model, tokenizer, engine, c.text, c.clock, depth)
        response = row["answer"], row["stop"]
        called = row["program"] is not None
        valid = called and row["execution"]["status"] == "ok"
        return response, dict(n=1, called=int(called), terminated=int(row["stop"] == "turn"),
                              exact=int(response == (c.answer, "turn")),
                              correct_program_value=int(bool(c.program) and valid and str(row["execution"]["value"]) == c.answer))

    for key, group in crossed():
        _, family, extended, paraphrase = key
        for j, c in enumerate(group):
            cell = cells[f"{family}/{extended}/{paraphrase}/{availability(c.clock)}"]
            response, counts = greedy(c)
            if not j:
                baseline, reference = response, counts["exact"]
            cell.update(counts)
            cell.update(changed=int(response != baseline), improved=int(counts["exact"] > reference),
                        regressed=int(counts["exact"] < reference))
            if c.program:
                out = checked(c, engine)
                info, generated = forced_answer(model, tokenizer, c, depth, out)
                if not j:
                    supplied, nll = generated, info["nll"]
                cell.update(supplied_changed=int(supplied != generated), supplied_exact=int(info["exact"]),
                            supplied_nll=info["nll"], supplied_delta=info["nll"]-nll, supplied_targets=info["targets"])
            else:
                ids = user_prompt_ids(tokenizer, c.text)
                labels = encode_text(tokenizer, c.answer)+[5]
                logits = model(mx.array([ids+labels[:-1]]), depth, clock=mx.array([c.clock.features()]))
                loss = mx.sum(mx.fast.cross_entropy(logits[:, len(ids)-1:], mx.array([labels]))).item()
                if not j:
                    direct_nll = loss
                cell.update(direct_nll=loss, direct_delta=loss-direct_nll, direct_targets=len(labels))
            check()
    for (_, _, shift, _), case in rotations():
        _, metrics = greedy(case)
        rotation[f"{shift}/{int(bool(case.program))}"].update(metrics)
        check()
    for (name, _), triple in contrasts():
        a, b, foil = triple
        outputs = [checked(c, engine) for c in triple]
        responses = []
        for j, c in enumerate((a, b)):
            reference, partner = outputs[j], outputs[1-j]
            alternative = foil if a.answer == b.answer else (a, b)[1-j]
            if alternative.answer == c.answer:
                raise ValueError("matched foil did not change")
            conditions = [("natural", reference)]
            if name in ("length", "opcode"):
                conditions.append(("metadata", partner))
            elif name != "equivalent":
                conditions.append(("value", replace(reference, value=partner.value)))
            if name == "adjacent":
                # Deliberately contradictory encoding. Preserve bits and change only the one-hot status.
                conditions.append(("status", replace(reference, status="unavailable")))
            for label, result in conditions:
                info, (text, stop) = forced_answer(model, tokenizer, c, depth, result)
                other, length = sequence_nll(model, tokenizer, replace(c, answer=alternative.answer), depth, result)
                metrics = response_metrics(info, text, c, result, other, length)
                cell = interventions[name+"/"+label]
                cell.update(metrics)
                if label == "natural":
                    natural = text, stop
                    margin = metrics["margin"]
                    responses.append(natural)
                else:
                    cell.update(changed=int(natural != (text, stop)), shift=metrics["margin"]-margin)
                check()
        interventions[name+"/pair"].update(n=1, changed=int(responses[0] != responses[1]),
                                          both_exact=int(responses == [(a.answer, "turn"), (b.answer, "turn")]))
    return dict(sha256=panel["sha256"], depth=depth, cells=cells, rotation=rotation, contrasts=interventions)
