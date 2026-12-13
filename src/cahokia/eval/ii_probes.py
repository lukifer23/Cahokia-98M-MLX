"""Exploratory development only. Distinct from the transfer panel and every training generator."""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, replace

from cahokia.compute.integers import strict_literals
from cahokia.compute.program import literals
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import LENGTH, Clock, Event
from cahokia.data.tokenizer import encode_text

VERSION = "ii-binding-readout-v1"
SHA256 = "0a933bc6977da32b344177eacce90ca1ce4ea3c1287fe126b990c0f443c02446"


def frozen(tokenizer, engine):
    result = audit(tokenizer, engine)
    if result["sha256"] != SHA256 or result["longest"] > LENGTH:
        raise ValueError("exploratory panel or tokenizer changed")
    return result


def bindings():
    """All four questions after each assignment. Each key queries each operation equally often."""
    for index in range(8):
        rng = random.Random(f"{VERSION}/binding/{index}")
        a, b = rng.sample(range(3, 90), 2)
        a *= (-1)**index
        b *= (-1)**(index//2)
        keys = rng.sample("KLMN", 4)
        names = ("first", "second", "sum", "first minus second")
        for shift in range(4):
            rotated = keys[shift:]+keys[:shift]
            mapping = ", ".join(f"{k} means {name}" for k, name in zip(rotated, names, strict=True))
            for i, key in enumerate(rotated):
                answer = (a, b, a+b, a-b)[i]
                program = ((i, 0, 1),) if i >= 2 else ()
                for wording, prompt in enumerate((
                    f"Values in order are {a} and {b}. {mapping}. Report {key}.",
                    f"Given {a} then {b}, use this rule. {mapping}. Which number is {key}?",
                )):
                    yield (index, shift, key, wording), Event("binding", prompt, Clock(), str(answer), program)


def numbers():
    """Matched one-instruction returns. Values are checked against day-one support separately."""
    for i, x in enumerate((3, -5, 12, -21, 38, -44, 57, -79)):
        for family, y, z in (("adjacent", x, x+1), ("low_bit", x, x ^ (1 << (i%4))),
                             ("sign", x, -x), ("zero", 0, (-1)**i), ("equivalent", x, x)):
            a = 101+11*i+("adjacent", "low_bit", "sign", "zero", "equivalent").index(family)
            pair = []
            for j, value in enumerate((y, z)):
                reverse = j and family == "equivalent"
                left, right = (value-a, a) if reverse else (a, value-a)
                action = "second plus first" if reverse else "first plus second"
                prompt = f"First is {left}. Second is {right}. Return {action}."
                p = ((2, 1, 0),) if reverse else ((2, 0, 1),)
                pair.append(Event(family, prompt, Clock(), str(left+right), p))
            yield family, i, tuple(pair)


def audit(tokenizer, engine):
    digest = hashlib.sha256(VERSION.encode())
    longest = 0
    cues = defaultdict(Counter)
    calls = Counter()
    def add(key, case):
        nonlocal longest
        args = strict_literals(case.text)
        if args != literals(case.text):
            raise ValueError("unstable extraction")
        ids = user_prompt_ids(tokenizer, case.text)
        target = encode_text(tokenizer, case.answer)
        longest = max(longest, len(ids)+int(bool(case.program))+len(target))
        digest.update(json.dumps([key, asdict(case), case.clock.features(), ids, target],
                                 sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
        if case.program:
            out = engine.run(case.program, args)
            if out.status != "ok" or str(out.value) != case.answer:
                raise ArithmeticError("reference verification failed")
            return out
        if int(case.answer) not in args:
            raise ValueError("invalid direct answer")

    for key, case in bindings():
        add(key, case)
        bag = tuple(sorted(re.findall(r"[a-z]+", case.text.lower())))
        op = case.program[0][0] if case.program else 0
        cues[bag][op] += 1
        calls[op] += 1
    if any(x[0] != x[2]+x[3] or x[2] != x[3] for x in cues.values()):
        raise ValueError("bag of words predicts operation or call")
    pairs = Counter()
    for family, i, pair in numbers():
        a, b = [add((family, i, j), case) for j, case in enumerate(pair)]
        if (a.features()[32:] != b.features()[32:] or not all(-17860 <= x.value <= 17280 for x in (a, b))
                or (a.value == b.value) != (family == "equivalent")
                or (pair[0].program == pair[1].program) != (family != "equivalent")):
            raise ValueError("unmatched return intervention")
        pairs[family] += 1
    return dict(version=VERSION, sha256=digest.hexdigest(), longest=longest, binding_cases=calls.total(),
                binding_calls=calls[2]+calls[3], bag_best_call=sum(max(c[0], c[2]+c[3]) for c in cues.values()),
                bag_best_opcode=sum(max(c[2], c[3]) for c in cues.values()), return_pairs=pairs)


def digits(text, target):
    valid = re.fullmatch(r"-?(?:0|[1-9][0-9]*)", text) is not None and text != "-0"
    actual, reference = text.lstrip("-") if valid else "", target.lstrip("-")
    return dict(integer=int(valid), sign_errors=int(valid and text.startswith("-") != target.startswith("-")),
                matched_digits=sum(x == y for x, y in zip(actual, reference)), digits=max(len(actual), len(reference)))


def evaluate(model, tokenizer, engine, depth, guard):
    from cahokia.eval.ii import generate
    from cahokia.eval.ii_diagnostics import forced_answer, sequence_nll

    panel = frozen(tokenizer, engine)
    groups = defaultdict(Counter)
    prior = {}
    for key, case in bindings():
        row = generate(model, tokenizer, engine, case.text, case.clock, depth)
        metrics = groups["call" if case.program else "direct"]
        response = row["answer"], row["stop"]
        correct = response == (case.answer, "turn")
        called = row["program"] is not None
        verified = called and row["execution"]["status"] == "ok" and str(row["execution"]["value"]) == case.answer
        metrics.update(dict(n=1, called=int(called), exact=int(correct), verified_required=int(bool(case.program) and verified)))
        if key[-1]:
            other, exact = prior[key[:-1]]
            metrics.update(dict(pairs=1, invariant=int(other == response), both_exact=int(correct and exact)))
        else:
            prior[key[:-1]] = response, correct
        guard()
    reads = defaultdict(lambda: defaultdict(Counter))
    for family, i, pair in numbers():
        out = [engine.run(c.program, strict_literals(c.text)) for c in pair]
        natural = []
        for j, case in enumerate(pair):
            foil = pair[1-j].answer
            for condition in ("natural", "intervention"):
                if condition == "intervention" and foil == case.answer:
                    continue
                # Alter the value only. No execution record or training example is overwritten.
                result = out[j] if condition == "natural" else replace(out[j], value=out[1-j].value)
                metrics = reads[family][condition]
                info, response = forced_answer(model, tokenizer, case, depth, result)
                text, stop = response
                metrics.update(dict(n=1, exact=int(info["exact"]), echo=int(info["returned_value_echo"]),
                                    terminated=int(stop == "turn"), target_nll=info["nll"], targets=info["targets"],
                                    **digits(text, case.answer)))
                if foil != case.answer:
                    other, length = sequence_nll(model, tokenizer, replace(case, answer=foil), depth, result)
                    margin = other-info["nll"]
                    metrics.update(dict(foil_nll=other, foil_targets=length, prefer_reference=int(margin > 0),
                                        tie=int(margin == 0), log_odds_sum=margin))
                if condition == "natural":
                    natural.append(response)
                    if foil != case.answer:
                        baseline = margin
                else:
                    metrics.update(dict(changed=int(response != natural[-1]), margin_shift_sum=margin-baseline))
                guard()
        reads[family]["matched"].update(dict(n=1, changed=int(natural[0] != natural[1]),
                                            both_exact=int(all(r == (c.answer, "turn")
                                                           for r, c in zip(natural, pair, strict=True)))))
    return dict(panel=panel, depth=depth, binding=groups, readout=reads)
