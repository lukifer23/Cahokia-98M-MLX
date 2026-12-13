"""Development-only checks for generalizing beyond the demonstrated writer programs."""

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import asdict

from cahokia.compute.integers import strict_literals
from cahokia.compute.program import literals
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import BATCH, LENGTH, Clock, Event, event
from cahokia.data.tokenizer import encode_text

VERSION = "ii-program-transfer-v1"
FROZEN_SHA256 = "853741d56058a23a7911431595936a5bd10355365d98df4c185e064b38d74241"
FAMILIES = ("registers", "expired", "chain")
CONDITIONS = ("base", "edit", "implicit", "both")
OUTCOMES = ("call", "terminated", "canonical", "value", "exact", "joint", "supplied_canonical", "supplied_value")


def scenarios():
    """Keep numbers and clock fixed across an operation edit. Cross doubling notation separately."""
    for family in FAMILIES:
        for i in range(28):
            rng = random.Random(f"{VERSION}/{family}/{i}")
            threshold = rng.randrange(40, 560)
            age = threshold + (-9, -1, 0, 9)[i % 4]
            clock = Clock(rng.randrange(1700000000, 1900000000), age, rng.randrange(256))
            a, b, c = rng.sample(range(3, 99), 3)
            # Each sign occurs equally often on either side of the time threshold.
            a *= -1 if i % 2 else 1
            b *= -1 if (i + i // 4) % 2 else 1
            c *= -1 if (i + i // 2 + i // 8) % 2 else 1
            variants = {}
            if family == "registers":
                for label in CONDITIONS:
                    subtract = label in ("edit", "both")
                    implicit = label in ("implicit", "both")
                    verb = "Subtract" if subtract else "Add"
                    suffix = "Double the result." if implicit else "Multiply by 2."
                    prompt = f"Begin at {a}. {verb} {b}. {suffix}"
                    program = ((3 if subtract else 2, 0, 1), (4, 32, 35 if implicit else 2))
                    variants[label] = Event(family, prompt, clock, str(2 * (a-b if subtract else a+b)), program)
            elif family == "expired":
                initial = a if age < threshold else b
                for label, verb in (("base", "Add"), ("edit", "Subtract")):
                    prompt = f"Before second {threshold} the balance is {a}, otherwise {b}. {verb} {c}."
                    program = ((2 if label == "base" else 3, 1 if age < threshold else 2, 3),)
                    value = initial + c if label == "base" else initial - c
                    variants[label] = Event(family, prompt, clock, str(value), program)
            else:
                n = 2 + i // 4
                numbers = rng.sample(range(-50, 51), n)
                while sum(numbers) == min(numbers):
                    numbers = rng.sample(range(-50, 51), n)
                for label, op, word, fn in (("base", 2, "sum", sum), ("edit", 6, "minimum", min)):
                    prompt = f"Find the {word} of " + ", ".join(map(str, numbers)) + "."
                    program = ((1, 0, 32),) + tuple((op, 31+j, j) for j in range(1, n))
                    variants[label] = Event(family, prompt, clock, str(fn(numbers)), program)
            yield variants


def identity(tokenizer, engine):
    digest = hashlib.sha256(VERSION.encode())
    seen = set()
    longest = 0
    for index, variants in enumerate(scenarios(), 1):
        for label, case in variants.items():
            inputs = strict_literals(case.text)
            if inputs != literals(case.text) or case.text in seen:
                raise ValueError("ambiguous or repeated transfer prompt")
            seen.add(case.text)
            result = engine.run(case.program, inputs)
            if result.status != "ok" or str(result.value) != case.answer:
                raise ArithmeticError("transfer reference differs from execution")
            ids = user_prompt_ids(tokenizer, case.text)
            targets = encode_text(tokenizer, case.answer)
            longest = max(longest, len(ids) + 1 + len(targets))
            digest.update(json.dumps([index, label, asdict(case), case.clock.features(), ids, targets],
                                     sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    if longest > LENGTH:
        raise ValueError("transfer panel exceeds event capacity")
    if digest.hexdigest() != FROZEN_SHA256:
        raise ValueError("changed program transfer panel or tokenizer")
    return dict(scenarios=index, cases=len(seen), max_length=longest, sha256=digest.hexdigest())


def labels(program):
    """Positive labels by instruction slot and head, including supervised HALT."""
    for slot, (op, left, right) in enumerate(program):
        yield slot, 0, op
        yield slot, 1, left
        if op != 1:
            yield slot, 2, right
    if 0 < len(program) < 8:
        yield len(program), 0, 0


def coverage(rows, tokenizer, engine):
    """Recreate the consumed batches, including repeated opening steps. No optimizer or model."""
    tapes = defaultdict(set)
    positive = set()
    fields = targets = 0
    distinct = programmed = last_new = 0
    programs = set()
    for row in rows:
        if row["stream"] == "text":
            continue
        if row["stream"] == "mastery" and distinct <= BATCH:
            start = 0
        elif row["stream"] == "events" and BATCH * (1 + row["cursor"]) == distinct:
            start = distinct
        else:
            raise ValueError("noncontiguous procedural examples")
        previous, distinct = distinct, start + BATCH
        nf = nt = 0
        if "required_calls" in row:
            from cahokia.data.ii_mix import mixed_batch
            from cahokia.data.ii_places import START as origin, verified_batch
            factory = verified_batch if start - BATCH >= origin else mixed_batch
            group = factory(start - BATCH, tokenizer, engine)
            cases = group.cases
            if ((group.longest, group.rejected_pairs, sum(bool(c.program) for c in cases)) !=
                    (row["longest"], row["rejected_pairs"], row["required_calls"])
                    or row["predicted_programs"] != bool(row["cursor"] % 2)):
                raise ValueError("mixed curriculum receipt mismatch")
        else:
            cases = (event("train", i) for i in range(start, distinct))
        for i, case in enumerate(cases, start):
            nt += len(encode_text(tokenizer, case.answer)) + 1 + int(bool(case.program))
            if case.program:
                if i >= previous:
                    executed = engine.run(case.program, literals(case.text))
                    if executed.status != "ok" or str(executed.value) != case.answer:
                        raise ArithmeticError(f"unverified training program at index {i}")
                    programmed += 1
                if case.program not in programs:
                    last_new = row["update"]
                    programs.add(case.program)
                tapes[case.family].add(case.program)
                for field in labels(case.program):
                    positive.add(field)
                    nf += 1
        if (nf, nt) != (row["program_fields"], row["useful_targets"]):
            raise ValueError(f"procedural supervision mismatch at update {row['update']}")
        fields += nf
        targets += nt
    sequences = {tuple(ins[0] for ins in tape) for tape in programs}

    def support(cases):
        return dict(cases=len(cases), same_family=sum(c.program in tapes[c.family] for c in cases),
                    any_family=sum(c.program in programs for c in cases),
                    op_sequence=sum(tuple(ins[0] for ins in c.program) in sequences for c in cases),
                    all_fields=sum(positive.issuperset(labels(c.program)) for c in cases))

    original = defaultdict(list)
    for i in range(32):
        case = event("development", i)
        if case.program:
            original[case.family].append(case)
    pairs = defaultdict(lambda: defaultdict(list))
    for variants in scenarios():
        for label, case in variants.items():
            pairs[case.family][label].append(case)
    return dict(distinct_indices=distinct, verified_program_indices=programmed, last_new_program_update=last_new,
                supervised_fields=fields, assistant_targets=targets,
                distinct_programs=len(programs), original={k: support(v) for k, v in original.items()},
                panel=identity(tokenizer, engine),
                transfer={k: {label: support(v) for label, v in group.items()} for k, group in pairs.items()})


def score(case, result, supplied, execution):
    """Every condition has a required call. Misses remain in all autonomous denominators."""
    ended = result["stop"] == "turn"
    exact = ended and result["answer"] == case.answer
    observed = result["execution"]
    value = observed is not None and observed["status"] == "ok" and str(observed["value"]) == case.answer
    return dict(call=result["program"] is not None, terminated=ended, canonical=result["program"] == case.program,
                value=value, exact=exact, joint=value and exact, supplied_canonical=supplied == case.program,
                supplied_value=execution.status == "ok" and str(execution.value) == case.answer)


def metrics(family):
    for label in CONDITIONS if family == "registers" else CONDITIONS[:2]:
        for field in OUTCOMES:
            yield f"{label}_{field}"
    for field in ("value", "exact", "supplied_value"):
        yield f"paired_{field}"
        yield f"delta_{field}"
        if family == "registers":
            yield f"implicit_delta_{field}"


def contrast(results):
    row = {f"{label}_{k}": v for label, obs in results.items() for k, v in obs.items()}
    for field in ("value", "exact", "supplied_value"):
        base, edit = results["base"][field], results["edit"][field]
        row[f"paired_{field}"] = base and edit
        row[f"delta_{field}"] = edit - base
        if "implicit" in results:
            row[f"implicit_delta_{field}"] = (results["implicit"][field] + results["both"][field] - base - edit) / 2
    return row


def scenario_id(index, variants):
    payload = [FROZEN_SHA256, index, [(label, asdict(case)) for label, case in variants.items()]]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def evaluate(model, tokenizer, engine, depth, guard):
    from cahokia.eval.ii import generate
    from cahokia.eval.ii_diagnostics import forced_answer, selected_program
    from cahokia.eval.temporal import summarize

    header = identity(tokenizer, engine)
    groups = {k: [] for k in FAMILIES}
    records = []
    for index, variants in enumerate(scenarios()):
        results = {}
        cases = {}
        for label, case in variants.items():
            result = generate(model, tokenizer, engine, case.text, case.clock, depth)
            losses = []
            supplied, execution = selected_program(model, tokenizer, engine, case, depth,
                                                    strict_literals(case.text), losses=losses)
            results[label] = score(case, result, supplied, execution)
            _, (answer, stop) = forced_answer(model, tokenizer, case, depth, execution)
            cases[label] = dict(program=result["program"], answer=result["answer"], stop=result["stop"], field_nll=losses,
                                supplied=supplied, supplied_answer=answer, supplied_stop=stop)
            guard()
        records.append(dict(identity=scenario_id(index, variants), cases=cases))
        groups[variants["base"].family].append(contrast(results))
    return dict(**header, depth=depth, scenario_metrics=groups, records=records,
                families={k: summarize(rows, seed=VERSION) for k, rows in groups.items()})
