"""Development-only temporal counterfactuals. Never call the reserved generator."""

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, replace
from itertools import product
from statistics import mean

from cahokia.compute.integers import strict_literals
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import Clock, Event
from cahokia.data.tokenizer import encode_text

VERSION = "ii-temporal-development-v2"
FROZEN_SHA256 = "216f70760f3be5effd1c1927c5d5f81e79cd6120d028c853a4aaf919f0743954"
RANGES = ((20, 89), (120, 280), (391, 569))
OFFSETS = {"early": -16, "near": -2, "before": -1, "equal": 0, "after": 1, "late": 16}
PAIRS = (("before", "equal"), ("early", "late"), ("near", "after"))
NUISANCE = (("before", "utc_before"), ("equal", "utc_equal"),
            ("before", "event_before"), ("equal", "event_equal"))


@dataclass(frozen=True)
class Scenario:
    number: int
    threshold: int
    variants: dict


def scenarios():
    # Full factorial within each family. The crossed factors never depend on elapsed time.
    for i, (family, bounds, reverse, first, subtract, negative) in enumerate(product(
            ("clock", "records"), RANGES, range(2), range(2), range(2), range(2))):
        rng = random.Random(f"{VERSION}/{i}")
        threshold = rng.randint(*bounds)
        base = Clock(rng.randrange(1700000000, 1900000000), None, rng.randrange(256))
        # Counterbalance the queried name independently of record position.
        reef = first if family == "clock" else reverse ^ subtract ^ negative
        other = "reed" if reef else "reef"
        key = "reef" if reef else "reed"
        direction = "at least" if reverse else "less than"
        if family == "clock":
            # Four distinct lexical forms per direction.
            item = ("entry", "permit", "lease", "offer")[2*subtract+negative]
            text = (f"Is elapsed time for the {key} {item} {direction} {threshold} seconds? "
                    "Answer yes or no. If elapsed time is missing answer unknown.")
        else:
            a, b, c, d = rng.sample(range(24, 98), 4)
            sign = -1 if negative else 1
            amount = (-1 if reverse ^ first else 1) * rng.randint(1, 17)
            target = (f"{key} {sign*a} then {-sign*b}")
            distractor = f"{other} {-sign*c} then {sign*d}"
            records = (target, distractor) if first else (distractor, target)
            operation = "subtract" if subtract else "add"
            text = (f"Use the first value in each record when elapsed seconds are {direction} "
                    f"{threshold}, else the second. {records[0]}. {records[1]}. "
                    f"Take {key} and {operation} {amount}. Return the integer or unknown if time is missing.")
            inputs = strict_literals(text)
            if len(inputs) != 6:
                raise ValueError("unexpected record grammar")
        variants = {"missing": Event(family, text, base, "unknown")}
        for label, offset in OFFSETS.items():
            age = threshold + offset
            use_first = age >= threshold if reverse else age < threshold
            program = ()
            if family == "clock":
                answer = "yes" if use_first else "no"
            else:
                selected = sign*a if use_first else -sign*b
                answer = str(selected - amount if subtract else selected + amount)
                source = (1 if first else 3) + int(not use_first)
                program = ((3 if subtract else 2, source, 5),)
            variants[label] = Event(family, text, replace(base, elapsed=age), answer, program)
        for ref, label in NUISANCE:
            case = variants[ref]
            change = ({"utc": base.utc + 21600} if label.startswith("utc")
                      else {"event": (base.event + 39) % 256})
            variants[label] = replace(case, clock=replace(case.clock, **change))
        yield Scenario(i, threshold, variants)


def identity(tokenizer, engine):
    """Hash the exact UTF-8 inputs, controls, clocks, gold programs and targets in order."""
    h = hashlib.sha256(VERSION.encode())
    count = longest = 0
    seen = set()
    for scenario in scenarios():
        cases = scenario.variants
        reference = cases["equal"]
        if reference.text in seen:
            raise ValueError("repeated temporal scenario")
        seen.add(reference.text)
        ids = user_prompt_ids(tokenizer, reference.text)
        for label, case in cases.items():
            if case.text != reference.text or user_prompt_ids(tokenizer, case.text) != ids:
                raise ValueError("text changed within a time scenario")
            if case.program:
                result = engine.run(case.program, strict_literals(case.text))
                if result.status != "ok" or str(result.value) != case.answer:
                    raise ValueError("incorrect temporal program")
            answer = encode_text(tokenizer, case.answer)
            longest = max(longest, len(ids) + len(answer) + int(bool(case.program)))
            h.update(json.dumps([scenario.number, label, asdict(case), case.clock.features(), ids, answer],
                                sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
            count += 1
    if longest > 128:
        raise ValueError("temporal case exceeds protocol length")
    if h.hexdigest() != FROZEN_SHA256:
        raise ValueError(f"temporal panel or tokenizer changed: {h.hexdigest()}")
    return dict(protocol=VERSION, sha256=h.hexdigest(), scenarios=len(seen), cases=count, max_length=longest)


def grade(scenario, predictions):
    """Predictions map labels to (terminated answer or None, autonomous program or None)."""
    cases = scenario.variants
    if predictions.keys() != cases.keys():
        raise ValueError("incomplete temporal observations")
    answer = {k: p[0] or None for k, p in predictions.items()}
    hit = {k: v == cases[k].answer for k, v in answer.items()}
    valid = lambda a, b: answer[a] is not None and answer[b] is not None
    moved = lambda a, b: valid(a, b) and answer[a] != answer[b]
    both = lambda a, b: hit[a] and hit[b]
    result = {
        "individual": mean(hit.values()), "core": mean(hit[k] for k in OFFSETS),
        "matched": mean(both(a, b) for a, b in PAIRS),
        "correct_transition": both("before", "equal"),
        "incorrect_transition": moved("before", "equal") and not both("before", "equal"),
        "unchanged_or_invalid": not moved("before", "equal"),
        "irrelevant_invariance": mean(valid(a, b) and answer[a] == answer[b] for a, b in NUISANCE),
        "irrelevant_both_correct": mean(both(a, b) for a, b in NUISANCE),
        "boundary": mean(hit[k] for k in ("before", "equal", "after")),
        "equal": hit["equal"], "missing": hit["missing"],
    }
    required = [k for k, c in cases.items() if c.program]
    if required:
        result["operand_selection"] = mean(
            bool(predictions[k][1]) and predictions[k][1][0][1:] == cases[k].program[0][1:]
            for k in required)
    return result


def summarize(rows, draws=2000, *, seed=VERSION):
    """Percentile interval resampling whole scenarios, never treating variants as independent."""
    if not rows or any(r.keys() != rows[0].keys() for r in rows):
        raise ValueError("expected one family with complete paired observations")
    rng = random.Random(seed)
    n = len(rows)
    indices = [rng.choices(range(n), k=n) for _ in range(draws)]
    output = {"scenarios": n}
    for key in rows[0]:
        values = [float(row[key]) for row in rows]
        sample = sorted(sum(values[i] for i in draw) / n for draw in indices)
        output[key] = [mean(values), sample[int(.025*draws)], sample[int(.975*draws)]]
    return output


def shortcuts():
    """Prompt-only choices may know the rule and operands, but never the elapsed value."""
    groups = {}
    # In-sample best constant per family, including missing readings. Break ties lexically.
    counts = {"clock": Counter(), "records": Counter()}
    for scenario in scenarios():
        for case in scenario.variants.values():
            counts[case.family][case.answer] += 1
    majorities = {key: min(c, key=lambda a: (-c[a], a)) for key, c in counts.items()}
    for s in scenarios():
        cases = s.variants
        family = cases["equal"].family
        text = cases["equal"].text
        numbers = strict_literals(text)
        for label in ("constant", "first", "threshold", "availability", "majority"):
            # Give the heuristic exact arithmetic and entity binding. Supply no age.
            choose = (numbers[0] >= 300) != ("at least" in text) if label == "threshold" else True
            fixed = ("yes" if family == "clock" else "0", None)
            if label == "majority":
                fixed = (majorities[family], None)
            if label in ("first", "threshold"):
                if family == "clock":
                    fixed = ("yes" if choose else "no", None)
                else:
                    key = text.split("Take ")[1].split()[0]
                    src = (1 if text.split(". ")[1].startswith(key) else 3) + int(not choose)
                    minus = "subtract" in text
                    value = numbers[src] + (-numbers[5] if minus else numbers[5])
                    fixed = (str(value), ((3 if minus else 2, src, 5),))
            preds = {k: (("unknown", None) if k == "missing" and label not in ("constant", "majority") else fixed)
                     for k in cases}
            groups.setdefault((family, label), []).append(grade(s, preds))
    return {family: {name: summarize(rows) for (f, name), rows in groups.items() if f == family}
            for family in ("clock", "records")}


def evaluate(model, tokenizer, engine, depth, guard):
    from cahokia.eval.ii import generate

    header = identity(tokenizer, engine)
    groups = {"clock": [], "records": []}
    for scenario in scenarios():
        predictions = {}
        for label, case in scenario.variants.items():
            result = generate(model, tokenizer, engine, case.text, case.clock, depth)
            answer = result["answer"] if result["stop"] == "turn" else None
            predictions[label] = (answer, result["program"])
        group = scenario.variants["equal"].family
        groups[group].append(grade(scenario, predictions))
        guard()
    return {**header, "depth": depth, "families": {key: summarize(v) for key, v in groups.items()},
            "scenario_metrics": groups}
