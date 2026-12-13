"""Unregistered training-data candidate. No worker or cursor transition imports this module."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict

from cahokia.compute.integers import strict_literals
from cahokia.compute.program import literals
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import Clock, Event, LENGTH
from cahokia.data.tokenizer import encode_text
from cahokia.eval.ii_supervision import availability

VERSION = "ii-availability-candidate-v3"


def candidate(index):
    """Six clock-invariant pairs and two genuine temporal pairs. Index has no live cursor meaning."""
    if type(index) is not int or index < 0:
        raise ValueError("expected nonnegative candidate index")
    rng = random.Random(f"{VERSION}/train/{index}")
    span, parity = divmod(index, 2)
    # Cross order and availability separately within each alternating return schedule.
    block = random.Random(f"{VERSION}/balance/{span//4}/{parity}")
    utc, elapsed, tick = rng.randrange(1700000000, 1900000000), rng.randrange(600), rng.randrange(256)
    readings = [Clock(utc, elapsed, tick), Clock(utc, None, tick), Clock(None, elapsed, tick), Clock(event=tick)]
    block.shuffle(readings)
    rows = []
    for j, family in enumerate(("comparison", "serialization", "reduction")):
        first, second = rng.sample(("dawn", "dusk", "noon", "eve"), 2)
        if family == "comparison":
            a = rng.randint(-89, 89)
            b = a+(span%3-1)*rng.randint(1, 9)
            numbers, verb = (a, b), "sign of first minus second"
            result = (a > b)-(a < b)
            program = ((5, 0, 1),)
        elif family == "serialization":
            edge = (0, 10, 100, 8, 32, 64)[span%6]
            result = (edge+((span//6)%3-1))*(-1 if (span//18)%2 else 1)
            a = rng.randint(-79, 79)
            subtract = rng.randrange(2)
            b = a-result if subtract else result-a
            numbers, verb = (a, b), "first minus second" if subtract else "first plus second"
            program = ((3 if subtract else 2, 0, 1),)
        else:
            numbers = rng.sample(range(-60, 61), 2+span%8)
            minimum = (span//8)%2 == 0
            op, verb = (6, "least entry") if minimum else (7, "largest entry")
            program = ((op, 0, 1),)+tuple((op, 30+i, i) for i in range(2, len(numbers)))
            result = (min if minimum else max)(numbers)
        read = rng.randrange(2)
        instructions = [f"{first} means the {('first', 'second')[read]} entry", f"{second} means the {verb}"]
        if (span//2 + block.randrange(2)) % 2:
            instructions.reverse()
        text = "Ledger entries are "+" and ".join(map(str, numbers))+". "+". ".join(instructions)+"."
        options = [(first, numbers[read], ()), (second, result, program)]
        if (span + block.randrange(2)) % 2:
            options.reverse()
        for k, (name, value, tape) in enumerate(options):
            for clock in readings[2*k:2*k+2]:
                rows.append(Event(family, f"{text} Give {name} in digits.", clock, str(value), tape))
    threshold = rng.randrange(20, 576)
    a, b, distractor = rng.sample(range(-99, 100), 3)
    reverse = bool((span//2 + block.randrange(2)) % 2)
    rule = "at least" if reverse else "below"
    text = (f"Ignore fee {distractor}. Choose {a} if elapsed seconds are {rule} {threshold}, otherwise {b}. "
            "If elapsed time is missing say unknown.")
    for gap in (-1, 0, 1, None):
        age = threshold+gap if gap is not None else None
        value = "unknown" if age is None else str(a if ((age >= threshold) == reverse) else b)
        rows.append(Event("transition", text, Clock(utc if span%2 else None, age, tick), value))
    return tuple(rows)


def audit(tokenizer, engine, forbidden, batches=384):
    digest = hashlib.sha256(VERSION.encode())
    seen = set()
    clocks = defaultdict(Counter)
    families = Counter()
    comparison = defaultdict(Counter)
    directions = Counter()
    positions = defaultdict(Counter)
    joint = defaultdict(Counter)
    lengths = Counter()
    calls = duplicates = longest = 0
    for i in range(batches):
        group = candidate(i)
        if len(group) != 16:
            raise ValueError("wrong batch size")
        for j, c in enumerate(group):
            ids, targets = user_prompt_ids(tokenizer, c.text), encode_text(tokenizer, c.answer)
            if tuple(ids) in forbidden:
                raise ValueError("candidate overlaps a known development prompt")
            key = (tuple(ids), tuple(c.clock.features()))
            duplicates += key in seen
            seen.add(key)
            longest = max(longest, len(ids)+int(bool(c.program))+len(targets))
            values = strict_literals(c.text)
            if values != literals(c.text):
                raise ValueError("inconsistent operand extraction")
            if c.program:
                executed = engine.run(c.program, values)
                if executed.status != "ok" or str(executed.value) != c.answer:
                    raise ArithmeticError("unverified candidate")
                calls += 1
                lengths[len(c.program)] += 1
                if c.family == "comparison":
                    comparison[i%2][int(c.answer)] += 1
            if c.family == "transition":
                _, a, threshold, b = values
                age = c.clock.elapsed
                direction = "below" if "below" in c.text else "at_least"
                directions[direction] += 1
                selected = (age < threshold if direction == "below" else age >= threshold) if age is not None else None
                expected = "unknown" if selected is None else str(a if selected else b)
                if c.answer != expected:
                    raise ArithmeticError("bad timing reference")
            else:
                other = group[j ^ 1]
                if other.text != c.text or c.clock == other.clock or other.answer != c.answer or other.program != c.program:
                    raise ArithmeticError("unmatched nuisance pair")
                if c.answer == "unknown":
                    raise ValueError("invariant task depends on missing time")
                query = c.text.split(" Give ")[-1].split()[0]
                rules = c.text.split(". ")[1:3]
                slot, = [k for k, rule in enumerate(rules) if rule.startswith(query+" means")]
                positions[slot]["calls" if c.program else "direct"] += 1
                joint[f"{i%2}/{c.family}/{availability(c.clock)}/{slot}"]["calls" if c.program else "direct"] += 1
                if not c.program:
                    address = int("second entry" in rules[slot])
                    if str(values[address]) != c.answer:
                        raise ArithmeticError("bad lookup reference")
            family = "time" if c.family == "transition" else "invariant"
            clocks[family+"/"+availability(c.clock)].update(n=1, calls=int(bool(c.program)),
                                                             unknown=int(c.answer == "unknown"))
            families[c.family] += 1
            digest.update(json.dumps([asdict(c), ids, targets], sort_keys=True, allow_nan=False).encode())
    if longest > LENGTH:
        raise ValueError("candidate exceeds 128 positions")
    if batches % 8 == 0 and any(c["calls"] != c["direct"] for c in joint.values()):
        raise ValueError("confounded rule order or clock availability")
    return dict(version=VERSION, batches=batches, cases=families.total(), calls=calls, families=families,
                clocks=clocks, longest=longest, positions=positions, cmp_by_parity=comparison,
                directions=directions, lengths=lengths, duplicate_inputs=duplicates,
                joint_cells=len(joint), checked_development_prompts=len(forbidden), overlap=0, sha256=digest.hexdigest())
