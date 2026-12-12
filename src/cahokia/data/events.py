"""Deterministic, private event curriculum for Cahokia II. No stored answers in the checkout."""

import hashlib
import math
import random
from dataclasses import dataclass

from cahokia.compute.program import OPS, literals
from cahokia.data.chat import user_prompt_ids
from cahokia.data.tokenizer import encode_text

SCHEMA = "cahokia-ii-events-v1"
FAMILIES = ("arithmetic", "registers", "expired", "binding", "lookup", "clock", "conditional", "chain")
BATCH = 16
LENGTH = 128


@dataclass(frozen=True)
class Clock:
    utc: float | None = None
    elapsed: float | None = None
    event: int = 0

    def features(self):
        if type(self.event) is not int or not 0 <= self.event < 2**32:
            raise ValueError("invalid event index")
        if any(t is not None and not math.isfinite(t) for t in (self.utc, self.elapsed)):
            raise ValueError("nonfinite time")
        if self.elapsed is not None and self.elapsed < 0:
            raise ValueError("elapsed time is negative")

        def phase(value, period):
            if value is None:
                return [0., 0.]
            radians = math.tau * ((value % period) / period)
            return [math.sin(radians), math.cos(radians)]

        age = self.elapsed or 0
        return [float(self.utc is not None), *phase(self.utc, 86400), *phase(self.utc, 604800),
                float(self.elapsed is not None), math.log1p(min(age, 86400)) / math.log1p(86400),
                min(age, 3600) / 3600, *phase(self.event, 16), *phase(self.event, 256)]


@dataclass(frozen=True)
class Event:
    family: str
    text: str
    clock: Clock
    answer: str
    program: tuple = ()


def rng_for(*fields):
    seed = hashlib.sha256(repr((SCHEMA, *fields)).encode()).digest()
    return random.Random(seed)


def event(split, index):
    if split not in ("train", "development") or index < 0:
        raise ValueError("invalid event source")
    rng = rng_for(split, index)
    dev = split == "development"
    family = FAMILIES[index % len(FAMILIES)]
    # Distinct name pools, templates and seed spaces. Never read the campaign holdout.
    names = ("maple", "fir", "spruce", "birch") if dev else ("elm", "oak", "ash", "pine")
    name, other = rng.sample(names, 2)
    a, b, c = rng.sample(range(-99, 100), 3)
    age = rng.randrange(600)
    clock = Clock(rng.randrange(1_700_000_000, 1_900_000_000), age, rng.randrange(256))
    program = ()
    if family == "arithmetic":
        op = rng.randrange(2, 8)
        text = (f"Return the result of {OPS[op]} on {a} then {b}." if dev
                else f"Compute {OPS[op]} for {a} and {b}.")
        value = (a+b, a-b, a*b, (a>b)-(a<b), min(a,b), max(a,b))[op-2]
        program = ((op, 0, 1),)
    elif family == "registers":
        text = (f"Start at {a}. Remove {b}. Double it." if dev
                else f"Start at {a}. Add {b}. Multiply by {c}.")
        value = (a-b)*2 if dev else (a+b)*c
        program = ((3, 0, 1), (4, 32, 35)) if dev else ((2, 0, 1), (4, 32, 2))
    elif family == "expired":
        limit = rng.randrange(1, 600)
        text = (f"Before second {limit} use {a}, otherwise {b}. Subtract {c}." if dev
                else f"Until second {limit} use {a}, from then use {b}. Add {c}.")
        value = (a if age < limit else b) + (-c if dev else c)
        program = ((3 if dev else 2, 1 if age < limit else 2, 3),)
    elif family == "binding":
        text = (f"Set {name} to {a}, {other} to {b}. Replace {name} with {c}. Read {name}." if dev
                else f"{name} = {a}\n{other} = {b}\n{name} = {c}\nprint({name})")
        value = c
    elif family == "lookup":
        key = rng.choice([name, other])
        text = (f"In the table {name}: {a}, {other}: {b}, fetch {key}." if dev
                else f"{name} holds {a}. {other} holds {b}. What does {key} hold?")
        value = a if key == name else b
    elif family == "clock":
        limit = rng.randrange(1, 600)
        text = (f"Does this pass remain valid before {limit} seconds? Answer yes or no." if dev
                else f"Is elapsed time below {limit} seconds? Answer yes or no.")
        if rng.randrange(6) == 0:
            clock = Clock(event=clock.event)
        value = "unknown" if clock.elapsed is None else ("yes" if age < limit else "no")
    elif family == "conditional":
        text = (f"Select {a} if {b} is positive. Otherwise select {c}." if dev
                else f"print({a} if {b} > 0 else {c})")
        value = a if b > 0 else c
    else:
        n = rng.randint(2, 8)
        numbers = rng.sample(range(-50, 51), n)
        action = "minimum" if dev else "sum"
        text = f"Return the {action} of " + ", ".join(map(str, numbers)) + "."
        value = min(numbers) if dev else sum(numbers)
        program = ((1, 0, 32),) + tuple((6 if dev else 2, 31+i, i) for i in range(1, n))
    return Event(family, text, clock, str(value), program)


def batch(tokenizer, engine, cases):
    """Each independent example has one marker at most. Mask prompt, padding and unused fields."""
    import mlx.core as mx

    inputs, targets, masks, clocks, positions, results, labels, counts = ([] for _ in range(8))
    for case in cases:
        prompt = user_prompt_ids(tokenizer, case.text)
        answer = encode_text(tokenizer, case.answer) + [5]
        tape = []
        result = [0.] * 48
        values = literals(case.text) if case.program else ()
        if case.program:
            verified = engine.run(case.program, values)
            if verified.status != "ok" or str(verified.value) != case.answer:
                raise ValueError("incorrect procedural trace")
            result = verified.features()
            tape = [(op, a, b if op != 1 else -1) for op, a, b in case.program]
            if len(tape) < 8:
                tape.append((0, -1, -1))
            answer.insert(0, 6)
        full = prompt + answer
        padding = LENGTH + 1 - len(full)
        if padding < 0:
            raise ValueError("event exceeds sequence capacity")
        inputs.append(full[:-1] + [1] * padding)
        targets.append(full[1:] + [1] * padding)
        masks.append([False] * (len(prompt)-1) + [True] * len(answer) + [False] * padding)
        clocks.append(case.clock.features())
        positions.append(len(prompt) if case.program else 0)
        results.append(result)
        labels.append(tape + [(-1, -1, -1)] * (8-len(tape)))
        counts.append(len(values))
    return tuple(mx.array(x) for x in (inputs, targets, masks, clocks, positions, results, labels, counts))


def stream_at(index):
    """Choose a single procedural position per 20, with independent shuffled depth cycles."""
    block, slot = divmod(index, 20)
    position = rng_for("stream", block).randrange(20)
    procedural = slot == position
    cursor = block if procedural else block * 19 + slot - int(slot > position)
    depths = [1, 2, 2, 3]
    rng_for("depth", procedural, cursor // 4).shuffle(depths)
    return procedural, cursor, depths[cursor % 4]
