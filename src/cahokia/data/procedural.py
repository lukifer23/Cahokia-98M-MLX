"""Training-only paired procedural curriculum, version 2."""

import random
from dataclasses import dataclass

from cahokia.compute.integers import strict_literals
from cahokia.compute.program import OPS
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import Clock, Event, LENGTH
from cahokia.data.tokenizer import encode_text

VERSION = "ii-procedural-candidate-v2"
DOMAINS = ("inventory units", "shipping slots", "service hours", "water credits")
FAMILIES = ("bindings", "registers", "validity", "dispatch")
NAMES = ("sable", "sabre", "coral", "corer", "hazel", "haven", "cedar", "cedro")


@dataclass(frozen=True)
class Example:
    case: Event
    level: int
    rejected: int
    length: int


def operation(op, a, b):
    return (a + b, a - b, a * b, int(a > b) - int(a < b), min(a, b), max(a, b))[op-2]


def candidate(index, attempt):
    """Pairs share the same underlying records. Odd rows change one query or external time."""
    pair, odd = divmod(index, 2)
    level = min(2, pair // 256)
    block, slot = divmod(pair, len(FAMILIES))
    rng = random.Random(f"{VERSION}/train/{pair}/{attempt}")
    family = random.Random(f"{VERSION}/order/{block}").sample(FAMILIES, len(FAMILIES))[slot]
    domain = rng.choice(DOMAINS)
    names = rng.sample(NAMES, 4)
    a, b, c, d = names
    # Count addresses while writing; the verifier later extracts from visible text.
    values = []

    def emit(x):
        values.append(x)
        return str(x)

    def number():
        return rng.choice([0, 1, -1]) if rng.randrange(8) == 0 else rng.randint(-30, 30)

    age = rng.randrange(601)
    clock = Clock(rng.randrange(1700000000, 1900000000), age, rng.randrange(256))
    op = rng.randrange(2, 8)
    program = []
    # The model must infer when calculation is necessary, without an explicit tool flag.
    calculate = bool(rng.randrange(2) ^ odd)
    text = rng.choice(("Log of ", "Table for ", "Review ")) + domain + ". "
    if family == "bindings":
        mapping = {a: b, b: c}
        target = a if level == 0 else b if level == 1 else c
        if level:
            text += f"{a} points to {b}. "
        if level == 2:
            text += f"{b} points to {c}. "
        records = [(key, number()) for key in names] + [(target, number()), (d, number())]
        rng.shuffle(records)
        text += "Latest wins. " + " ".join(f"{k}={emit(v)}." for k, v in records)
        text += " ".join(rng.sample((" File closed.", " Page signed.", " Sheet filed.",
                                     " Hall locked.", " Stamp dry.", " No changes."), 2*level))
        query = (a, f"the link from {a}", f"the second link from {a}")[level]
        text += f" Read {query}."
        # Independent lookup by traversal, separate from program construction.
        key = a
        for _ in range(level):
            key = mapping[key]
        expected = dict(records)[key]
        address = max(i for i, (k, _) in enumerate(records) if k == target)
        initial, initial_address = expected, address
    elif family == "registers":
        pool = rng.sample(range(6), 6)
        text += " ".join(f"{chr(65+k)}={emit(number())}." for k in pool)
        source = rng.randrange(6)
        text += f" Start with {chr(65+source)}."
        address = pool.index(source)
        expected = values[address]
        initial, initial_address = expected, address
        steps = rng.randint(1, (2, 4, 8)[level])
        history = []
        for j in range(steps):
            code = rng.randint(2, 7)
            reverse = bool(rng.getrandbits(1))
            if j >= 2 and rng.randrange(3) == 0:
                name, other, val = "first result", 32, history[0]
            else:
                k = rng.randrange(6)
                name, other, val = chr(65+k), pool.index(k), values[pool.index(k)]
            lhs, rhs = (other, address) if reverse else (address, other)
            args = f"{name} and current" if reverse else f"current and {name}"
            text += f" {OPS[code]} {args}."
            program.append((code, lhs, rhs))
            expected = operation(code, val, expected) if reverse else operation(code, expected, val)
            history.append(expected)
            address = 32+j
        text += " cmp returns the sign of left minus right." if any(p[0] == 5 for p in program) else ""
    else:
        # Record revisions supersede prior values only in their own validity period.
        limit = rng.randint(18, 570)
        after = bool(rng.getrandbits(1))
        distance = rng.choice((1, 2, 16))
        late_age = limit + rng.choice((0, distance))
        age = late_age if (odd ^ after) else limit-distance
        if rng.randrange(10) == 0 and odd == rng.randrange(2):
            age = None
        clock = Clock(clock.utc, age, clock.event)
        target = rng.choice((a, b))
        records = [(a, 0, number()), (a, 1, number()), (b, 0, number()), (b, 1, number()),
                   (target, rng.randrange(2), number())]
        rng.shuffle(records)
        text += f"Early if age below {emit(limit)} seconds, late otherwise. Last matching row wins. "
        text += " ".join(f"{name} {('early', 'late')[late]} {emit(v)}." for name, late, v in records)
        text += f" Use {target}. Missing age means unknown."
        selected = int(age is not None and age >= limit)
        table = {(name, period): v for name, period, v in records}
        expected = table[target, selected]
        address = max(i+1 for i, (k, period, _) in enumerate(records) if k == target and period == selected)
        initial, initial_address = expected, address
        calculate = bool(rng.randrange(2))
        if family == "dispatch":
            delta, floor = number(), number()
            text += f" Apply change {emit(delta)}. Final flag is one if total exceeds {emit(floor)}, else {emit(0)}."
            expected = int(expected + delta > floor)
            # Compare followed by max against zero, using a visible zero to avoid overwritten registers.
            program = [(2, address, 6), (5, 32, 7), (7, 33, 8)]
    if not program:
        operand = number()
        reverse = bool(rng.getrandbits(1))
        args = (emit(operand), "it") if reverse else ("it", emit(operand))
        text += f" Final is {OPS[op]} of {args[0]} and {args[1]}."
        if op == 5:
            text += " cmp means sign of first minus second."
        j = len(values)-1
        program = [(op, j, address) if reverse else (op, address, j)]
        expected = operation(op, operand, expected) if reverse else operation(op, expected, operand)
    start, end = rng.sample(("X", "Y"), 2)
    text += f" {start} is starting value. {end} is final. Give {end if calculate else start} in digits if known."
    if not calculate:
        expected, program = initial, []
        address = initial_address
    if clock.elapsed is None:
        expected, program = "unknown", []
    inputs = strict_literals(text)
    if inputs != tuple(values):
        raise ValueError("candidate operand mismatch")
    if not program and expected != "unknown" and inputs[address] != expected:
        raise ArithmeticError("reference answer and addressed record disagree")
    return Event(family, text, clock, str(expected), tuple(program)), level


def pair(index, tokenizer, engine):
    """Admit both sides together to preserve matching across length rejection."""
    if type(index) is not int or index < 0:
        raise ValueError("invalid training index")
    for attempt in range(64):
        choices = []
        for i in (2 * index, 2 * index + 1):
            case, level = candidate(i, attempt)
            size = (len(user_prompt_ids(tokenizer, case.text)) + int(bool(case.program))
                    + len(encode_text(tokenizer, case.answer)))
            if size > LENGTH:
                break
            if case.program:
                result = engine.run(case.program, strict_literals(case.text))
                if result.status == "overflow":
                    break
                if result.status != "ok" or str(result.value) != case.answer:
                    raise ArithmeticError("reference answer and program disagree")
            choices.append(Example(case, level, attempt, size))
        if len(choices) == 2:
            return tuple(choices)
    raise ValueError("no admissible candidate pair")


def example(index, tokenizer, engine):
    if type(index) is not int or index < 0:
        raise ValueError("invalid training index")
    return pair(index // 2, tokenizer, engine)[index % 2]
