"""Training-only procedural continuation. Absolute cursors count fresh examples."""

import random
from dataclasses import dataclass

from cahokia.compute.integers import strict_literals
from cahokia.compute.program import literals
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import BATCH, LENGTH, Clock, Event, event
from cahokia.data.procedural import operation, pair
from cahokia.data.tokenizer import encode_text

VERSION = "ii-mixed-programs-v1"
START = 51_680
FAMILIES = ("sequence", "reduce", "period")
WORDS = {2: "add", 3: "subtract"}


@dataclass(frozen=True)
class MixedBatch:
    cases: tuple
    rejected_pairs: int
    longest: int


def focused(index):
    """Cross two operations with a direct read and a calculation on the same records."""
    span, slot = divmod(index, len(FAMILIES))
    family = random.Random(f"{VERSION}/order/{span}").sample(FAMILIES, len(FAMILIES))[slot]
    rng = random.Random(f"{VERSION}/records/{index}")
    clock = Clock(rng.randrange(1700000000, 1900000000), rng.randrange(600), rng.randrange(256))
    a, b, c = rng.sample(range(-49, 50), 3)
    while b == 0:
        a, b, c = rng.sample(range(-49, 50), 3)
    if family == "sequence":
        # The unused reference moves one operand. Read a multiplier before its register is written.
        factor, source, word = rng.choice(((2, 35, "Double"), (10, 36, "Take ten times")))
        start = f"Reference {c}. Opening count {a}."
        first = a
    elif family == "period":
        threshold = rng.randrange(20, 570)
        age = threshold + rng.choice((-16, -2, -1, 0, 1, 16))
        clock = Clock(clock.utc, age, clock.event)
        start = f"Counts {a} and {c}. At age {threshold} seconds switch from the first to the second."
        first = a if age < threshold else c
    else:
        numbers = rng.sample(range(-49, 50), rng.randint(3, 8))
        while sum(numbers) in (min(numbers), max(numbers)):
            numbers = rng.sample(range(-49, 50), len(numbers))
        start = "Amounts " + ", ".join(map(str, numbers)) + "."
        first = numbers[0]
    for op in rng.sample((2, 6, 7) if family == "reduce" else (2, 3), 2):
        if family == "reduce":
            instruction = {2: "total", 6: "lowest", 7: "highest"}[op]
            text = f"{start} Opening is the first amount. Closing is the {instruction} of all amounts."
            program = ((op, 0, 1),) + tuple((op, 30+j, j) for j in range(2, len(numbers)))
            final = {2: sum, 6: min, 7: max}[op](numbers)
        else:
            text = f"{start} To close, {WORDS[op]} {b}."
            if family == "period":
                text = f"{start} Opening is the active count. To close, {WORDS[op]} {b}."
                program = ((op, 0 if age < threshold else 1, 3),)
                final = operation(op, first, b)
            else:
                text += f" {word} the result for closing."
                program = ((op, 1, 2), (4, 32, source))
                final = operation(op, first, b) * factor
        for requested, answer, tape in (("opening", first, ()), ("closing", final, program)):
            yield Event(family, f"{text} Report the {requested} count.", clock, str(answer), tape)


def mixed_batch(cursor, tokenizer, engine):
    """Continue the old indices without gaps. Keep all row types in both return schedules."""
    if type(cursor) is not int or cursor < START or (cursor - START) % BATCH:
        raise ValueError("expected a whole post-review event batch")
    index = (cursor - START) // BATCH
    original = BATCH + START + 8 * index
    cases = [event("train", original+i) for i in range(8)]
    cases.extend(focused(index))
    rejected = 0
    for i in (2 * index, 2 * index + 1):
        choices = pair(i, tokenizer, engine)
        rejected += choices[0].rejected
        cases.extend(v.case for v in choices)
    longest = 0
    for case in cases:
        if strict_literals(case.text) != literals(case.text):
            raise ValueError("operand grammar disagreement")
        size = (len(user_prompt_ids(tokenizer, case.text)) + int(bool(case.program))
                + len(encode_text(tokenizer, case.answer)))
        longest = max(longest, size)
    if len(cases) != BATCH or longest > LENGTH:
        raise ValueError("unexpected event dimensions")
    # Training batch() checks the actual instructions against the independent answers.
    return MixedBatch(tuple(cases), rejected, longest)
