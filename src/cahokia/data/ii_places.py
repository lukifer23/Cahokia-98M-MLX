"""Training-only II.1 events. The global 16-row stream never resets."""

import random
from dataclasses import replace

from cahokia.compute.integers import strict_literals
from cahokia.compute.program import literals
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import BATCH, LENGTH, Clock, Event, event
from cahokia.data.ii_mix import START as MIX_START, MixedBatch
from cahokia.data.tokenizer import encode_text

VERSION = "ii-verified-places-v1"
START = 57_184
ORIGINAL = MIX_START + BATCH + (START-MIX_START)//2
ORDINALS = ("first", "second")


def readings(rng):
    utc = rng.randrange(1700000000, 1900000000)
    elapsed, tick = rng.randrange(600), rng.randrange(256)
    return (Clock(utc, elapsed, tick), Clock(utc, None, tick), Clock(None, elapsed, tick), Clock(event=tick))


def roles(rng, preamble, direct, compute, direct_value, target, tape, family, clocks):
    """Counterbalance semantic order independently of key names; ask both questions."""
    names = rng.sample(("red", "green", "amber", "blue", "black", "white"), 2)
    commands = [names[0]+" means "+direct, names[1]+" means "+compute]
    rng.shuffle(commands)
    text = preamble+rng.choice((". ", "; ")).join(commands)+rng.choice((". Give ", ". Report ", ". Return "))
    return [Event(family, text+names[i]+".", clock, str(value), tape if i else ())
            for i, value in enumerate((direct_value, target)) for clock in clocks[i]]


def magnitude(i, rng):
    # The 70,000s are reserved for new decomposition and value transfer.
    mode = i % 8
    if mode == 0:
        return (0, 1, 9, 10, 99, 100)[(i//8) % 6]
    if mode == 1:
        return 10**rng.randint(1, 4)-1
    if mode == 2:
        return 2**rng.randint(1, 15)-1
    if mode == 3:
        return rng.randint(1000, 69890)
    return rng.randint(1, 120 if mode < 6 else 999)


def serialization(i, rng, clocks):
    n = magnitude(i, rng)
    base = rng.choice((-n, n))
    # A carry example always crosses the boundary in absolute value.
    step = -1 if base < 0 else 1
    other = (base+step if i%8 in (0, 1, 2) else
             rng.choice((-base, base+step, base+step*rng.randrange(2, 10))))
    sign = rng.choice((-1, 1))
    verb = "first plus second" if sign == 1 else "first minus second"
    program = ((2 if sign == 1 else 3, 0, 1),)
    left, alternate = rng.sample(range(-99, 100), 2)
    read = rng.randrange(2)
    for j, (a, answer) in enumerate(((left, base), (alternate, base), (left, other))):
        b = (answer-a)*sign
        text = rng.choice(("Pair ", "Amounts ", "Entries "))+f"{a} and {b}. "
        yield from roles(rng, text, ORDINALS[read]+" entry", verb, (a, b)[read], answer,
                         program, "serialize", ([clocks[3]] if j == 0 else [], [clocks[j]]))


def structured(i, rng, clocks):
    """Matched direct/program questions repeated across two irrelevant clock settings."""
    j, mode = divmod(i, 5)
    a, b, c = rng.sample(range(-90, 91), 3)
    first = rng.randrange(2)
    order = (first, 1-first)
    if mode == 0:
        b = a + (j%3-1)*rng.randint(1, 12)
        xs = [a, b]
        action = "sign of "+ORDINALS[first]+" minus "+ORDINALS[1-first]
        x, y = xs[first], xs[1-first]
        answer, tape = (x > y)-(x < y), ((5, *order),)
    elif mode == 1:
        xs = rng.sample(range(-90, 91), 2+j%7)
        op, action, agg = rng.choice(((6, "least entry", min), (7, "largest entry", max), (2, "total", sum)))
        tape = (((1, 0, 32), (op, 32, 1)) if rng.randrange(2) else ((op, *order),))
        for k in range(2, len(xs)):
            tape += ((op, 31+len(tape), k),)
        answer = agg(xs)
    else:
        xs = [a, b, c]
        op, word = rng.choice(((2, "plus"), (3, "minus"), (4, "times")))
        x, y = xs[first], xs[1-first]
        start = {2: x+y, 3: x-y, 4: x*y}[op]
        tape = ((op, *order),)
        action = ORDINALS[first]+" "+word+" "+ORDINALS[1-first]
        if mode == 2:
            suffix, code, rhs, value = rng.choice((("double it", 4, 35, 2), ("add one", 2, 33, 1),
                                                   ("subtract one", 3, 33, 1), ("negate it", 4, 34, -1)))
        elif mode == 3:
            suffix, code, rhs, value = rng.choice((("take the minimum with third", 6, 2, c),
                                                   ("take the maximum with third", 7, 2, c)))
        else:
            suffix, code, rhs, value = rng.choice((("add third", 2, 2, c), ("subtract third", 3, 2, c),
                                                   ("compare to third and give the sign of the difference", 5, 2, c)))
        action += " then "+suffix
        answer = {2: start+value, 3: start-value, 4: start*value,
                  5: (start>value)-(start<value), 6: min(start, value), 7: max(start, value)}[code]
        tape += ((code, 32, rhs),)
    read = rng.randrange(2)
    prefix = rng.choice(("Ledger ", "Entries ", "List "))+ ", ".join(map(str, xs))+". "
    return roles(rng, prefix, ORDINALS[read]+" entry", action, xs[read], answer, tape,
                 "rules", (clocks[:2], clocks[2:]))


def timing(i, rng):
    threshold = rng.randint(10, 580)
    a, b, c, fee = rng.sample(range(-99, 100), 4)
    reverse, compute = bool((i//2)%2), bool((i+i//4)%2)
    test = "at least" if reverse else "below"
    first, other = rng.sample(("east", "west", "north", "south"), 2)
    entries = [f"{first} lists {a} then {b}", f"{other} lists {c} then {a}"]
    rng.shuffle(entries)
    start = 0 if entries[0].startswith(first) else 2
    text = ". ".join(entries)+f". For {first} use its first price if elapsed seconds are {test} {threshold}, otherwise its second."
    op = rng.choice((2, 3))
    if compute:
        text += (" Add " if op == 2 else " Subtract ")+str(fee)+"."
    text += " If elapsed time is missing say unknown."
    utc = readings(rng)[0].utc if rng.randrange(2) else None
    tick = rng.randrange(256)
    for gap in (-1, 0, 1, None):
        answer, tape = "unknown", ()
        if gap is not None:
            second = int((gap >= 0) != reverse)
            selected = (a, b)[second]
            answer = str(selected)
            if compute:
                tape = ((op, start+second, 5),)
                answer = str(selected+fee if op == 2 else selected-fee)
        yield Event("threshold", text, Clock(utc, threshold+gap if gap is not None else None, tick), answer, tape)


def cases_at(cursor):
    if type(cursor) is not int or cursor < START or (cursor-START)%BATCH:
        raise ValueError("expected an aligned II.1 cursor")
    i = (cursor-START)//BATCH
    rng = random.Random(f"{VERSION}/train/{i}")
    clocks = list(readings(rng))
    rng.shuffle(clocks)
    retained = []
    for offset in ((0, 3, 4, 7) if i%2 == 0 else (1, 2, 5, 6)):
        c = event("train", ORIGINAL+8*(i//2)+offset)
        if c.family not in ("clock", "expired"):
            c = replace(c, clock=rng.choice(clocks))
        retained.append(c)
    numbers = list(serialization(i, rng, clocks))
    rng.shuffle(clocks)
    result = retained+numbers+structured(i, rng, clocks)+list(timing(i, rng))
    if len(result) != BATCH:
        raise ValueError("invalid II.1 batch")
    return tuple(result)


def verified_batch(cursor, tokenizer, engine):
    cases = cases_at(cursor)
    longest = 0
    for case in cases:
        if strict_literals(case.text) != literals(case.text):
            raise ValueError("inconsistent operand parsing")
        length = len(user_prompt_ids(tokenizer, case.text)) + int(bool(case.program)) + len(encode_text(tokenizer, case.answer))
        longest = max(longest, length)
    if longest > LENGTH:
        raise ValueError("event too long")
    # batch() validates every program against the independently computed answer before the update.
    return MixedBatch(cases, 0, longest)
