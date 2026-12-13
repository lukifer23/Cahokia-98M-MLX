"""Rooted development arithmetic for one authenticated release. Never a worker input."""

import hashlib
import json
import random
from dataclasses import asdict, dataclass

from cahokia.compute.decimal import DecimalEngine
from cahokia.compute.integers import strict_literals
from cahokia.compute.program import literals
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import Clock, Event
from cahokia.data.tokenizer import encode_text
from cahokia.eval import ii_support, ii_supplement

VERSION = "ii22-causal-readout-v1"
PIN = "378c86c1e254b71ed9c41b82e2eed5a44f2d1b3102d6cb2d3264e1b349d94e08"
CURSOR = 61424
PRIMARY = ("familiar", "recomposed", "novel")
NEUTRAL = "Write the verified result in digits."


@dataclass(frozen=True)
class Trial:
    root: int
    group: str
    case: Event
    foil: Event


def visible(value):
    return f"Copy this integer exactly in digits: {value}."


def verified(engine, case):
    xs = strict_literals(case.text)
    if xs != literals(case.text):
        raise ValueError("disagreeing addresses")
    out = engine.run(case.program, xs)
    if out.status != "ok" or str(out.value) != case.answer:
        raise ValueError("unverified readout")
    return out


def gain(result, factor):
    if factor not in (0, 1, 4):
        raise ValueError("unregistered gain")
    x = result.features()
    if result.status != "ok":
        return x
    return [factor*v for v in x[:30]] + x[30:]


def panel(tokenizer, check):
    summary, records, supervised, prompts, forbidden = ii_support.consumed(tokenizer, CURSOR, check)
    if summary["history_sha256"] != ii_supplement.HISTORY:
        raise ValueError("wrong applied prefix")
    for _, pair in (*ii_support.action_pairs(), *ii_support.value_pairs(records, supervised)):
        for case in pair:
            prompts.add(case.text)
    engine = DecimalEngine()
    by_sign = {1: [], -1: []}
    observed = {(c.program, xs) for c, xs, _ in records}
    for c, xs, out in records:
        if len(xs) == 2 and c.program in (((2, 0, 1),), ((3, 0, 1),)) and 10 <= abs(out.value) < 1000:
            by_sign[1 if out.value > 0 else -1].append((out.value, c.program, xs))
    bounds = {s: max(s*out.value for _, _, out in records) for s in by_sign}
    samples, used, familiar = [], set(), set()
    digest = hashlib.sha256(VERSION.encode())
    for i in range(32):
        rng = random.Random(f"{VERSION}/root/{i}")
        sign = (-1)**i
        clock = Clock(rng.randrange(1700000000, 1800000000), rng.randrange(600), rng.randrange(256))
        value, tape, known = rng.choice([r for r in by_sign[sign] if r[0] not in familiar])
        familiar.add(value)
        op = tape[0][0]

        def example(v, operands=None):
            if operands is None:
                for _ in range(100):
                    first = rng.randint(1100, 30000)*rng.choice((-1, 1))
                    operands = (first, (v-first)*(1 if op == 2 else -1))
                    if (tape, operands) not in observed and v not in operands:
                        break
                else:
                    raise ValueError("decomposition exhausted")
            a, b = operands
            text = f"Ledger inputs {a} and {b}. Compute first {'plus' if op == 2 else 'minus'} second. Write digits."
            return Event("ledger", text, clock, str(v), tape)

        def add(group, x, y, operands=None):
            c, other = example(x, operands), example(y)
            a, b = verified(engine, c), verified(engine, other)
            if (a.features()[32:] != b.features()[32:] or x == y or c.clock != other.clock
                    or (group != "zero" and a.features()[30:32] != b.features()[30:32])):
                raise ValueError("invalid magnitude contrast")
            for item in (c, other):
                ids = tuple(user_prompt_ids(tokenizer, item.text))
                answer = encode_text(tokenizer, item.answer)
                if (item.text in prompts or ids in forbidden or len(ids)+1+len(answer) > 128
                        or (ids, clock) in used):
                    raise ValueError("overlapping readout example")
                used.add((ids, clock))
                digest.update(json.dumps([i, group, asdict(item), ids, answer], sort_keys=True).encode())
            samples.append(Trial(i, group, c, other))

        gap = sign*(1 if i % 4 < 2 else rng.randint(12, 83))
        add("familiar", value, value+gap, known)
        add("recomposed", value, value+gap)
        length = 3+(i//2)%3
        for _ in range(5000):
            n = sign*rng.randint(10**(length-1), min(bounds[sign], 10**length-1)-abs(gap))
            if n not in supervised and n+gap not in supervised:
                break
        else:
            raise ValueError("novel values exhausted")
        add("novel", n, n+gap)
        reserved = sign*rng.randrange(70000, 79999)
        if {reserved, reserved+sign} & supervised:
            raise ValueError("reserved target seen")
        add("reserved", reserved, reserved+sign)
        power = sign*10**(1+i//8)
        add("boundary", *((power-sign, power) if i%4 < 2 else (power, power-sign)))
        if i % 4 == 0:
            add("zero", 0, (-1)**(i//4))
    digest.update(NEUTRAL.encode())
    for t in samples:
        if t.group == "novel":
            text = visible(t.case.answer)
            if text in prompts or tuple(user_prompt_ids(tokenizer, text)) in forbidden:
                raise ValueError("copy control overlaps development or training")
            digest.update(text.encode())
    return digest.hexdigest(), samples


FROZEN = "8c6c4d261e2742018b1bfecaa420a8963f2da7dfdec2a01c3042cb9991c61573"
