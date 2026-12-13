"""CPU reconstruction of the actual verified-returns prefix. No answer or prompt export."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict

from cahokia.compute.decimal import DecimalEngine
from cahokia.compute.integers import strict_literals
from cahokia.compute.program import INITIAL, OPS
from cahokia.data import ii_mix, ii_places
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import BATCH, Event, event
from cahokia.data.tokenizer import encode_text
from cahokia.eval import ii_crossed
from cahokia.eval.ii_transfer import labels

PROTOCOL = "ii-action-and-value-v1"


def column_events(a, b):
    """Decimal crossings for signed a+b, using magnitude addition or larger minus smaller."""
    x, y = sorted((abs(a), abs(b)), reverse=True)
    subtract = (a < 0) != (b < 0)
    for pos in range(1, 10):
        p = 10**pos
        if subtract and x % p < y % p:
            yield f"borrow_{pos}"
        if not subtract and x % p + y % p >= p:
            yield f"carry_{pos}"


def describe(executions):
    positions = [Counter() for _ in range(10)]
    operations, lengths, signs, sizes, boundaries = (Counter() for _ in range(5))
    decompositions, results = defaultdict(set), defaultdict(set)
    occupied, odd = [0]*10, [0]*10
    for case, xs, out in executions:
        v = out.value
        decompositions[v].add((case.program, xs))
        results[case.program].add(v)
        signs["negative" if v < 0 else "positive" if v else "zero"] += 1
        sizes[len(str(abs(v)))] += 1
        lengths[len(case.program)] += 1
        operations[OPS[out.opcode]] += 1
        for j, d in enumerate(reversed(str(abs(v)))):
            positions[j][int(d)] += 1
            occupied[j] += 1
            odd[j] += int(d) % 2
        memory = list(xs)+[None]*(32-len(xs))+list(INITIAL)
        for j, ((op, a, b), value) in enumerate(zip(case.program, out.trace, strict=True)):
            if op in (2, 3):
                boundaries["add_or_sub"] += 1
                boundaries.update(column_events(memory[a], memory[b] if op == 2 else -memory[b]))
            memory[32+j] = value
    return dict(calls=len(executions), distinct=len(decompositions), sizes=sizes, signs=signs,
                absolute_max=max(map(abs, decompositions)), positions=positions, occupied=occupied, odd=odd,
                operations=operations, lengths=lengths, crossings=boundaries,
                distinct_decompositions=Counter(len(v) for v in decompositions.values()),
                tapes_with_distinct_results=Counter(len(v) for v in results.values()))


def action_pairs():
    """Identical records and rules, query one of two keys. Both answers are signed two-digit integers."""
    for i in range(8):
        rng = random.Random(f"{PROTOCOL}/action/{i}")
        a = (-1)**i*rng.randint(38, 52)
        b = (-1)**(i//2)*rng.randint(12, 24)
        op = 2+i//4
        answer = a+b if op == 2 else a-b
        for layout in range(4):
            left = (i//2)%2
            xs = (b, a) if left else (a, b)
            names = ["lime", "navy"] if (layout+i)%2 else ["navy", "lime"]
            x, y = ("second", "first") if left else ("first", "second")
            instructions = [names[0]+" selects "+x, names[1]+" selects "+x+(" plus " if op == 2 else " minus ")+y]
            if layout//2:
                instructions.reverse()
            intro = ("Items " if (i+i//2)%2 else "Values ")+f"{xs[0]}, {xs[1]}. "
            prefix = intro+". ".join(instructions)+(". Give " if (i+i//4)%2 else ". Report ")
            for j, clock in enumerate(ii_crossed.clocks(i)):
                pair = [Event("action", prefix+names[k]+".", clock, str(value),
                              ((op, left, 1-left),) if k else ()) for k, value in enumerate((a, answer))]
                yield (i, layout, j), pair

def value_pairs(records, supervised):
    """Hold wording constant. Familiarity applies to (program, ordered operands), never the full prompt."""
    from cahokia.eval.ii_places import transfer

    rng = random.Random(PROTOCOL)
    observed = {(c.program, xs) for c, xs, _ in records}
    available, used = defaultdict(dict), {int(c.answer) for _, pair in transfer() for c in pair}
    support = defaultdict(set)
    for c, xs, out in records:
        v = out.value
        if len(c.program) == 1 and c.program[0] in ((2, 0, 1), (3, 0, 1)) and len(xs) == 2:
            available[c.program, v < 0].setdefault(v, xs)
        for j, digit in enumerate(reversed(str(abs(v)))):
            support[j].add(digit)
    minimum, maximum = min(out.value for _, _, out in records), max(out.value for _, _, out in records)

    def supported(v):
        return minimum < v < maximum and all(d in support[j] for j, d in enumerate(reversed(str(abs(v)))))

    for i in range(8):
        sign = (-1)**i
        op = 2+(i//2)%2
        program = ((op, 0, 1),)
        known = available[program, sign < 0]
        choices = sorted(v for v in known if 100 <= abs(v) < 1000 and v not in used)
        if len(choices) < 2:
            raise ValueError("insufficient familiar decompositions")
        matched = rng.sample(choices, 2)
        used.update(matched)
        for group, low, high in (("seen", 0, 0), ("new_operands", 0, 0), ("new_values", 100, 998),
                                 ("five_digit", 10000, 69998), ("reserved", 70000, 79998)):
            pair = matched
            if low:
                for _ in range(5000):
                    a = rng.randint(low, high)
                    pair = (a*sign, (a+1)*sign)
                    if all(v not in supervised and v not in used and
                           (group == "reserved" or supported(v)) for v in pair):
                        break
                else:
                    raise ValueError("no qualifying unseen pair")
                used.update(pair)
            examples = []
            for value in pair:
                if group == "seen":
                    xs = known[value]
                else:
                    for _ in range(100):
                        first = rng.randint(-99, 99)
                        xs = first, (value-first)*(1 if op == 2 else -1)
                        if (program, xs) not in observed:
                            break
                    else:
                        raise ValueError("no unseen decomposition")
                text = f"Balances {xs[0]} and {xs[1]}. Give first {'plus' if op == 2 else 'minus'} second in digits."
                examples.append(Event(group, text, ii_crossed.clocks(i)[0], str(value), program))
            yield (group, i), examples


def consumed(tokenizer, cursor, check):
    """Use the post-approval cursor. Historical unlogged selected returns remain unknown."""
    if cursor <= ii_places.START or (cursor-ii_places.START) % BATCH:
        raise ValueError("expected a refined event boundary")
    from cahokia.eval.ii_places_audit import development_prompts

    forbidden = development_prompts(tokenizer, include_places=True)
    engine = DecimalEngine()
    supervised, prompts, records = set(), set(), []

    def track(c):
        if c.answer.lstrip("-").isdigit():
            supervised.add(int(c.answer))
        prompts.add(c.text)

    for index in range(ii_mix.START+BATCH):
        track(event("train", index))
    for offset in range(ii_mix.START, ii_places.START, BATCH):
        for case in ii_mix.mixed_batch(offset, tokenizer, engine).cases:
            track(case)
        check()
    targets = fields = 0
    history = hashlib.sha256(ii_places.VERSION.encode())
    summary = {}
    for offset in range(ii_places.START, cursor, BATCH):
        for c in ii_places.verified_batch(offset, tokenizer, engine).cases:
            track(c)
            ids = user_prompt_ids(tokenizer, c.text)
            y = encode_text(tokenizer, c.answer)
            targets += len(y)+1+int(bool(c.program))
            fields += sum(1 for _ in labels(c.program))
            out = None
            if c.program:
                xs = strict_literals(c.text)
                out = engine.run(c.program, xs)
                if out.status != "ok" or str(out.value) != c.answer:
                    raise ArithmeticError("unverified training return")
                records.append((c, xs, out))
            history.update(json.dumps([asdict(c), ids, y, out.features() if out else None],
                                      allow_nan=False, sort_keys=True, separators=(",", ":")).encode())
        if offset+BATCH == ii_places.START+64*BATCH:
            summary["first64"] = describe(records)
        check()
    summary.update(consumed=describe(records), targets=targets, fields=fields, cursor=cursor,
                   history_sha256=history.hexdigest())
    return summary, records, supervised, prompts, forbidden


def reconstruct(tokenizer, cursor, check):
    summary, records, supervised, prompts, forbidden = consumed(tokenizer, cursor, check)
    actions, values = list(action_pairs()), list(value_pairs(records, supervised))
    digest = hashlib.sha256(PROTOCOL.encode())
    seen = set()
    for key, pair in actions+values:
        for c in pair:
            ids = user_prompt_ids(tokenizer, c.text)
            y = encode_text(tokenizer, c.answer)
            xs = strict_literals(c.text)
            signature = tuple(ids), tuple(c.clock.features())
            if (signature in seen or c.text in prompts or tuple(ids) in forbidden
                    or len(ids)+len(y)+int(bool(c.program)) > 128):
                raise ValueError("duplicate, seen or oversized diagnostic")
            seen.add(signature)
            if c.program:
                if str(engine.run(c.program, xs).value) != c.answer:
                    raise ArithmeticError("diagnostic mismatch")
            elif int(c.answer) not in xs:
                raise ArithmeticError("invalid direct read")
            digest.update(json.dumps([key, asdict(c), ids, y], sort_keys=True, separators=(",", ":")).encode())
    summary.update(protocol=PROTOCOL, panel_sha256=digest.hexdigest(), blocked_prompts=len(forbidden))
    return summary, actions, values
