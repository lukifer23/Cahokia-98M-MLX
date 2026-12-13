"""Check prospective and consumed II.1 rows with actual operands, target masks and execution."""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict

from cahokia.compute.decimal import DecimalEngine
from cahokia.compute.integers import strict_literals
from cahokia.data.chat import user_prompt_ids
from cahokia.data.events import BATCH, LENGTH, event
from cahokia.data.ii_places import START, VERSION, verified_batch
from cahokia.data.tokenizer import encode_text
from cahokia.eval.ii_candidate import candidate
from cahokia.eval.ii_encoding import VERSION as CODE, decode
from cahokia.eval.ii_exposure import cues, diversity, support
from cahokia.eval.ii_supervision import Stream, availability
from cahokia.eval.ii_transfer import labels


def development_prompts(tokenizer, *, include_places):
    from cahokia.eval import ii_crossed, ii_probes, ii_transfer, temporal
    from cahokia.eval.ii_diagnostics import result_probes
    panels = [event("development", i) for i in range(8192)]
    panels.extend(c for group in temporal.scenarios() for c in group.variants.values())
    panels.extend(c for group in ii_transfer.scenarios() for c in group.values())
    panels.extend(result_probes())
    for factory in (ii_probes.bindings, ii_crossed.rotations):
        panels.extend(c for _, c in factory())
    panels.extend(c for _, _, group in ii_probes.numbers() for c in group)
    for factory in (ii_crossed.crossed, ii_crossed.contrasts, ii_crossed.development_batches):
        panels.extend(c for _, group in factory() for c in group)
    if include_places:
        from cahokia.eval.ii_places import transfer
        panels.extend(c for _, pair in transfer() for c in pair)
    return {tuple(user_prompt_ids(tokenizer, c.text)) for c in panels}


def verify_direct(c):
    """Second reading of the generated rules, independent of numerical program construction."""
    values = strict_literals(c.text)
    if c.family == "threshold":
        age = c.clock.elapsed
        if age is None:
            return "unknown"
        pick = c.text.split("For ")[1].split()[0]
        offset = 0 if c.text.startswith(pick+" ") else 2
        take_first = age >= values[4] if "at least" in c.text else age < values[4]
        value = values[offset+int(not take_first)]
        if len(values) == 6:
            value += values[5] if " Add " in c.text else -values[5]
        return str(value)
    if c.family in ("serialize", "rules"):
        key = c.text.split()[-1].rstrip(".")
        rule = c.text.split(key+" means ")[1].split(".")[0].split(";")[0]
        if rule not in ("first entry", "second entry"):
            raise ValueError("lookup requests computation")
        return str(values[int(rule.startswith("second"))])
    if c.family == "clock":
        if c.clock.elapsed is None:
            return "unknown"
        return "yes" if c.clock.elapsed < values[0] else "no"
    if c.family == "conditional":
        if len(values) != 4 or values[2] != 0:
            raise ValueError("unexpected conditional grammar")
        return str(values[0] if values[1] > values[2] else values[3])
    if c.family == "binding":
        return str(values[-1])
    if c.family == "lookup":
        return str(values[int(c.text.split()[0] != c.text.split()[-2])])
    raise ValueError("unknown direct family")


def audit(tokenizer, forbidden, batches):
    if not 1 <= batches <= 4096:
        raise ValueError("expected up to 4096 whole II.1 batches")
    engine = DecimalEngine()
    previous = [c.answer for i in range(384) for c in candidate(i) if c.family == "serialization" and c.program]
    rows, inputs, vectors = [], set(), set()
    duplicates = longest = padding = targets = fields = 0
    stream, parity, invariant = Stream(), defaultdict(Counter), defaultdict(Counter)
    serial, roles = Counter(), defaultdict(Counter)
    digest = hashlib.sha256(VERSION.encode())
    for i in range(batches):
        chunk = verified_batch(START+i*BATCH, tokenizer, engine)
        longest = max(longest, chunk.longest)
        for c in chunk.cases:
            ids = tuple(user_prompt_ids(tokenizer, c.text))
            if ids in forbidden:
                raise ValueError(f"development overlap at batch {i} in {c.family}")
            values = strict_literals(c.text)
            y = encode_text(tokenizer, c.answer)
            n = len(y)+1+int(bool(c.program))
            targets += n
            fields += sum(1 for _ in labels(c.program))
            padding += LENGTH-(len(ids)-1+n)
            clock = availability(c.clock)
            pair = (ids, tuple(c.clock.features()))
            duplicates += pair in inputs
            inputs.add(pair)
            selected = "call" if c.program else "direct"
            parity[i%2][selected] += 1
            if c.family not in ("threshold", "expired", "clock"):
                invariant[clock][selected] += 1
                if c.answer == "unknown":
                    raise ArithmeticError("irrelevant clock leak")
            if c.family in ("serialize", "rules"):
                key = c.text.split()[-1].rstrip(".")
                roles[c.family][selected+str(int(" means " in c.text.split(key+" means ")[0]))] += 1
            if c.family == "serialize" and c.program:
                serial[int(c.answer)] += 1
            out = engine.run(c.program, values) if c.program else None
            if out:
                if out.status != "ok" or str(out.value) != c.answer or decode(out.features()[:32], CODE) != out.value:
                    raise ArithmeticError("unverified program or transport")
                vectors.add(tuple(out.features()))
            if (not out or c.family == "threshold") and c.answer != verify_direct(c):
                raise ArithmeticError(f"reference mismatch at {i}/{c.family}")
            if c.answer.lstrip("-").isdigit() and 70000 <= abs(int(c.answer)) < 80000:
                raise ValueError("reserved answer exposed")
            stream.observe(c, out, values, "delivered", "ii.1", n)
            digest.update(json.dumps([asdict(c), ids, y, out.features() if out else None],
                                     allow_nan=False, sort_keys=True, separators=(",", ":")).encode())
            rows.append(c)
    if duplicates or padding < 0:
        raise ValueError(f"duplicate rows {duplicates} or negative padding")
    details = stream.export()
    del details["canonical"], details["maximum_mask_fraction"]
    return dict(version=VERSION, origin=START, representation=CODE, sha256=digest.hexdigest(), batches=batches,
                previous=dict(n=len(previous), distinct=len(set(previous))), targets=targets, program_fields=fields,
                serial=dict(n=serial.total(), distinct=len(serial), negative=sum(v for k, v in serial.items() if k<0),
                            zero=serial[0], large=sum(v for k, v in serial.items() if abs(k)>=1000)),
                padding=padding, longest=longest, vectors=len(vectors), duplicate_inputs=duplicates, parity=parity,
                roles=roles, invariant=invariant, checked_development_prompts=len(forbidden), overlap=0,
                diversity=diversity(rows), wording=cues(rows), exposure=details, transfer=support(rows))
