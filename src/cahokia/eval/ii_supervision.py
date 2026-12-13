"""Read-only procedural audit. All references execute in the real bounded interpreter."""

import re
from collections import Counter, defaultdict
from statistics import median

from cahokia.compute.integers import strict_literals
from cahokia.compute.program import INITIAL, OPS, Execution, validate
from cahokia.data.events import BATCH, event
from cahokia.data.ii_mix import START
from cahokia.eval import ii_probes, ii_transfer
from cahokia.eval.ii_diagnostics import alternatives, result_probes


def availability(clock):
    return ("both" if clock.elapsed is not None else "utc") if clock.utc is not None else (
        "elapsed" if clock.elapsed is not None else "neither")


def boundary(case):
    """Parse only the known training grammar, never interpret test prompts as training rows."""
    if case.family in ("clock", "expired", "validity", "dispatch", "period"):
        values = strict_literals(case.text)
        threshold = values[2] if case.family == "period" else values[0]
        if case.clock.elapsed is None:
            return "missing"
        delta = case.clock.elapsed-threshold
        return str(delta) if abs(delta) <= 1 else "earlier" if delta < 0 else "later"
    return None


def sign(x):
    return "negative" if x < 0 else "positive" if x > 0 else "zero"


def vector(result):
    """Independently encode the exact 32/8/4/4 input, validating the production contract."""
    if result.status != "ok" or len(result.trace) not in range(1, 9):
        raise ValueError("expected verified numeric result")
    bits = tuple(int(b) for b in f"{result.value & 0xffffffff:032b}"[::-1])
    expected = bits + tuple(int(i == result.opcode) for i in range(8)) + (1, 0, 0, 0)
    expected += tuple(int(b) for b in f"{len(result.trace):04b}"[::-1])
    # Frozen pre-intervention identities use the historical transport, independently of the active reader.
    if tuple(Execution.features(result)) != expected:
        raise ArithmeticError("unexpected return features")
    return expected


def minimum_proof(program, n):
    """A total i32 MIN/LOAD tape denotes the minimum over a set of input indices."""
    if not 2 <= n <= 8 or not validate(program, (0,)*n):
        return False
    env = {i: {i} for i in range(n)}
    for slot, (op, left, right) in enumerate(program):
        if op not in (1, 6) or left not in env or (op == 6 and right not in env):
            return False
        env[32+slot] = env[left] if op == 1 else env[left] | env[right]
    return env[31+len(program)] == set(range(n))


def shorter(n):
    return ((6, 0, 1),) + tuple((6, 30+j, j) for j in range(2, n))


def chain_support(programs, engine):
    """Membership is checked on actual consumed tapes. Proof is separate from finite execution checks."""
    counts = Counter()
    by_length = {}
    for variants in ii_transfer.scenarios():
        case = variants["edit"]
        if case.family != "chain":
            continue
        values = strict_literals(case.text)
        n = len(values)
        other = shorter(n)
        if not minimum_proof(case.program, n) or not minimum_proof(other, n):
            raise ArithmeticError("unexpected reduction structure")
        for args in (values, tuple(reversed(values)), (0,)*n, (2**31-1,)*n, (-2**31,)*n):
            for p in (case.program, other):
                out = engine.run(p, args)
                if out.status != "ok" or out.value != min(args):
                    raise ArithmeticError("reduction execution mismatch")
        counts.update(cases=1, exact=int(case.program in programs), shorter=int(other in programs))
        by_length[n] = dict(exact=programs[case.program], shorter=programs[other])
    return dict(**counts, occurrences_by_length=by_length)


class Stream:
    def __init__(self):
        self.availability = defaultdict(Counter)
        self.boundaries = defaultdict(Counter)
        self.slots = defaultdict(Counter)
        self.programs = Counter()
        self.canonical = Counter()
        self.operands = Counter()
        self.families = Counter()
        self.answer_targets = Counter()
        self.templates = defaultdict(Counter)
        self.mask_fraction = []

    def observe(self, c, result, inputs, schedule, section, targets):
        family = c.family
        self.families[family] += 1
        missing = availability(c.clock)
        cell = self.availability[missing]
        cell["rows"] += 1
        cell["numeric"] += c.answer.lstrip("-").isdigit()
        cell["unknown"] += c.answer == "unknown"
        cell["program"] += bool(c.program)
        cell["event_zero"] += c.clock.event == 0
        cell["family/"+family] += 1
        self.answer_targets["all"] += targets
        if (offset := boundary(c)) is not None:
            self.boundaries[family][offset] += 1
            self.boundaries[family]["calls"] += bool(c.program)
            self.boundaries[family]["with_competing_entity"] += family in ("validity", "dispatch")
            self.boundaries[family]["strict_below_or_switch_at"] += 1
        if not c.program:
            return
        self.programs[c.program] += 1
        self.answer_targets[schedule+"_calls"] += 1
        self.answer_targets[schedule+"_nonmarker"] += targets-1
        if schedule == "canonical":
            self.canonical[vector(result)] += 1
        if family == "arithmetic":
            self.operands.update(inputs)
        memory = list(inputs)+[None]*(32-len(inputs))+list(INITIAL)
        words = tuple(re.findall(r"[a-z]+", c.text.lower()))
        for slot, (op, left, right) in enumerate(c.program):
            key = f"{slot+1}/{OPS[op]}"
            self.templates[key][words] += 1
            counts = self.slots[key]
            counts.update(n=1)
            for attr in (family, section, schedule, "clock/"+missing, "length/"+str(len(c.program)),
                         "output/"+sign(result.trace[slot]), "final" if slot+1 == len(c.program) else "internal"):
                counts[attr] += 1
            for name, idx in (("left", left), ("right", right)):
                if op == 1 and name == "right":
                    continue
                kind = "literal" if idx < 32 else "register" if idx < 32+slot else "implicit"
                counts[name+"/"+kind] += 1
                counts[name+"/address/"+str(idx)] += 1
                counts[name+"/"+sign(memory[idx])] += 1
            if op == 5:
                counts["equal_operands"] += memory[left] == memory[right]
            memory[32+slot] = result.trace[slot]
        if len(c.program) < 8:
            self.slots[f"{len(c.program)+1}/halt"].update(("n", schedule, family))

    def export(self):
        labels = {}
        for k, c in self.slots.items():
            words = self.templates[k]
            labels[k] = dict(c, word_patterns=len(words), top_pattern=max(words.values(), default=0))
        vectors = self.canonical
        mask = (dict(predicted_batches=len(self.mask_fraction), median=median(self.mask_fraction),
                     maximum=max(self.mask_fraction)) if self.mask_fraction else None)
        return dict(families=self.families, clocks=self.availability, boundaries=self.boundaries,
                    maximum_mask_fraction=mask,
                    slots=labels, targets=self.answer_targets, distinct_tapes=len(self.programs),
                    canonical=dict(n=vectors.total(), distinct=len(vectors),
                                   ones=[sum(w*v[i] for v, w in vectors.items()) for i in range(48)]))


class Audit:
    def __init__(self, tokenizer, engine):
        self.tokenizer, self.engine = tokenizer, engine
        self.streams = {key: Stream() for key in ("opening", "fresh", "mixed")}
        self.milestones = {}
        self.short_programs = Counter()
        self.batches = 0

    def __call__(self, row, cases):
        from cahokia.data.tokenizer import encode_text
        opening = row["stream"] == "mastery"
        mixed = not opening and row["cursor"]*BATCH >= START
        key = "opening" if opening else "mixed" if mixed else "fresh"
        schedule = "predicted" if row["predicted_programs"] else "canonical"
        affected = 0
        for i, case in enumerate(cases):
            section = ("retained" if i < 8 else "focused" if i < 12 else "paired") if mixed else "original"
            inputs = strict_literals(case.text)
            result = self.engine.run(case.program, inputs) if case.program else None
            if result is not None and (result.status != "ok" or str(result.value) != case.answer):
                raise ArithmeticError("reference differs")
            nt = len(encode_text(self.tokenizer, case.answer))+1+int(bool(case.program))
            if case.program:
                affected += nt-1
            self.streams[key].observe(case, result, inputs, schedule, section, nt)
            if case.program and section != "paired":
                self.short_programs[case.program] += 1
        if schedule == "predicted":
            self.streams[key].mask_fraction.append(affected/row["useful_targets"])
        if mixed:
            self.batches += 1
            if self.batches in (47, 69):
                self.milestones[self.batches] = dict(update=row["update"], cursor=(row["cursor"]+1)*BATCH,
                                                   **chain_support(self.short_programs, self.engine))

    def report(self):
        opening, fresh, mixed = self.streams.values()
        original = opening.programs + fresh.programs
        indexed_cmp = fresh.slots["1/cmp"]["n"] + sum(event("train", i).program == ((5, 0, 1),) for i in range(BATCH))
        return dict(streams={k: v.export() for k, v in self.streams.items()}, indexed_cmp=indexed_cmp,
                    mixed_batches=self.batches, original_focused=self.milestones,
                    all_chains=chain_support(original+mixed.programs, self.engine),
                    probes=probe_support(opening.canonical+fresh.canonical, fresh.operands, self.engine))


def probe_support(vectors, operands, engine):
    groups = {}
    for name, cases in (("signed", list(result_probes())),
                        ("numbers", [c for _, _, pair in ii_probes.numbers() for c in pair]),
                        ("bindings", [c for _, c in ii_probes.bindings()])):
        frequencies = []
        stats = Counter()
        for case in cases:
            stats[availability(case.clock)] += 1
            if case.program:
                inputs = strict_literals(case.text)
                stats["out_of_operand_range"] += any(x not in operands for x in inputs)
                stats["outside_both"] += all(x not in operands for x in inputs)
                p = engine.run(case.program, inputs)
                if str(p.value) != case.answer:
                    raise ArithmeticError("probe mismatch")
                frequencies.append(vectors[vector(p)])
        groups[name] = dict(stats, calls=len(frequencies), vectors_seen=sum(bool(n) for n in frequencies),
                            min_count=min(frequencies), median_count=median(frequencies))
    return groups


def swapped(engine):
    """Recreate the historical intervention in development order, retaining only diagnostics in memory."""
    for i in range(32):
        c = event("development", i)
        if not c.program:
            continue
        args = strict_literals(c.text)
        original = engine.run(c.program, args)
        for name, _, other in alternatives(c, engine, args, original):
            if name == "alternative_result":
                changed = sum(a != b for a, b in zip(vector(original)[:32], vector(other)[:32], strict=True))
                yield i, (original.value < 0) != (other.value < 0), changed
