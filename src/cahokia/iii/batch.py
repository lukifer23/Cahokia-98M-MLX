"""Reproducible semantic admission, causal next-token masks and realized exposure."""

from collections import Counter
from dataclasses import dataclass, asdict

from .config import CALL, PAD, PLACES, SIGN, END, SLOTS, RETURN_SIZE, fingerprint
from .events import Event, scenario, withheld, reference, decomposition
from cahokia.compute.program import INITIAL
from .execution import strict_literals
from .schedule import depth, placements
from .tokenizer import answer_ids, prompt_ids


class RejectGroup(ValueError):
    pass


@dataclass(frozen=True)
class Example:
    event: Event
    x: list
    y: list
    mask: list
    roles: list
    position: int
    decision: int
    payload: list
    fields: list

    @property
    def counts(self):
        return Counter(
            rows=1,
            assistant=sum(self.mask),
            routing=int(self.decision >= 0),
            calls=int(self.event.required),
            returns=int(self.position >= 0),
            places=sum(r >= 0 for r in self.roles),
            fields=sum(v >= 0 for triple in self.fields for v in triple),
        )


def operands(event):
    if event.supplied:
        if event.family != "echo" or not event.program or strict_literals(event.text):
            raise ValueError("unapproved hidden operand source")
        return event.supplied
    return strict_literals(event.text)


def arithmetic(event):
    """Resolve concrete arithmetic keys, including intermediates and initial register constants."""
    if not event.program:
        return ()
    xs = operands(event)
    regs = list(xs) + [None] * (32 - len(xs)) + list(INITIAL)
    result = []
    for slot, (op, lhs, rhs) in enumerate(event.program):
        left, right = regs[lhs], regs[rhs]
        if op == 1:
            value = left
        else:
            result.append((op, left, right))
            value = reference(op, left, right)
        regs[32 + slot] = value
    if str(value) != event.answer:
        raise ArithmeticError("resolved instruction trace disagrees with the task reference")
    return tuple(result)


def protected(event):
    # The action tests draw two distinct signed literals from [-83,83].
    # Hold back their entire hash partition across all training families.
    return any(
        a != b and max(abs(a), abs(b)) <= 83 and decomposition(a, b) != "train"
        for _, a, b in arithmetic(event)
    )


def verify_event(engine, event):
    if not event.program:
        if event.supplied:
            raise ValueError("unexpected hidden value")
        return None
    result = engine.run(event.program, operands(event))
    if result.status != "ok" or str(result.value) != event.answer:
        raise ArithmeticError("reference and independently verified execution disagree")
    return result


def fields_for(program):
    if not program:
        return [(-1, -1, -1)] * SLOTS
    if len(program) >= SLOTS:
        raise ValueError("teacher tapes require an explicit halt slot")
    return (
        [(op, a, b if op != 1 else -1) for op, a, b in program]
        + [(0, -1, -1)]
        + [(-1, -1, -1)] * (SLOTS - len(program) - 1)
    )


def encode(event, tokenizer, engine, length):
    result = verify_event(engine, event)
    prefix = prompt_ids(tokenizer, event.text)
    labels = answer_ids(tokenizer, event.answer)
    marker = len(prefix) if result is not None else -1
    decision = len(prefix) - 1 if not event.supplied else -1
    ids = prefix + ([CALL] if result is not None else []) + labels
    n = len(ids) - 1
    if n > length:
        raise RejectGroup("length")
    # Token j predicts j+1. On supplied echo rows, the call is a masked input.
    first = len(prefix) - 1 + int(bool(event.supplied))
    mask = [first <= i < n for i in range(length)]
    roles = [-1] * length
    if result is not None:
        digits = len(str(abs(result.value)))
        active = ([SIGN] if result.value < 0 else []) + list(reversed(range(digits))) + [END]
        if len(active) != len(labels) or not 1 <= digits <= PLACES:
            raise ValueError("numerical position and tokenizer disagree")
        roles[marker:n] = active
    pad = [PAD] * (length - n)
    fields = fields_for(event.program if event.required else ())
    return Example(
        event,
        ids[:-1] + pad,
        ids[1:] + pad,
        mask,
        roles,
        marker,
        decision,
        result.features() if result is not None else [0.0] * RETURN_SIZE,
        fields,
    )


@dataclass(frozen=True)
class Batch:
    depth: int
    examples: tuple
    retries: dict

    @property
    def counts(self):
        return sum((x.counts for x in self.examples), Counter())

    @property
    def identity(self):
        return fingerprint(
            dict(depth=self.depth, retries=self.retries, rows=[asdict(x) for x in self.examples])
        )

    def exposure(self):
        out = self.counts
        out.update({f"replaced/{k}": v for k, v in self.retries.items()})
        for ex in self.examples:
            event = ex.event
            out[f"depth/{self.depth}/{event.family}"] += 1
            if ex.decision >= 0:
                out[f"route/{self.depth}/{'call' if event.required else 'direct'}"] += 1
            out[f"clock/{event.clock.availability}"] += 1
            if ex.position >= 0:
                value = int(event.answer)
                polarity = "negative" if value < 0 else "positive" if value else "zero"
                out[f"sign/{polarity}"] += 1
                out[f"result/{self.depth}/{polarity}"] += 1
                out[f"position/{self.depth}"] += ex.counts["places"]
                out[f"length/{len(str(abs(value)))}"] += 1
                out[f"tape/{len(event.program)}"] += 1
                for j, d in enumerate(str(abs(value))[::-1]):
                    out[f"digit/{j}/{d}"] += 1
            for slot, (op, left, right) in enumerate(ex.fields):
                if op < 0:
                    break
                out[f"op/{slot}/{op}"] += 1
                out[f"writer/{self.depth}/{op}"] += 1
                for operand, v in (("a", left), ("b", right)):
                    if v >= 0:
                        t = "literal" if v < 32 else "intermediate" if v < 32 + slot else "constant"
                        out[f"address/{slot}/{operand}/{t}"] += 1
        return out


def group(
    config,
    tokenizer,
    engine,
    split,
    family,
    index,
    stage=3,
    *,
    forbidden=frozenset(),
    ordinal=None,
    release=None,
):
    if (release is not None) != (split == "protected"):
        raise ValueError("protected scenarios require a separate release")
    seed = release.key if release is not None else config.seed
    rejected = Counter()
    for attempt in range(128):
        events = scenario(seed, split, family, index, stage=stage, retry=attempt, ordinal=ordinal)
        try:
            if len(events) != 4 or len({e.member for e in events}) != 4:
                raise ArithmeticError("incomplete contrast group")
            if release is not None and release.collides(events):
                raise RejectGroup("public comparison")
            for e in events:
                if fingerprint(e.text) in forbidden:
                    raise RejectGroup("protected")
                if split == "train" and (
                    any(withheld(x) for x in operands(e))
                    or (e.answer.lstrip("-").isdigit() and withheld(int(e.answer)))
                ):
                    raise RejectGroup("reserved")
                if split == "train" and protected(e):
                    raise RejectGroup("arithmetic")
            examples = tuple(
                encode(e, tokenizer, engine, config.training.event_length) for e in events
            )
        except RejectGroup as exc:
            rejected[str(exc)] += 1
            continue
        return examples, rejected
    raise RuntimeError(f"cannot replenish {family} within fixed retry budget: {dict(rejected)}")


def event_batch(config, tokenizer, engine, stage, index, *, forbidden=frozenset()):
    realized = []
    retries = Counter()
    choices = placements(config, stage, index)
    for slot, (family, ordinal) in enumerate(choices):
        examples, replaced = group(
            config,
            tokenizer,
            engine,
            "train",
            family,
            index * len(choices) + slot,
            stage,
            forbidden=forbidden,
            ordinal=ordinal,
        )
        realized.extend(examples)
        retries.update(replaced)
    return Batch(depth(config, stage, "event", index), tuple(realized), dict(retries))


def period(config):
    from math import gcd
    from .schedule import BAGS

    n = len(BAGS[0])
    return 4 * n // gcd(n, config.training.event_rows // 4)


def check_period(stage, counts):
    from .schedule import BAGS

    for family in set(BAGS[stage]):
        realized = [counts[f"depth/{d}/{family}"] for d in (1, 2, 3)]
        if not realized[0] or realized != [realized[0], 2 * realized[0], realized[0]]:
            raise ArithmeticError("unbalanced family by recurrent depth")
    for d in (1, 2, 3):
        calls = counts[f"route/{d}/call"]
        if (
            not calls
            or not counts[f"route/{d}/direct"]
            or not counts[f"position/{d}"]
            or not all(counts[f"result/{d}/{s}"] for s in ("positive", "negative"))
            or counts[f"writer/{d}/0"] != calls
            or any(not counts[f"writer/{d}/{op}"] for op in ((2, 3) if not stage else (2, 3, 4)))
        ):
            raise ArithmeticError("missing routed, signed or opcode supervision at a depth")
    if (
        counts["calls"] != sum(counts[f"route/{d}/call"] for d in (1, 2, 3))
        or counts["places"] != sum(counts[f"position/{d}"] for d in (1, 2, 3))
        or counts["fields"] < 4 * counts["calls"]
    ):
        raise ArithmeticError("incomplete labels or program fields")


def audit(config, tokenizer, cycles=1):
    """Enumerate complete periods and assert realized family balance at each depth."""
    from .schedule import BAGS
    from cahokia.compute.decimal import DecimalEngine

    if type(cycles) is not int or cycles not in range(1, 9):
        raise ValueError("use one to eight complete audit cycles")
    engine = DecimalEngine()
    reports = []
    size = period(config)
    for stage in range(len(BAGS)):
        counts = Counter()
        identities = []
        values = set()
        contexts = set()
        for i in range(size * cycles):
            if i % size == 0:
                cell = Counter()
            batch = event_batch(config, tokenizer, engine, stage, i)
            realized = batch.exposure()
            counts.update(realized)
            cell.update(realized)
            if i % size == size - 1:
                check_period(stage, cell)
            identities.append(batch.identity)
            for x in batch.examples:
                if x.position >= 0:
                    values.add(x.event.answer)
                contexts.add(fingerprint([x.event.text, vars(x.event.clock), x.payload]))
        reports.append(
            dict(
                stage=stage,
                identity=fingerprint(identities),
                exposure=dict(counts),
                distinct_values=len(values),
                distinct_inputs=len(contexts),
            )
        )
    return reports
