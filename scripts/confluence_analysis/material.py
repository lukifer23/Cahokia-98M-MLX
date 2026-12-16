"""Reconstruct resolved instruction exposures without publishing examples or values."""

from collections import Counter, defaultdict
from math import log2
import re

from cahokia.iii.batch import arithmetic, operands, protected, verify_event
from cahokia.iii.config import DIGITS, fingerprint
from cahokia.iii.events import reference
from scripts.iii_analysis.pointer import ends
from scripts.iii_probe.data import edge


def sign(n):
    return "neg" if n < 0 else "pos" if n > 0 else "zero"


def width(n):
    return len(str(abs(n)))


def features(op, a, b):
    """For signed +/- classify the actual magnitude operation in decimal."""
    if op not in (2, 3):
        raise ValueError("expected addition or subtraction")
    result = reference(op, a, b)
    large, small = sorted((abs(a), abs(b)), reverse=True)
    adding = abs(result) == large + small
    carries = borrows = extra = 0
    while large or small:
        if adding:
            extra = int(large % 10 + small % 10 + extra > 9)
            carries += extra
        else:
            extra = int(large % 10 - extra < small % 10)
            borrows += extra
        large //= 10
        small //= 10
    size = width(result)
    length = max(width(a), width(b))
    return (
        "grow" if size > length else "shrink" if size < length else "same",
        "carry" if carries else "borrow" if borrows else "none",
    )


def association(table):
    """Descriptive dependence on discrete levels, without an independence test."""
    columns = sum((Counter(x) for x in table.values()), Counter())
    n = sum(columns.values())
    if not n:
        raise ValueError("empty contingency table")
    bits = 0.0
    majority = 0
    for row in table.values():
        size = sum(row.values())
        majority += max(row.values())
        for level, count in row.items():
            if count:
                bits += count / n * log2((count * n) / (size * columns[level]))
    return dict(n=n, majority=max(columns.values()), conditional=majority, bits=bits)


class Distribution:
    """Counts of the training presentations, including rejected-group replacements."""

    def __init__(self):
        self.counts = Counter()
        self.roots = defaultdict(set)
        self.cells = defaultdict(Counter)
        self.retries = Counter()
        self.tables = defaultdict(lambda: defaultdict(Counter))
        self.edges = set()
        self.work = []

    def add(self, tok, engine, batch, *, expected=None):
        if expected is not None and (
            batch.identity != expected["work"]
            or dict(batch.exposure()) != expected["exposure"]
            or batch.depth != expected["depth"]
            or expected["stream"] != "event"
        ):
            raise ValueError("different material from the applied event")
        self.work.append(batch.identity)
        self.retries.update(batch.retries)
        for ex in batch.examples:
            e = ex.event
            family = e.family
            self.roots[family].add(e.root)
            if protected(e):
                raise ValueError("held arithmetic partition in training")
            self.counts.update(ex.counts)
            verify_event(engine, e)
            label = "required" if e.required else "supplied" if e.supplied else "direct"
            self.cells["routes/" + family][label] += 1
            clock = e.clock.availability
            self.tables["clock_family"][str(clock)][family] += 1
            self.tables["clock_route"][str(clock)][label] += 1
            self.tables["event_quartile_family"][str(e.clock.event // 1024)][
                family
            ] += 1
            if not e.supplied:
                length = ex.decision + 1
                self.tables["length_route"][str(length // 4)][label] += 1
                for cue in (
                    "minus",
                    "plus",
                    "subtract",
                    "current",
                    "Give",
                    "Find",
                    "from",
                ):
                    self.tables["cue_" + cue][str(int(cue in e.text))][label] += 1
            if not e.program:
                continue
            values = operands(e)
            steps = arithmetic(e)
            if e.required:
                at = ends(tok, e.text)
                if len(at) != len(values):
                    raise ValueError("literal run boundary drift")
                for stop, x in zip(at, values, strict=True):
                    digits = [DIGITS[int(c)] for c in str(abs(x))]
                    if (
                        ex.x[stop - len(digits) + 1 : stop + 1] != digits
                        or stop > ex.position - 3
                    ):
                        raise ValueError("digit segmentation drift")
                    self.counts["literal_ends"] += 1
                op, left, right = e.program[0]
                direction = (
                    "same"
                    if left == right
                    else "forward" if left < right else "reverse"
                )
                self.tables["family_direction"][family][direction] += 1
                self.tables["position_width"][str(ex.position // 4)][
                    str(width(int(e.answer)))
                ] += 1
                self.tables["family_width"][family][str(width(int(e.answer)))] += 1
                self.tables["depth_op"][str(batch.depth)][str(op)] += 1
                if family == "action":
                    names = re.findall(r"\b([A-Za-z]+)=", e.text)
                    if len(names) != len(at) or max(left, right) >= len(at):
                        raise ValueError("unknown named display")
                    for role, pos in (("lhs", left), ("rhs", right)):
                        self.tables["name_role"][names[pos]][role] += 1
                    for pos in set(range(len(names))) - {left, right}:
                        self.cells["distractors"][str(pos)] += 1
                    tail = e.text[e.text.rfind("=") :]
                    cue = next(
                        (
                            k
                            for k in (
                                "subtracted from",
                                "taking",
                                "after subtracting",
                                "reduced by",
                                "the difference",
                                "less",
                                "minus",
                                "plus",
                                "times",
                            )
                            if k in tail
                        ),
                        "other",
                    )
                    self.tables["template_direction"][cue][direction] += 1
            for i, (op, a, b) in enumerate(steps):
                self.edges.add(edge(a, b))
                value = reference(op, a, b)
                s = sign(value)
                opname = str(op)
                kind = "supplied" if e.supplied else "writer"
                self.cells[f"instructions/{kind}/{family}/{op}"][s] += 1
                if i == len(steps) - 1:
                    self.cells[f"final/{family}/{op}"][sign(int(e.answer))] += 1
                if op not in (2, 3):
                    continue
                for scope in (family, "all_writer" if e.required else "all_supplied"):
                    self.tables["operation_sign/" + scope][opname][s] += 1
                if e.required and family != "visible":
                    self.tables["operation_sign/other_writer"][opname][s] += 1
                self.cells[f"width/{family}/{op}/{width(value)}"][s] += 1
                self.cells[f"operands/{family}/{op}/{sign(a)}/{sign(b)}"][s] += 1
                for trait in features(op, a, b):
                    self.cells[f"traits/{family}/{op}/{trait}"][s] += 1

    def report(self):
        return dict(
            batches=len(self.work),
            work=fingerprint(self.work),
            counts=dict(self.counts),
            roots={k: len(v) for k, v in self.roots.items()},
            retries=dict(self.retries),
            distinct_edges=len(self.edges),
            cells=dict(self.cells),
            tables={k: dict(v) for k, v in self.tables.items()},
            associations={k: association(v) for k, v in self.tables.items()},
        )
