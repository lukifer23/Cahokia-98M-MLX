"""Surface baselines on *realized* batches and executable display-order controls."""

from collections import Counter, defaultdict
import re

from cahokia.iii.batch import arithmetic, event_batch, operands
from cahokia.iii.config import fingerprint
from cahokia.iii.execution import support
from cahokia.iii.protocol import Review, scenario_plan
from cahokia.iii.scoring import VALID
from scripts.iii_foundation.__main__ import cue

FIVE = re.compile(r"\b(?:plus|minus|times|minimum|maximum)\b", re.I)


class Audit:
    """Fit lookup rules on a disjoint earlier block and score later roots, including misses."""

    def __init__(self):
        self.lookup = defaultdict(Counter)
        self.all = Counter()
        self.training = Counter()
        self.test = Counter()
        self.by_family = defaultdict(Counter)
        self.pairs = defaultdict(set)

    def observe(self, row, fit):
        event = row.event
        if event.program:
            for _, a, b in arithmetic(event):
                self.pairs[event.family].add(tuple(sorted((a, b))))
        if row.decision < 0:
            return
        wanted = event.required
        text = event.text
        pred = FIVE.search(text) is not None
        stats = Counter(
            n=1,
            positive=int(wanted),
            two=cue(text) == wanted,
            five=pred == wanted,
            misses=wanted and not pred,
            false=pred and not wanted,
        )
        if wanted:
            stats["first_op/" + str(event.program[0][0])] += 1
            stats[
                "sign/"
                + (
                    "negative"
                    if int(event.answer) < 0
                    else "positive" if int(event.answer) > 0 else "zero"
                )
            ] += 1
            stats["digits/" + str(len(event.answer.lstrip("-")))] += 1
        self.all.update(stats)
        self.by_family[event.family].update(stats)
        words = re.findall("[a-z]+", text.lower())
        shape = re.sub("[0-9]+", "N", re.sub("[a-zA-Z]+", "w", text))
        features = dict(
            tokens=row.decision,
            characters=len(text),
            bag=tuple(sorted(words)),
            grammar=shape,
            prefix=tuple(words[:2]),
            suffix=tuple(words[-2:]),
            literals=len(operands(event)),
        )
        if fit:
            self.training[wanted] += 1
            for key in features.items():
                self.lookup[key][wanted] += 1
        else:
            self.test["n"] += 1
            self.test["positive"] += wanted
            for name, value in features.items():
                counts = self.lookup.get((name, value))
                self.test[name + "/seen"] += bool(counts)
                counts = counts or self.training
                self.test[name + "/correct"] += (counts[True] > counts[False]) == wanted

    def result(self):
        shared = {
            a + "/" + b: len(x & y)
            for a, x in self.pairs.items()
            for b, y in self.pairs.items()
            if a < b
        }
        return dict(
            routing=self.all, test=self.test, by_family=self.by_family, unordered_overlap=shared
        )


def display_baseline(cfg, tok, engine):
    ans = defaultdict(Counter)
    for i in range(64):
        p = scenario_plan(cfg, tok, engine, Review(), "action", i)
        for j in (0, 1):
            direct, event = p.events[2 * j : 2 * j + 2]
            stats = ans["primary" if j == 0 else "secondary"]
            op, a, b = event.program[0]
            inputs = operands(event)
            tape = ((op, 0, 1),)
            result = engine.run(tape, inputs)
            correct = result.status == "ok" and str(result.value) == event.answer
            verified = correct and support(engine, event.program, tape, inputs) in VALID
            stats.update(
                n=1,
                correct=int(correct),
                supported=int(verified),
                two=int(cue(event.text) and not cue(direct.text)),
                five=int(bool(FIVE.search(event.text)) and not FIVE.search(direct.text)),
                forward=a < b,
                subtraction=op == 3,
                reversed_sub=op == 3 and a > b,
            )
    return ans


def forecast(cfg, tok, engine, guard, count):
    if count < 512 or count % 256:
        raise ValueError("need complete comparison periods")
    results = {}
    for stage in (1, 2, 3):
        study = Audit()
        prefix = Counter()
        order = []
        for i in range(count):
            if i % 16 == 0:
                guard()
            b = event_batch(cfg, tok, engine, stage, i)
            for ex in b.examples:
                study.observe(ex, i < count // 2)
            if i == 255:
                prefix = study.all.copy()
            order.append(b.identity)
        results[str(stage)] = dict(
            study.result(), prefix=prefix, batches=count, order=fingerprint(order)
        )
    return dict(stages=results, display=display_baseline(cfg, tok, engine))
