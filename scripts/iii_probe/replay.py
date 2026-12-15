"""Reconstruct the insertion treatment, its paired review and positional controls."""

from collections import Counter
from itertools import product

from cahokia.iii.artifacts import check
from cahokia.iii.batch import event_batch, operands
from scripts.iii_route.practice import FIRST
from cahokia.iii.execution import support
from scripts.iii_route import display, fit, report, three
from scripts.iii_route.fit_scores import unpack
from scripts.iii_route.study import triple
from .data import assemble

REPORT = "15feedf2c8e4ec5026f15a55dc04e3b222b88674cc7d221af7a6bab2a31d8368"


def positional(groups, engine, guard):
    counts = {f"{a}/{b}": Counter() for a, b in product(range(3), repeat=2)}
    for group in groups:
        guard()
        for e in group[1::2]:
            inputs = operands(e)
            if len(inputs) != 3 or e.program[0][0] != 3:
                raise ValueError("expected three literals and subtraction")
            for a, b in product(range(3), repeat=2):
                tape = ((3, a, b),)
                result = engine.run(tape, inputs)
                if result.status != "ok":
                    raise ValueError("invalid fixed baseline")
                if str(result.value) == e.answer:
                    counts[f"{a}/{b}"][support(engine, e.program, tape, inputs)] += 1
    return counts


def prepare(cfg, corpus, engine, prod, parent, run, state, guard):
    frozen = three.freeze(cfg, corpus, engine, parent, prod, guard)
    check(frozen, triple.evidence("prepare-triple")["identity"])
    tok = corpus.tokenizer
    same = 0
    freq = Counter()
    previous = []
    for ix, changes in frozen["policy"].items():
        guard()
        old = event_batch(cfg, tok, engine, 0, int(ix))
        changed = three.apply(cfg, tok, engine, old, changes)
        for slot, _ in changes:
            group = [x.event for x in changed.examples[slot * 4 : slot * 4 + 4]]
            previous.append(group)
            u, v = (e.program[0] for e in group if e.required)
            same += int({u[0], v[0]} == {2, 3} and u[1:] == v[1:][::-1])
            sub = u if u[0] == 3 else v
            freq[f"{sub[1]}/{sub[2]}"] += 1
    if same != 128 or sum(freq.values()) != 128:
        raise ValueError("unexpected historical contrast")
    # Also block contextual copies of any standard or inserted continuation rows.
    for i in range(FIRST, FIRST + 256):
        guard()
        previous.append(
            [
                x.event
                for x in event_batch(cfg, tok, engine, 0, i).examples
                if x.event.family == "action"
            ]
        )
    check(
        report.compare(
            triple, cfg, prod, parent, run, state, tok, engine, triple.decision(388), 388, guard
        ),
        REPORT,
    )
    displays, digest, shared = display.panel(cfg, tok, engine, guard)
    if digest != frozen["summary"]["panel"] or shared != 16:
        raise ValueError("display panel changed")
    for groups in fit.receipt("prepare-fit")[2]["panel"].values():
        previous.extend([unpack(x) for x in group] for group in groups)
    return dict(
        replayed=REPORT,
        exposure=frozen["summary"],
        same_pair_changed_opcode=same,
        subtraction=freq,
        majority=min(freq, key=lambda k: (-freq[k], k)),
        fixed=positional(displays, engine, guard),
        **assemble(cfg, tok, engine, displays, previous, guard),
    )
