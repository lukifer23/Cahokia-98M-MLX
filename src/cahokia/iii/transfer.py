"""Paired rewording of earlier arithmetic and a disjoint fork/join program structure."""

from .batch import event_batch, encode, operands
from .config import fingerprint
from .events import Event, statement

SUPPORT = ("familiar", "fork")
OUTCOMES = ("familiar_actions", "familiar_joint", "novel_execution", "novel_joint")


def controls(config, tokenizer, engine, roots):
    """Return controls plus the exact foundation batch digests needed to call them familiar."""
    selected = []
    keys = set()
    evidence = []
    for batch_index in range(256):
        batch = event_batch(config, tokenizer, engine, 0, batch_index)
        evidence.append(batch.identity)
        for j in range(0, len(batch.examples), 4):
            candidate = [x.event for x in batch.examples[j : j + 4]]
            if candidate[0].family != "action":
                continue
            key = tuple(sorted(operands(candidate[0])))
            if key in keys:
                continue
            keys.add(key)
            selected.append(candidate)
            if len(selected) == roots:
                return (
                    tuple(reword(group, config, tokenizer, engine) for group in selected),
                    evidence,
                )
    raise ValueError("insufficient independent foundation calculations")


def reword(base, config, tokenizer, engine):
    x, y = operands(base[0])
    names = ("quartz", "slate")
    facts = f"{names[0]} holds {x}; {names[1]} holds {y}."
    first, last = base[1], base[3]
    expressions = []
    familiar = []
    tapes = []
    for i, event in enumerate((first, last)):
        op, a, b = event.program[0]
        expr = statement(op, names[a], names[b])
        expressions.append(expr)
        tapes.append((op, a, b))
        for label, text, tape, target in (
            ("get", names[a], (), base[2 * i].answer),
            ("use", expr, event.program, event.answer),
        ):
            familiar.append(
                Event(
                    fingerprint(["familiar-v1", event.root]),
                    "familiar",
                    label + str(i),
                    f"{facts} What is {text}?",
                    event.clock,
                    target,
                    tape,
                )
            )
    # The two branches read literals independently. No training family uses
    # this three-instruction graph with two intermediate inputs at the join.
    a, b = map(int, (first.answer, last.answer))
    forks = []
    for member, op, answer in (("base", 4, a * b), ("edit", 2, a + b)):
        expr = statement(op, f"({expressions[0]})", f"({expressions[1]})")
        forks.append(
            Event(
                fingerprint(["fork-v1", first.root]),
                "fork",
                member,
                f"{facts} What is {expr}?",
                first.clock,
                str(answer),
                (*tapes, (op, 32, 33)),
            )
        )
    if a * b == a + b:
        raise ArithmeticError("non-identifying composition edit")
    for event in familiar + forks:
        encode(event, tokenizer, engine, config.training.event_length)
    return dict(familiar=tuple(familiar), fork=tuple(forks))


def confirm(home, state, run, needed):
    """Only durable, actual receipts permit an exposure claim."""
    from .manager import history, receipts

    steps, committed, _, _ = history(home, state, run)
    p = state["progress"]
    count = p["advances"][0]["events"] if p["advances"] else p["cursor"]["event_steps"]
    if count < len(needed):
        raise ValueError(
            f"need at least {len(needed)} consumed foundation batches for this comparison"
        )
    seen = []
    for path in steps:
        for row in receipts(path, incomplete=True):
            if (
                row["identity"] in committed
                and row["update"] > p["opening"]
                and row["stream"] == "event"
            ):
                seen.append(row["work"])
                if len(seen) == len(needed):
                    if seen != needed:
                        raise ValueError("reference arithmetic was not consumed in this trajectory")
                    return
    raise ValueError("missing foundation receipts")
