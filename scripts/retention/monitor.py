"""Private fixed checks have no early-selection or training role."""

from collections import defaultdict
from dataclasses import asdict
from time import monotonic
import random

from cahokia.iii.artifacts import sign, write_json, read_json, check
from cahokia.iii.config import fingerprint
from cahokia.iii.protocol import Review, TIERS, verify_scope, validate
from scripts.confluence_analysis import crossed, managed, standard
from . import custody

INTERIM = Review(roots=8)


def long_panel():
    material = managed.evidence(410)["data"]
    groups = crossed.generate(set(map(tuple, material["excluded"])))
    selected = []
    for group in groups:
        target = 5 + len(selected) % 2
        negative = len(selected) % 4 < 2
        matches = [
            e
            for e in group
            if len(e.answer.lstrip("-")) == target and e.answer.startswith("-") == negative
        ]
        if matches:
            selected.append(matches[(len(selected) // 2) % len(matches)])
        if len(selected) == 16:
            break
    if len(selected) != 16 or len({e.root for e in selected}) != 16:
        raise ValueError("incomplete fixed long-result panel")
    return selected


def key(panel):
    return fingerprint([asdict(e) for e in panel])


def summarize(record, rows):
    grouped = defaultdict(list)
    for root in record["roots"]:
        for row in root["rows"]:
            route = standard.conditions(row)
            grouped[route].append(row)
            grouped[root["family"] + "/" + route].append(row)
    return dict(
        conditions={k: standard.section(v) for k, v in grouped.items()},
        long_results=dict(
            n=len(rows),
            joint=sum(x["autonomous"]["joint"] for x in rows),
            verified=sum(x["verified"]["exact"] for x in rows),
        ),
    )


def validate_check(row, run, expected):
    i = row["ledger"]
    u = row["update"] - 1
    item = check(read_json(custody.folder() / "checks" / f"{i}-{u}.json"), row["intermediate"])
    ctx = dict(ledger=i, decision=row["decision"], chain=row["previous"], update=u)
    r = item["review"]
    validate(r)
    verify_scope(r, expected["intermediate"])
    if (
        r["binding"] != dict(ctx, run=run)
        or item["context"] != ctx
        or expected["long"] != item["panel"]
        or len(item["long"]) != 16
        or item["summary"] != summarize(r, item["long"])
        or item["unchanged"]["next"]["work"] != row["work"]
    ):
        raise ValueError("changed or misplaced intermediate assessment")
    return item


def observe(stepper, practice, p, plan, i, chain, guard, *, fixed):
    import mlx.core as mx
    from cahokia.iii.evaluation import evaluate
    from cahokia.iii.snapshots import digests

    net = stepper.model
    ctx = dict(ledger=i, decision=plan["identity"], chain=chain, update=p.update)
    ev = plan["evaluation"]

    def snapshot():
        return dict(
            tensors=digests(net, stepper.opt),
            next=practice.proof(stepper, p),
            random=fingerprint([random.getstate(), [a.tolist() for a in mx.random.state]]),
            cursor=vars(p.cursor),
        )

    start = monotonic()
    before = snapshot() if fixed else None
    net.eval()
    try:
        record = evaluate(
            net,
            practice.corpus,
            INTERIM if fixed else Review(roots=TIERS["health"]),
            dict(ctx, run=plan["run"]),
            guard=guard,
        )
        verify_scope(record, ev["intermediate" if fixed else "health"])
        if fixed:
            panel = long_panel()
            if key(panel) != ev["long"]:
                raise ValueError("different long-result roots")
            rows = [
                crossed.observe(net, practice.corpus.tokenizer, practice.engine, e, guard)
                for e in panel
            ]
    finally:
        net.train()
    if fixed:
        if before != snapshot():
            raise ArithmeticError("intermediate review mutated training state")
        item = sign(
            dict(
                context=ctx,
                review=record,
                panel=key(panel),
                long=rows,
                summary=summarize(record, rows),
                unchanged=before,
            )
        )
    else:
        item = sign(dict(ctx, review=record))
    path = custody.folder() / ("checks" if fixed else "periodic") / f"{i}-{p.update}.json"
    write_json(path, item)
    check(read_json(path), item["identity"])
    guard(40)
    return item["identity"], [p.update, monotonic() - start]
