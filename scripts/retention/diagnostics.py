"""Use the frozen diagnostic and transfer panels on both elementary endpoints."""

from collections import Counter, defaultdict
from dataclasses import asdict
import math
from statistics import median
from time import monotonic

from cahokia.data.tokenizer import CONTROLS
from cahokia.iii.artifacts import check, read_json, write_json
from cahokia.iii.batch import operands
from cahokia.iii.config import fingerprint, TURN
from cahokia.iii.protocol import verify_scope
from cahokia.iii.provenance import binding
from scripts.confluence_analysis import (
    completion,
    crossed,
    gradients,
    managed,
    patterns,
    reading,
    retention,
    standard,
    supplement,
    transfer,
)
from scripts.confluence_analysis.probe import observe
from scripts.confluence_next import stage_material
from scripts.iii_refine.replay import ask
from . import custody as c, curriculum, judgment, material


def held_states(net, tok, engine, scope, guard):
    results = {}
    for split in ("development", "transfer"):
        groups = list(material.state_panel(net.config.seed, split))
        if fingerprint([[asdict(e) for e in g] for g in groups]) != scope[split]:
            raise ValueError("changed current and historical contrasts")
        rows = []
        for g in groups:
            members = {}
            for e in g:
                r, raw = ask(net, tok, engine, e, guard)
                visible = list(map(str, operands(e)))
                members[e.member] = dict(
                    clean=r["clean"],
                    called=r["called"],
                    stopped=r["stopped"],
                    newest=raw["text"] == visible[-1],
                    other_visible=raw["text"] in visible and raw["text"] != e.answer,
                )
            rows.append(dict(root=g[0].root, members=members))
        judgment.state_counts(rows)
        results[split] = rows
    return results


def clock_codes(net, plans):
    """Measure actual float32 features and the bfloat16 projection at both native passes."""
    import mlx.core as mx

    cases = [r for r in plans if r.family == "time"]
    if len(cases) != 64 or any(
        [e.member for e in r.events] != ["before", "equal", "after", "missing"] for r in cases
    ):
        raise ValueError("incorrect temporal contrasts")
    clocks = mx.array([e.clock.features() for r in cases for e in r.events], mx.float32)
    out = {}

    def measure(v):
        shaped = v.astype(mx.float32).reshape(64, 4, -1)
        pairs = {}
        for k, a, b in (("boundary", 0, 1), ("above", 1, 2), ("missing", 1, 3)):
            diff = shaped[:, a] - shaped[:, b]
            distance = mx.sqrt(mx.sum(diff**2, axis=1)).tolist()
            pairs[k] = dict(
                n=len(distance),
                aliased=distance.count(0.0),
                minimum=min(distance),
                median=median(distance),
                maximum=max(distance),
            )
        return pairs

    out["features"] = measure(clocks)
    for j in (0, 1):
        step = mx.broadcast_to(mx.array([math.log1p(j), math.sin(j), math.cos(j)]), (256, 3))
        projected = net.clock(mx.concatenate([step, clocks], 1))
        out[str(j + 1)] = measure(projected.astype(mx.bfloat16))
    return out


def local_gradients(stepper, b, x, practice, guard):
    """Cross both curricula at both endpoints. No optimizer application or change of labels."""
    from cahokia.iii.objectives import event_work, text_work

    cfg = practice.cfg
    tok, engine = b.corpus.tokenizer, practice.engine
    order = []
    cursor = b.initial.cursor
    for ref in b.rows:
        stream, index, d = cursor.next(cfg)
        order.append(
            dict(
                update=ref["update"],
                stream=stream,
                depth=d,
                index=cursor.text_steps if stream == "text" else index,
            )
        )
        cursor = cursor.applied(cfg)
    blocked = set(map(tuple, b.old["blocked"]))
    forbidden = set(b.old["forbidden"])
    results = []
    last = 0
    for e, t in gradients.selected(order):
        d = e["depth"]
        if d != last:
            fn = gradients.projected(stepper.model, d)
            last = d
        j = e["index"]
        text = text_work(*b.corpus.batch(t["index"] * 4096, 4096, 1024), d)
        if text.identity != b.rows[t["update"] - material.BASE - 1]["work"]:
            raise ValueError("different adjacent natural work")
        old, _ = stage_material.accepted(cfg, tok, engine, j, blocked, forbidden)
        revised = curriculum.examples(cfg, tok, engine, j, practice.blocked, practice.forbidden)
        for arm, batch, rows in (("control", old, b.rows), ("candidate", revised, x.trail.rows)):
            work = event_work(batch, cfg.training.event_microbatch)
            if work.identity != rows[e["update"] - material.BASE - 1]["work"]:
                raise ValueError("unmatched event derivative")
            result = gradients.breakdown(stepper, work, text, fn, guard)
            results.append(
                dict(
                    event=j,
                    arm=arm,
                    depth=d,
                    matched=fingerprint([work.identity, text.identity]),
                    **result,
                )
            )
        if results[-1]["text_norm"] != results[-2]["text_norm"]:
            raise ArithmeticError("gradient control changed")
    return results


def probe(plan, i, b, x, practice, stepper, source, focus, guard, progress):
    costs = {}
    start = monotonic()

    def report(name, **extra):
        guard()
        if name:
            costs[name] = monotonic() - start
        progress(name or "crossed", **extra)

    audit = managed.evidence(410)["data"]
    if plan["evaluation"]["crossed"] != audit["crossed"]["material"]:
        raise ValueError("unregistered challenge")
    # Both are integrated elementary endpoints. Use the common corrected origin
    # for displacement, and the signed focal evidence already measured on each.
    out = observe(
        plan["job"],
        source,
        stepper,
        {},
        b.source,
        b.corpus,
        practice.engine,
        audit,
        guard,
        report,
        costs,
        focus=focus,
    )
    roots = crossed.generate(set(map(tuple, audit["excluded"])))
    net = stepper.model
    tok, engine = b.corpus.tokenizer, practice.engine
    out["numerical"] = reading.collect(net, tok, engine, roots, out["observations"], guard)
    report("numerical")
    meta, plans = retention.inputs(dict(b.refs, current=source), b.corpus, engine)
    if meta != managed.evidence(415)["data"]["material"]:
        raise ValueError("different perturbation panel")
    out["routing"] = retention.routes(
        net, plans, source.review, tok, engine, guard, lambda n: progress("routing", roots=n)
    )
    out["clock"] = clock_codes(net, plans)
    report("clock")
    out["state"] = held_states(net, tok, engine, plan["evaluation"]["state"], guard)
    out["depth_effects"] = transfer.depth_effects(out["depth"], out["roles"]["summary"])
    report("state")
    out["local"] = local_gradients(stepper, b, x, practice, guard)
    report("matched-gradients")
    out = c.wire(out)
    out["corrected"] = supplement.paired(managed.evidence(422)["data"], out)
    replay_probe(out)
    return out


def replay_probe(data):
    arithmetic = crossed.summarize(data["observations"])
    if (
        fingerprint(arithmetic) != fingerprint(data["arithmetic"])
        or arithmetic["groups"] != 64
        or arithmetic["counts"]["autonomous/all"]["n"] != 896
        or data["numerical"]["all"]["n"] != 896
        or len(data["local"]) != 12
        or data["depth_effects"] != transfer.depth_effects(data["depth"], data["roles"]["summary"])
    ):
        raise ValueError("unreconciled diagnostic")
    for k, n in supplement.SIZES.items():
        groups = Counter()
        samples = data["roles"]["observations"][k]
        for r in samples:
            groups[r["group"]] += int(r["joint"])
        measured = data["roles"]["summary"][k]
        if (
            len(samples) != n
            or len(groups) != 32
            or list(groups.values()) != measured["hits"]
            or sum(groups.values()) != measured["joint"]
            or fingerprint(list(groups)) != measured["group_order"]
        ):
            raise ValueError("different held grammar roots")
    for split in ("development", "transfer"):
        judgment.state_counts(data["state"][split])


def repetitions(tokens):
    out = Counter(
        n=1, controls=int(any(t < len(CONTROLS) for t in tokens)), turn=int(TURN in tokens)
    )
    for n in (1, 2, 3, 4):
        out["triple_" + str(n)] = int(
            any(
                tokens[i : i + n] == tokens[i + n : i + 2 * n] == tokens[i + 2 * n : i + 3 * n]
                for i in range(len(tokens) - 3 * n + 1)
            )
        )
    return out


def practical(net, corpus, results, guard):
    """First eligible cut of each document. Compare repetition with the actual continuation."""
    known = {r["group"]: r["cuts"][0] for r in results["rows"]}
    counts = defaultdict(Counter)
    for domain, group, _, _, ids in corpus.documents():
        if group not in known:
            continue
        p = known[group]["position"]
        predicted = completion.generate(net, ids[max(0, p - completion.PREFIX) : p], guard)
        target = ids[p : p + completion.LENGTH]
        if completion.grade(predicted, target) != known[group]["score"]:
            raise ArithmeticError("different natural completion")
        for d in (domain, "pooled"):
            for label, tokens in (("reference", target), ("generated", predicted)):
                counts[d + "/" + label].update(repetitions(tokens))
    if counts["pooled/generated"]["n"] != len(known):
        raise ValueError("unmatched natural generation samples")
    return dict(counts)


def held(plan, i, b, practice, net, source, guard, progress):
    from cahokia.iii.evaluation import evaluate, language

    ev = plan["evaluation"]
    transfer.check_scope(ev["transfer"], source.review["panel"])
    ctx = dict(binding(source.run, source.state), decision=plan["identity"], ledger=i)
    record = evaluate(
        net,
        b.corpus,
        transfer.TRANSFER,
        ctx,
        guard=guard,
        progress=lambda n, total: progress("transfer", roots=n) if n % 64 == 0 else None,
    )
    verify_scope(record, ev["transfer"])
    if {r["scenario"] for r in record["roots"]} & {r["scenario"] for r in source.review["roots"]}:
        raise ValueError("development scenario in transfer")
    write_json(c.folder() / "transfer" / (record["identity"] + ".json"), record)
    by_depth = {}
    for d in (2, 1, 3):
        progress("language", depth=d)
        docs = record["documents"] if d == 2 else language(net, b.corpus, d, guard=guard)
        by_depth[str(d)] = dict(
            documents=docs,
            **retention.document_changes(source.review["documents"], docs, identical=d == 2),
        )
    outputs = completion.measure(
        net, b.corpus, ev["completion"], guard, lambda n: progress("continuations", documents=n)
    )
    progress("repetition")
    data = dict(
        source=source.describe(),
        transfer=record["identity"],
        depths=by_depth,
        completion=outputs,
        standard=standard.transfer(record),
        patterns=patterns.summarize(record),
        repetition=practical(net, b.corpus, outputs, guard),
    )
    record = transfer_record(plan, i, source, data)
    paired = {}
    for j, name in enumerate(transfer.ARMS, 423):
        progress("paired", arm=name)
        prior = managed.evidence(j)["data"]
        ref = b.source if name == "corrected" else b.refs[name]
        before = transfer.transfer_record(j, managed.ticket(j), ref, prior)
        paired[name] = dict(
            results=standard.paired_transfer(before, record),
            generation=completion.paired(prior["completion"]["rows"], outputs["rows"]),
        )
    return dict(data, paired=paired)


def transfer_record(plan, i, source, data):
    record = check(
        read_json(c.folder() / "transfer" / (data["transfer"] + ".json")), data["transfer"]
    )
    verify_scope(record, plan["evaluation"]["transfer"])
    comp = data["completion"]
    if (
        record["binding"]
        != dict(binding(source.run, source.state), ledger=i, decision=plan["identity"])
        or data["source"] != source.describe()
        or data["depths"]["2"]["documents"] != record["documents"]
        or standard.transfer(record) != data["standard"]
        or patterns.summarize(record) != data["patterns"]
        or completion.summarize(comp["rows"], plan["evaluation"]["completion"]) != comp["summary"]
    ):
        raise ValueError("wrong held assessment records")
    return record
