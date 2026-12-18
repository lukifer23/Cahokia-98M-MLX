"""One transition review, one primary review, two matched diagnostic and research passes."""

from dataclasses import replace
from time import monotonic

from cahokia.iii.artifacts import check, read_json, sign, write_json
from cahokia.iii.config import fingerprint
from cahokia.iii.evaluation import evaluate, language
from cahokia.iii.objectives import event_work, text_work
from cahokia.iii.protocol import Review, verify_scope, panel
from cahokia.iii.provenance import binding
from cahokia.iii.snapshots import digests
from scripts.binding import analysis, assessment as diagnostics
from scripts.confluence.review import focused
from scripts.confluence_analysis import (
    behavior,
    completion,
    crossed,
    gradients,
    managed,
    reading,
    retention,
    standard,
    transfer,
)
from scripts.retention import diagnostics as previous, extended_worker as ext
from . import (
    custody as c,
    judgement,
    material,
    migration,
    panel as independent,
    release,
    research,
    score,
    semantic,
    spec,
)


def review(plan, i, x, b, practice, net, guard, show):
    state = x.trail.state
    transition = plan["job"] == "baseline"
    src = x.incoming if transition else replace(x.parent, directory=x.folder, state=state)
    if (
        x.trail.pending
        or state["update"] != (spec.BASE if transition else spec.END)
        or x.trail.progress.cursor != (spec.START if transition else spec.FINAL)
    ):
        raise PermissionError("missing verified milestone")
    c.check_pin(src, (x.historical.folder if transition else x.folder) / "checkpoints")
    ctx = dict(binding(src.run, state), decision=plan["identity"], ledger=i)
    tok, engine = b.corpus.tokenizer, practice.engine
    ev = plan["evaluation"]
    archived = {}

    def run(name, protocol, scope):
        show(name)
        observer = semantic.Capture(net)
        captured = []

        def done(n, total):
            captured.append(observer.drain())
            if n % 64 == 0:
                show(name, roots=n, total=total)

        raw = evaluate(observer, b.corpus, protocol, ctx, guard=guard, progress=done)
        verify_scope(raw, scope)
        path = x.folder / name / (raw["identity"] + ".json")
        write_json(path, raw)
        record = check(read_json(path), raw["identity"])
        show("semantic-" + name)
        archived[name] = semantic.check(net, tok, engine, protocol, record, captured, guard)
        return record

    dev = run("reviews", Review(), x.matched.seal["data"]["development"])
    show("focused")
    focus = focused(net, tok, engine, guard)
    measured = judgement.review_result(b, x, dev, focus, guard, transition=transition)
    write_json(x.folder / "focused" / f"{i}.json", sign(dict(binding=ctx, measurement=measured)))
    transfer.check_scope(ev["transfer"], dev["panel"])
    held = run("transfer", transfer.TRANSFER, ev["transfer"])
    if {r["scenario"] for r in dev["roots"]} & {r["scenario"] for r in held["roots"]}:
        raise ValueError("overlapping root namespaces")
    audit = managed.evidence(410)["data"]
    blocked = set(map(tuple, audit["excluded"]))
    scope = crossed.seal(practice.cfg, tok, engine, blocked, guard)
    if ev["crossed"] != scope["material"] or fingerprint(scope) != fingerprint(audit["crossed"]):
        raise ValueError("different arithmetic challenges")
    rows = []
    for j, group in enumerate(crossed.generate(blocked)):
        if j % 8 == 0:
            show("crossed", roots=j)
        rows.append([crossed.observe(net, tok, engine, e, guard) for e in group])
    arithmetic = crossed.summarize(rows)
    if arithmetic["groups"] != 64 or arithmetic["counts"]["autonomous/all"]["n"] != 896:
        raise ValueError("wrong arithmetic denominator")
    show("historical")
    history = previous.held_states(net, tok, engine, ev["state"], guard)
    show("order-and-time")
    contrasts = ext.order_and_time(x, net, tok, engine, dev, guard)
    return dict(
        development=measured,
        transfer_review=held["identity"],
        transfer=standard.transfer(held),
        contrasts=contrasts,
        state=history,
        arithmetic=arithmetic,
        observations=rows,
        semantic=archived,
        transition=transition,
        composition=False,
    )


def objective(stepper, x, b, practice, guard):
    """Match first and last compositional event at each depth and nearest equal-depth text."""
    cfg = practice.cfg
    p = spec.START
    selected = []
    for row in x.trail.rows:
        stream, j, d = p.next(cfg)
        if stream == "text" or (j >= material.current.ALIGNED and j % 16 // 4 in (2, 3)):
            selected.append(
                dict(
                    update=row["update"],
                    stream=stream,
                    depth=d,
                    index=p.text_steps if stream == "text" else j,
                )
            )
        p = p.applied(cfg)
    results = []
    base = ext.Practice(x.control, b.corpus)
    for event, adj in gradients.selected(selected):
        j, d = event["index"], event["depth"]
        text = text_work(*b.corpus.batch(adj["index"] * 4096, 4096, 1024), d)
        if text.identity != x.prepared["work"][adj["update"] - spec.BASE - 1]:
            raise ValueError("changed natural derivative")
        fn = gradients.projected(stepper.model, d)
        control = ext.prepared_event(
            cfg,
            b.corpus.tokenizer,
            practice.engine,
            j,
            d,
            base.blocked,
            base.forbidden,
            x.control.prepared,
        )
        candidate = event_work(practice.batch(j), cfg.training.event_microbatch)
        for name, work, ref in (
            ("control", control, material.source_order(x.historical)),
            ("candidate", candidate, x.trail.rows),
        ):
            if work.identity != ref[event["update"] - spec.BASE - 1]["work"]:
                raise ValueError("mismatched procedural derivative")
            stats = gradients.breakdown(stepper, work, text, fn, guard)
            results.append(
                dict(
                    arm=name,
                    depth=d,
                    update=event["update"],
                    work=work.identity,
                    text=text.identity,
                    **stats,
                )
            )
        if results[-1]["text_norm"] != results[-2]["text_norm"]:
            raise ArithmeticError("changed equal-depth adjacent natural gradient")
    return results


def probe(plan, x, b, practice, stepper, source, ref, guard, show):
    net = stepper.model
    tok, engine = b.corpus.tokenizer, practice.engine
    show("roles")
    roles = behavior.roles(net, tok, engine, guard)
    for name in ("away", "deducted"):
        v = roles["summary"][name]
        target = ref["development"]["focus"][name]["counts"]
        if (v["calls"], v["joint"], v["marker"]["counts"]["supported"]) != (
            target["required_call"],
            target["joint"],
            target["marker_supported"],
        ):
            raise ValueError("different grammar measurements")
    out = dict(roles=roles, source=source.describe())
    show("role-depth")
    out["depth"] = behavior.depth_probe(net, tok, engine, guard, roles["observations"])
    out["depth_effects"] = transfer.depth_effects(out["depth"], roles["summary"])
    show("program-traces")
    out["programs"] = behavior.development(net, tok, engine, source.review, guard)
    meta, plans = retention.inputs(dict(b.refs, current=source), b.corpus, engine)
    if meta != managed.evidence(415)["data"]["material"]:
        raise ValueError("changed retention prompts")
    out["clock"] = previous.clock_codes(net, plans)
    show("depth-cases")
    out["cases"] = diagnostics.depth_cases(net, tok, engine, plans, source.review, guard)
    show("display-response")
    out["response"] = diagnostics.state_response(net, tok, engine, plans, guard)
    out["routing"] = retention.routes(
        net, plans, source.review, tok, engine, guard, lambda n: show("routing", roots=n)
    )
    show("numerical")
    roots = crossed.generate(set(map(tuple, managed.evidence(410)["data"]["excluded"])))
    out["numerical"] = reading.collect(net, tok, engine, roots, ref["observations"], guard)
    native = source.review["documents"]
    depths = {}
    for d in (2, 1, 3):
        show("language", depth=d)
        t = monotonic()
        docs = language(net, b.corpus, d, guard=guard)
        depths[str(d)] = dict(
            seconds=monotonic() - t,
            documents=docs,
            **retention.document_changes(native, docs, identical=d == 2),
        )
    out["language"] = depths
    cuts = completion.measure(
        net,
        b.corpus,
        plan["evaluation"]["completion"],
        guard,
        lambda n: show("continuations", documents=n),
    )
    out["continuations"] = cuts
    show("syntax")
    out["practical"] = diagnostics.practical(net, b.corpus, cuts, guard)
    show("displacement")
    origin = x.control.parent if plan["job"] == "probe-control" else x.parent
    out["movement"] = gradients.displacement(net, stepper.opt, origin, {}, guard)
    out["movement_from"] = origin.state["identity"]
    show("objective")
    out["objective"] = objective(stepper, x, b, practice, guard)
    analysis.check_probe(out, ref)
    return out


def verify(x, b, practice, guard, show):
    show("regenerate")
    engine, tok = practice.engine, b.corpus.tokenizer
    rebuilt = material.build(b, x.historical, engine, guard, show)
    if fingerprint(rebuilt) != fingerprint(x.prepared):
        raise ValueError("material did not reproduce")
    groups = independent.unpack(rebuilt["research"])
    show("independent-scoring")
    for name in ("baseline", "review"):
        data, dev, held = judgement.records(x, name)
        fresh = judgement.review_result(
            b, x, dev, data["development"]["focus"], guard, transition=name == "baseline"
        )
        if c.wire(fresh) != data["development"]:
            raise ValueError("independent historical review failed")
        for sub, protocol, record in (
            ("reviews", Review(), dev),
            ("transfer", transfer.TRANSFER, held),
        ):
            audit = data["semantic"][sub]
            checked = semantic.recount(
                panel(practice.cfg, tok, engine, protocol), record, audit["programs"], engine, guard
            )
            if fingerprint(checked) != fingerprint(audit):
                raise ValueError("native semantic replay failed")
    show("independent-research")
    measurements = []
    for arm in ("control", "candidate"):
        item = release.evidence(x.history.done["research-" + arm])["data"]
        expected = x.trail.state["identity"] if arm == "candidate" else c.binding.CONTROL
        if item["observed"] != expected or item["research"] != x.prepared["summary"]["research"]:
            raise ValueError("incorrect matched research source")
        research.replay(item["responses"], groups, tok, engine, guard, arm == "candidate")
        measurements.append(item["responses"])
    tests = score.compare(groups, *measurements)
    show("independent-decision")
    summary = judgement.compare(x, data, dev, held)
    return dict(
        complete=True,
        decision=summary,
        independent=tests,
        eligible=summary["outcome"]["passed"] and tests["passed"],
        manifest=fingerprint(rebuilt),
        order=fingerprint([r["work"] for r in x.trail.rows]),
    )


def measure(plan, i, x, b, practice, stepper, guard, show):
    job = plan["job"]
    if job in ("baseline", "review"):
        return review(plan, i, x, b, practice, stepper.model, guard, show)
    if job == "verify":
        return verify(x, b, practice, guard, show)
    control = job.endswith("-control")
    if control:
        source = c.binding.control_source(x.control)
        ref = x.control.review_data
        restored = ext.Practice(x.control, b.corpus)
        stepper, p = migration.reload(b, restored, source.run, source.state, source.pin)
    else:
        ref, dev, _ = judgement.records(x)
        source = replace(x.parent, review=dev, state=x.trail.state, directory=x.folder)
        restored, p = practice, x.trail.progress
    stepper.model.eval()
    if job.startswith("probe-"):
        result = probe(plan, x, b, practice, stepper, source, ref, guard, show)
    elif job.startswith("research-"):
        groups = independent.unpack(x.prepared["research"])
        rows = research.measure(stepper.model, b, practice.engine, groups, not control, guard, show)
        result = dict(
            observed=source.state["identity"],
            research=x.prepared["summary"]["research"],
            responses=rows,
        )
    else:
        raise ValueError("unregistered assessment")
    if (
        digests(stepper.model, stepper.opt) != source.state["tensors"]
        or restored.proof(stepper, p) != source.state["next"]
    ):
        raise ArithmeticError("changed diagnostic source")
    return result
