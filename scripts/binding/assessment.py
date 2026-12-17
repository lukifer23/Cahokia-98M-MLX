"""Fixed-endpoint development assessment and independent, read-only supplements."""

import ast
from collections import Counter, defaultdict
from dataclasses import replace
from time import monotonic

from cahokia.iii.artifacts import check, read_json, sign, write_json
from cahokia.iii.config import fingerprint
from cahokia.iii.evaluation import evaluate, language
from cahokia.iii.inference import intervention
from cahokia.iii.objectives import event_work, text_work
from cahokia.iii.protocol import Review, TOKENS, verify_scope
from cahokia.iii.provenance import binding
from cahokia.iii.scoring import grade
from cahokia.iii.snapshots import digests, inspect, restore
from cahokia.iii.training import Stepper, new_optimizer
from cahokia.training.milestones import pin_checkpoint
from scripts.confluence.model import Confluence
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
from scripts.iii_pair.worker import verify_rolls
from scripts.iii_select.learn import load
from scripts.retention import assessment as prior, diagnostics, extended_worker as ext
from . import analysis, custody as c, material


def review(plan, i, x, b, practice, net, guard, limits, show):
    state = x.trail.state
    cfg = practice.cfg
    if (
        x.trail.pending
        or state["update"] != material.END
        or not x.trail.progress.cursor.in_band(cfg, practice.total)
    ):
        raise PermissionError("incomplete training")
    verify_rolls(x.folder, cfg, x.parent.run, state)
    limits.space()
    pins = x.folder / "pins"
    pin = pins / "endpoint"
    if pin.resolve() != pin:
        raise ValueError("redirected milestone")
    if not pin.exists():
        pin_checkpoint(x.folder / "checkpoints", pins, "endpoint")
    if inspect(pin, cfg, x.parent.run, expected=state["identity"]) != state:
        raise ValueError("different endpoint")
    ctx = dict(binding(x.parent.run, state), decision=plan["identity"], ledger=i)
    tok, engine = b.corpus.tokenizer, practice.engine
    ev = plan["evaluation"]
    if (
        fingerprint(material.locks(cfg, tok, engine, b, x.control, guard))
        != x.prepared["summary"]["reserved"]
    ):
        raise ValueError("changed exclusions")

    def assess_panel(name, protocol, scope):
        show(name)
        record = evaluate(
            net,
            b.corpus,
            protocol,
            ctx,
            guard=guard,
            progress=lambda n, _: show(name, roots=n) if n % 64 == 0 else None,
        )
        verify_scope(record, scope)
        path = x.folder / name / (record["identity"] + ".json")
        write_json(path, record)
        return check(read_json(path), record["identity"])

    dev = assess_panel("reviews", Review(), x.matched.seal["data"]["development"])
    show("focused")
    focus = focused(net, tok, engine, guard)
    measured = prior.review_result(b, replace(x.matched, trail=x.trail), dev, focus, guard)
    write_json(x.folder / "focused" / f"{i}.json", sign(dict(binding=ctx, measurement=measured)))
    transfer.check_scope(ev["transfer"], dev["panel"])
    held = assess_panel("transfer", transfer.TRANSFER, ev["transfer"])
    if {r["scenario"] for r in dev["roots"]} & {r["scenario"] for r in held["roots"]}:
        raise ValueError("overlapping root namespaces")
    audit = managed.evidence(410)["data"]
    blocked = set(map(tuple, audit["excluded"]))
    scope = crossed.seal(cfg, tok, engine, blocked, guard)
    if ev["crossed"] != scope["material"] or fingerprint(scope) != fingerprint(audit["crossed"]):
        raise ValueError("different arithmetic challenges")
    rows = []
    for j, group in enumerate(crossed.generate(blocked)):
        if j % 8 == 0:
            show("crossed", roots=j)
        rows.append([crossed.observe(net, tok, engine, e, guard) for e in group])
    arithmetic = crossed.summarize(rows)
    if arithmetic["groups"] != 64 or arithmetic["counts"]["autonomous/all"]["n"] != 896:
        raise ValueError("wrong crossed denominator")
    show("historical")
    history = diagnostics.held_states(net, tok, engine, ev["state"], guard)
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
        composition=False,
    )


def depth_cases(net, tok, engine, plans, record, guard):
    """Cross both endpoints on eight whole Standard roots per named family, including no calls."""
    rows = []
    samples = []
    for spec, root in zip(plans, record["roots"], strict=True):
        f = spec.family
        if (
            f
            not in (
                "binding",
                "action",
                "records",
                "conditional",
                "time",
                "register",
                "reduction",
                "integrated",
                "invariance",
            )
            or root["index"] >= 8
        ):
            continue
        known = {r["member"]: r for r in root["rows"] if r["condition"] == "autonomous"}
        for e in spec.events:
            if e.member not in known:
                raise ValueError("missing diagnostic member")
            key = fingerprint([spec.identity, e.member])
            for d in (1, 2, 3):
                reply = intervention(
                    net, tok, engine, e, "autonomous", depth=d, limit=TOKENS, guard=guard
                )
                score = grade(e, reply, engine)
                if d == 2:
                    if any(
                        score[k] != known[e.member][k]
                        for k in ("output", "called", "tape", "clean", "exact", "robust", "margin")
                    ):
                        raise ArithmeticError("different native response")
                    if (
                        f in ("binding", "records", "action", "conditional", "time")
                        and root["index"] < 3
                    ):
                        samples.append(
                            dict(
                                key=key,
                                family=f,
                                member=e.member,
                                prompt=e.text,
                                expected=e.answer,
                                reply=reply.text,
                                stop=reply.stop,
                                called=score["called"],
                            )
                        )
                rows.append(
                    dict(
                        key=key,
                        root=spec.identity,
                        depth=d,
                        family=f,
                        required=e.required,
                        call=score["called"],
                        probability=reply.marker_probability,
                        margin=reply.marker_margin,
                        valid=score["valid"],
                        supported=score["robust"],
                        seconds=reply.seconds,
                        success=(score["robust"] and score["exact"])
                        if e.required
                        else score["clean"],
                    )
                )
    if len({r["root"] for r in rows}) != 72 or len(rows) % 3:
        raise ValueError("incomplete depth comparison")
    return dict(rows=rows, examples=samples)


def parses(text):
    try:
        ast.parse(text)
    except (SyntaxError, ValueError, OverflowError, RecursionError):
        return False
    return True


def practical(net, corpus, result, guard):
    """Recheck first cuts. Parse a full document with just the fixed span replaced, never execute."""
    known = {r["group"]: r["cuts"][0] for r in result["rows"]}
    counts = defaultdict(Counter)
    syntax = Counter()
    samples = defaultdict(list)

    def text(ids):
        return corpus.tokenizer.decode(list(ids), skip_special_tokens=False)

    for domain, group, _, _, ids in corpus.documents():
        if group not in known:
            continue
        p = known[group]["position"]
        pred = completion.generate(net, ids[max(0, p - completion.PREFIX) : p], guard)
        end = p + completion.LENGTH
        target = ids[p:end]
        if completion.grade(pred, target) != known[group]["score"]:
            raise ArithmeticError("repeated decoding differs")
        for d in (domain, "pooled"):
            for tag, t in (("reference", target), ("generated", pred)):
                counts[d + "/" + tag].update(diagnostics.repetitions(t))
        if domain == "python":
            reference = parses(text(ids[1:]))
            generated = parses(text([*ids[1:p], *pred, *ids[end:]]))
            syntax.update(
                documents=1,
                reference=int(reference),
                substituted=int(generated),
                retained=int(reference and generated),
            )
        if domain in ("educational", "python") and len(samples[domain]) < 3:
            samples[domain].append(
                dict(
                    group=group,
                    cut=p,
                    context=text(ids[max(1, p - 64) : p]),
                    generated=text(pred),
                    reference=text(target),
                )
            )
    if counts["pooled/generated"]["n"] != len(known) or any(
        len(samples[k]) != 3 for k in ("educational", "python")
    ):
        raise ValueError("incomplete fixed cuts")
    return dict(repetition=dict(counts), syntax=syntax, samples=dict(samples))


def objective(stepper, x, b, practice, guard):
    """First and last changed event per depth, both curricula against each endpoint."""
    from scripts.retention import curriculum as old

    cfg = practice.cfg
    cursor = c.verify_boundary(cfg, x.parent.run, x.parent.state).cursor
    selected = []
    changed = set(x.prepared["summary"]["changed"])
    for ref in x.control.trail.rows:
        stream, n, d = cursor.next(cfg)
        if stream == "text" or ref["update"] in changed:
            selected.append(
                dict(
                    update=ref["update"],
                    stream=stream,
                    depth=d,
                    index=cursor.text_steps if stream == "text" else n,
                )
            )
        cursor = cursor.applied(cfg)
    trials = []
    for event, adj in gradients.selected(selected):
        j = event["index"]
        d = event["depth"]
        text = text_work(*b.corpus.batch(adj["index"] * 4096, 4096, 1024), d)
        if text.identity != x.prepared["work"][adj["update"] - material.START - 1]:
            raise ValueError("gradient control changed")
        f = gradients.projected(stepper.model, d)
        base = ext.Practice(x.control, b.corpus)
        control = old.examples(
            cfg, b.corpus.tokenizer, practice.engine, j, base.blocked, base.forbidden
        )
        for label, batch, data in (
            ("control", control, x.control),
            ("candidate", practice.stream.batch(j), x),
        ):
            work = event_work(batch, cfg.training.event_microbatch)
            if work.identity != data.trail.rows[event["update"] - material.START - 1]["work"]:
                raise ValueError("different delivered gradient batch")
            stat = gradients.breakdown(stepper, work, text, f, guard)
            trials.append(
                dict(
                    arm=label,
                    depth=d,
                    update=event["update"],
                    work=work.identity,
                    text=text.identity,
                    **stat,
                )
            )
        if trials[-1]["text_norm"] != trials[-2]["text_norm"]:
            raise ArithmeticError("changed adjacent natural derivative")
    return trials


def state_response(net, tok, engine, plans, guard):
    """Measure, without fitting a probe, how display reversal propagates to each writer score."""
    import mlx.core as mx
    from cahokia.iii.config import CALL
    from cahokia.iii.tokenizer import prompt_ids
    from cahokia.iii.batch import verify_event
    from scripts.retention import contrast

    def read(e):
        guard()
        ids = prompt_ids(tok, e.text)
        cache = net.new_cache(2, len(ids) + 1)
        traces = []
        net.forward(
            mx.array([ids]),
            2,
            dtype=mx.bfloat16,
            cache=cache,
            clock=mx.array([e.clock.features()]),
            trace=traces,
        )
        before = [t["output"][0, -1].astype(mx.float32) for t in traces]
        # As in native verified return, the writer runs before the result is injected.
        response = verify_event(engine, e)
        traces = []
        net.forward(
            mx.array([[CALL]]),
            2,
            cache=cache,
            trace=traces,
            dtype=mx.bfloat16,
            positions=mx.array([0]),
            returns=mx.array([response.features()]),
        )
        _, trace = behavior.run(net, tok, engine, e, guard, mode="marker")
        return [*before, traces[0]["output"][0, 0].astype(mx.float32)], trace

    out = []
    for plan in plans:
        if plan.family != "records":
            continue
        for e in plan.events:
            if not e.required:
                continue
            h, a = read(e)
            g, b = read(contrast.reversed_display(e))
            delta = mx.stack(
                [
                    mx.sqrt(mx.sum((u - v) ** 2) / mx.maximum(mx.sum(u**2), 1e-12))
                    for u, v in zip(h, g, strict=True)
                ]
            ).tolist()
            out.append(
                dict(
                    root=plan.identity,
                    member=e.member,
                    relative_distance=delta,
                    original=a,
                    swapped=b,
                )
            )
    if len(out) != 128:
        raise ValueError("wrong representation panel")
    return out


def supplement(plan, x, b, practice, stepper, guard, show):
    control = plan["job"] == "probe-control"
    new, dev, _ = analysis.records(x)
    tok, engine = b.corpus.tokenizer, practice.engine
    if control:
        source = c.control_source(x.control)
        ref = x.control.review_data
        old = Confluence(load(b.selector)[0]["pool"])
        old._config = source.config
        opt = new_optimizer(old)
        state = restore(source.pin, source.config, source.run, old, opt, c.CONTROL)
        stepper = Stepper(old, opt)
        if (
            state != source.state
            or digests(old, opt) != state["tensors"]
            or ext.Practice(x.control, b.corpus).proof(stepper, x.control.trail.progress)
            != state["next"]
        ):
            raise ArithmeticError("different restored control")
    else:
        source = replace(x.parent, review=dev, directory=x.folder, state=x.trail.state)
        ref = new
    net = stepper.model
    net.eval()
    out = dict(source=source.describe())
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
            raise ArithmeticError("unmatched held-grammar cases")
    out["roles"] = roles
    show("role-depth")
    out["depth"] = behavior.depth_probe(net, tok, engine, guard, roles["observations"])
    out["depth_effects"] = transfer.depth_effects(out["depth"], roles["summary"])
    show("program-traces")
    out["programs"] = behavior.development(net, tok, engine, source.review, guard)
    meta, plans = retention.inputs(dict(b.refs, current=source), b.corpus, engine)
    if meta != managed.evidence(415)["data"]["material"]:
        raise ValueError("unrecognized retention panel")
    out["clock"] = diagnostics.clock_codes(net, plans)
    show("depth-cases")
    out["cases"] = depth_cases(net, tok, engine, plans, source.review, guard)
    show("display-response")
    out["response"] = state_response(net, tok, engine, plans, guard)
    out["routing"] = retention.routes(
        net, plans, source.review, tok, engine, guard, lambda n: show("routing", roots=n)
    )
    show("numerical")
    roots = crossed.generate(set(map(tuple, managed.evidence(410)["data"]["excluded"])))
    out["numerical"] = reading.collect(net, tok, engine, roots, ref["observations"], guard)
    baseline = source.review["documents"]
    depths = {}
    for d in (2, 1, 3):
        show("language", depth=d)
        t = monotonic()
        docs = language(net, b.corpus, d, guard=guard)
        depths[str(d)] = dict(
            seconds=monotonic() - t,
            documents=docs,
            **retention.document_changes(baseline, docs, identical=d == 2),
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
    out["practical"] = practical(net, b.corpus, cuts, guard)
    show("displacement")
    out["movement"] = gradients.displacement(net, stepper.opt, x.control.parent, {}, guard)
    show("objective")
    out["objective"] = objective(stepper, x, b, practice, guard)
    if digests(net, stepper.opt) != source.state["tensors"] or (
        control
        and ext.Practice(x.control, b.corpus).proof(stepper, x.control.trail.progress)
        != state["next"]
    ):
        raise ArithmeticError("changed frozen source")
    return out


def assess(plan, i, x, b, practice, stepper, guard, limits, show):
    job = plan["job"]
    if job == "review":
        return review(plan, i, x, b, practice, stepper.model, guard, limits, show)
    if job in ("probe-control", "probe-candidate"):
        return supplement(plan, x, b, practice, stepper, guard, show)
    if job != "verify":
        raise ValueError("unsupported assessment")
    show("regenerate")
    rebuilt = material.build(b, x.control, guard, show)
    if fingerprint(rebuilt) != fingerprint(x.prepared):
        raise ValueError("material did not reproduce")
    show("independent-scoring")
    observed, dev, held = analysis.records(x)
    fresh = prior.review_result(
        b, replace(x.matched, trail=x.trail), dev, observed["development"]["focus"], guard
    )
    if c.prior.wire(fresh) != observed["development"]:
        raise ValueError("independent review failed")
    show("binding-decision")
    return dict(
        complete=True,
        decision=analysis.compare(x, observed, dev, held),
        manifest=fingerprint(rebuilt),
        order=fingerprint([r["work"] for r in x.trail.rows]),
    )
