"""Real native execution checks. Validation and gradients here never move optimizer clocks."""

from math import isfinite, log1p
from statistics import fmean, median

import mlx.core as mx
from mlx.utils import tree_flatten

from cahokia.compute.decimal import DecimalReturn
from cahokia.iii.config import CALL
from cahokia.iii.execution import execute
from cahokia.iii.inference import intervention
from cahokia.iii.evaluation import evaluate
from cahokia.iii.objectives import event_work
from cahokia.iii.protocol import Review, TIERS, validate, verify_scope
from cahokia.iii.snapshots import digests
from cahokia.iii.training import validate_optimizer
from scripts.iii_select.learn import load
from . import curriculum
from .model import Deliberation


def variant(b, model, *, early, refine=True):
    net = Deliberation(load(b.selector)[0]["pool"], early=early, refine=refine)
    net.load_weights(tree_flatten(model.trainable_parameters()), strict=True)
    net.eval()
    return net


def distance(a, b):
    return mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item()


def relative(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.linalg.norm(a - b) / mx.maximum(mx.linalg.norm(a), 1e-9)).item()


def args(ex):
    return mx.array([ex.x]), dict(
        positions=mx.array([ex.position], mx.int32),
        returns=mx.array([ex.payload], mx.float32),
        clock=mx.array([ex.event.clock.features()], mx.float32),
    )


def causal(net, ex, depth, engine):
    ids, options = args(ex)
    at = ex.position
    if at < 3 or ids[0, at].item() != CALL:
        raise ValueError("missing real marker")
    trace = []
    full = net.forward(ids, depth, trace=trace, **options)
    when = net.commit(depth)
    missing = mx.array([DecimalReturn("unavailable").features()], mx.float32)
    other = []
    changed = net.forward(ids, depth, trace=other, **dict(options, returns=missing))
    cut = net.forward(mx.where(mx.arange(ids.shape[1]) > at, 0, ids), depth, **options)
    if (
        [t.get("commit") for t in trace if "commit" in t] != [when]
        or [t["returned"] for t in trace] != [j >= when for j in range(depth)]
        or not mx.array_equal(changed.writer, full.writer).item()
        or not mx.array_equal(cut.writer, full.writer).item()
        or not mx.array_equal(changed.hidden[:, :at], full.hidden[:, :at]).item()
        or not mx.array_equal(cut.hidden[:, : at + 1], full.hidden[:, : at + 1]).item()
        or mx.any(changed.active).item()
        or not full.active[0, at].item()
        or any(
            not mx.array_equal(a["output"], b["output"]).item()
            for a, b in zip(trace[:when], other[:when], strict=True)
        )
    ):
        raise ArithmeticError("incorrect commitment, future leakage or early return")
    if mx.array_equal(full.hidden[:, at], changed.hidden[:, at]).item():
        raise ArithmeticError("missing return path")
    if depth > when and mx.array_equal(trace[when]["source"], other[when]["source"]).item():
        raise ArithmeticError("return did not reach remaining pass")
    differences = []
    for cuts in ((at,), (at // 2, at)):
        cache = net.new_cache(depth, ids.shape[1])
        start = 0
        for end in cuts:
            net.forward(ids[:, start:end], depth, cache=cache, clock=options["clock"])
            start = end
        if not mx.array_equal(cache.address_prefix[0], ids[:, :at]).item():
            raise ValueError("lost cached prefix")
        marker = net.forward(
            ids[:, at : at + 1],
            depth,
            positions=mx.array([0]),
            returns=options["returns"],
            cache=cache,
        )
        nxt = net.forward(ids[:, at + 1 : at + 2], depth, cache=cache)
        dif = dict(
            writer=distance(marker.writer, full.writer),
            marker=relative(full.hidden[:, at], marker.hidden[:, 0]),
            next=relative(full.hidden[:, at + 1], nxt.hidden[:, 0]),
        )
        if not (dif["writer"] <= 0.25 and dif["marker"] < 0.10 and dif["next"] < 0.10):
            raise ArithmeticError(f"bfloat16 cache inconsistency at depth {depth}: {dif}")
        differences.append(dif)
        try:
            net.forward(
                ids[:, at : at + 1],
                depth,
                positions=mx.array([0]),
                returns=options["returns"],
                cache=cache,
            )
        except ValueError:
            pass
        else:
            raise ArithmeticError("second marker accepted in consumed cache")
    calls = []

    def dispatch(scores):
        result = execute(engine, ex.event.text, scores[0].tolist())
        calls.append(result)
        return mx.array([result.result.features()], mx.float32)

    net.forward(
        ids, depth, positions=options["positions"], clock=options["clock"], execute=dispatch
    )
    if len(calls) != 1:
        raise ArithmeticError("more or less than one dispatch")
    return full, dict(
        commit=when,
        following=depth - when,
        cached=differences,
        change_at_marker=relative(full.hidden[:, at], changed.hidden[:, at]),
        dispatched=len(calls),
        selected_status=calls[0].result.status,
    )


def clock_resolution(before, after, stream, guard):
    """Compare real linked time boundaries in FP32, after projection and after BF16."""
    ages = []
    times = []
    for items in curriculum.plan().values():
        for s in items:
            if s.family != "time" or s.part or s.legacy:
                continue
            groups, _ = stream.bundle(s.family, s.world, s.count, s.parameter, s.legacy)
            clocks = [g[0].event.clock for g in groups[:6]]
            if (
                clocks[1].elapsed + 1 != clocks[2].elapsed
                or clocks[2].elapsed + 1 != clocks[3].elapsed
                or clocks[-1].elapsed is not None
            ):
                raise ValueError("unmatched elapsed times")
            times.extend(t.features() for t in clocks)
            ages.extend(t.elapsed or 0 for t in clocks)
            if len(times) % 96 == 0:
                guard()
    if len(times) != 97 * 6:
        raise ValueError("incorrect temporal world count")
    readings = mx.array(times, mx.float32)
    tag = mx.broadcast_to(mx.array([0.0, 0.0, 1.0]), (len(times), 3))
    x = mx.concatenate([tag, readings], axis=1)
    extra = after.clock.features(x)
    if mx.any(extra[5::6] != 0).item():
        raise ArithmeticError("a missing elapsed time produced a phase")
    recovered = mx.exp(x[:, 9] * log1p(86400)) - 1
    error = mx.max(mx.abs(recovered - mx.array(ages))).item()
    if not error < 0.5:
        raise ArithmeticError("elapsed precision insufficient to recover seconds")

    def profile(tensor):
        v = tensor.astype(mx.float32).reshape(97, 6, -1)
        out = {}
        for key, i, j in (("boundary", 1, 2), ("above", 2, 3), ("missing", 2, 5)):
            dist = mx.linalg.norm(v[:, j] - v[:, i], axis=-1).tolist()
            if not all(isfinite(f) for f in dist):
                raise ArithmeticError("nonfinite clock")
            out[key] = dict(
                n=len(dist),
                aliases=dist.count(0.0),
                minimum=min(dist),
                median=median(dist),
                maximum=max(dist),
            )
        return out

    out = dict(seconds_max_error=error, inputs=profile(readings), phases=profile(extra))
    for key, model in (("source", before), ("migrated", after)):
        value = model.clock(x)
        out[key] = dict(fp32=profile(value), bf16=profile(value.astype(mx.bfloat16)))
    return out


def engineering(b, original, stepper, practice, guard):
    net = stepper.model
    net.eval()
    old = original.model
    old.eval()
    frozen = digests(net, stepper.opt)
    # Each comparison uses the same on-trajectory event and vocabulary.
    batch = practice.batch(curriculum.ALIGNED)
    ex = next(ex for ex in batch.examples if ex.event.family == "records" and ex.event.required)
    ids, options = args(ex)
    proof = {}
    baseline = variant(b, net, early=True, refine=False)
    baseline.clock.periods = mx.zeros_like(baseline.clock.periods)
    outputs = []
    for d in (1, 2, 3):
        guard()
        full, report = causal(net, ex, d, practice.engine)
        outputs.append(full.writer)
        inherited = old.forward(ids, d, **options)
        disabled = baseline.forward(ids, d, **options)
        if not all(mx.array_equal(u, v).item() for u, v in zip(inherited, disabled, strict=True)):
            raise ArithmeticError("disabling additions does not recover the inherited forward")
        report.update(
            writer_max_change=distance(inherited.writer, full.writer),
            hidden_relative_change=relative(inherited.hidden, full.hidden),
        )
        modes = {}
        for condition in ("autonomous", "marker", "verified", "missing"):
            res = intervention(
                net, b.corpus.tokenizer, practice.engine, ex.event, condition, depth=d, guard=guard
            )
            invoked = res.execution is not None
            if invoked != (
                condition == "marker" or (condition == "autonomous" and res.first == CALL)
            ):
                raise ArithmeticError("incorrect execution provenance")
            modes[condition] = dict(
                called=invoked,
                turn=res.stop == "turn",
                exact=res.stop == "turn" and res.text == ex.event.answer,
            )
        proof[str(d)] = dict(report, generation=modes)
    if (
        not mx.array_equal(outputs[1], outputs[2]).item()
        or mx.array_equal(outputs[0], outputs[1]).item()
    ):
        raise ArithmeticError("writer does not use intended passes")
    del baseline
    net.train()
    # Select from the first actual linked worlds at depth two or three, including elapsed time.
    group = next(
        v
        for j in range(curriculum.ALIGNED, curriculum.ALIGNED + 16)
        if (v := practice.batch(j)).depth > 1
        and any(
            e.event.family == "integrated" and e.event.clock.elapsed is not None for e in v.examples
        )
    )
    work = event_work(group, practice.cfg.training.event_microbatch)
    g, _, stats = stepper.gradients(work, guard=guard)
    grads = dict(tree_flatten(g))
    activity = {k: mx.linalg.norm(grads[k]).item() for k in net.config.model.additions()}
    if not all(isfinite(v) and v > 0 for v in activity.values()):
        raise ArithmeticError(f"inactive new path {activity}")
    if digests(net, stepper.opt) != frozen:
        raise ArithmeticError("read-only path check changed tensors")
    return dict(
        paths=proof,
        elapsed=clock_resolution(old, net, practice.stream, guard),
        activity=activity,
        gradient_work=work.identity,
        objective=stats["loss"],
        memory=guard(),
    )


def qualification(stepper, practice, plan, i, state, rows, guard):
    """Catastrophic-regression screen. Count every accepted update even on failure."""
    net = stepper.model
    net.eval()
    validate_optimizer(net.config, stepper.opt, state["update"])
    review = evaluate(
        net,
        practice.corpus,
        Review(roots=TIERS["health"]),
        dict(ledger=i, decision=plan["identity"], run=plan["run"], checkpoint=state["identity"]),
        guard=guard,
    )
    verify_scope(review, plan["evaluation"]["health"])
    validate(review)
    events = [r for r in rows if r["stream"] == "event"]
    known = [r for root in review["roots"] for r in root["rows"] if r["condition"] == "verified"]
    plain = [r for root in review["roots"] for r in root["rows"] if r["condition"] == "autonomous"]
    checks = dict(
        applications=len(rows) == 128,
        procedural=len(events) == 13,
        depth={r["depth"] for r in events} == {1, 2, 3},
        gradients=all(
            any(r["gradient_groups"].get(k, 0) > 0 for r in events)
            for k in (
                "refiner",
                "selector",
                "blend",
                "clock",
                "bridge",
                "reader",
                "shared",
                "writer",
            )
        ),
        payloads=bool(known) and sum(r["exact"] for r in known) >= 0.75 * len(known),
        termination=bool(plain) and sum(r["stopped"] for r in plain) >= 0.60 * len(plain),
        text=bool(review["documents"]) and all(isfinite(d["nll"]) for d in review["documents"]),
        recovery=digests(net, stepper.opt) == state["tensors"],
    )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        health=review,
        updates=len(rows),
        events=len(events),
        verified=len(known),
        read=sum(r["exact"] for r in known),
        mean_event_loss=fmean(r["loss"] for r in events),
    )
