"""Loss decomposition, interference and endpoint displacement. Never call an optimizer step."""

from collections import Counter, defaultdict
from math import fsum, sqrt

from scripts.confluence import practice, release
from scripts.iii_pair import window
from cahokia.iii.config import fingerprint


def selected(order):
    """Fix the first and last event at each depth and its nearest same-depth text work."""
    out = []
    for d in (1, 2, 3):
        events = [r for r in order if r["stream"] == "event" and r["depth"] == d]
        texts = [r for r in order if r["stream"] == "text" and r["depth"] == d]
        for event in (events[0], events[-1]):
            nearest = min(texts, key=lambda r: abs(r["update"] - event["update"]))
            out.append((event, nearest))
    if len({r["index"] for r, _ in out}) != 6:
        raise ValueError("missing matched events")
    return out


def component(k, spec):
    from cahokia.iii.training import component as standard

    if k == "reader.progress.remaining":
        return "remaining"
    return standard(k, spec)


def displacement(model, opt, parent, selector, guard):
    """Compare registered FP32 leaves, treating a zero origin as an absolute displacement."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    spec = model.config.model
    stats = defaultdict(Counter)
    previous = mx.load(str(parent.pin / "model.safetensors"))
    initial = dict(previous)
    added = set(spec.inventory()) - set(initial)
    if added:
        initial.update({"selector." + name: value for name, value in selector.items()})
        for k in ("blend", "reader.progress.remaining"):
            initial[k] = mx.zeros(spec.inventory()[k])
    current = dict(tree_flatten(model.trainable_parameters()))
    if set(initial) != set(current) or set(current) != set(spec.inventory()):
        raise ValueError("unknown initialization")
    for i, (k, v) in enumerate(current.items()):
        if i % 16 == 0:
            guard()
        old = initial[k]
        if old.shape != v.shape:
            raise ValueError("changed inherited tensor shape")
        a, b, d = mx.stack(
            [mx.sum(old * old), mx.sum(v * v), mx.sum((v - old) ** 2)]
        ).tolist()
        stats[component(k, spec)].update(n=v.size, initial=a, final=b, change=d)
    moments = defaultdict(Counter)
    for k, v in tree_flatten(opt.state):
        if v.ndim == 0:
            continue
        _, group, *parts, slot = k.split(".")
        name = ".".join(parts)
        if name not in current or v.shape != current[name].shape:
            raise ValueError("unbound optimizer slot")
        part = component(name, spec)
        key = "momentum" if group == "0" else "mean" if slot == "m" else "second"
        moments[part][key] += (
            mx.sum(v * v).item() if key != "second" else mx.sum(v).item()
        )
    return {
        k: dict(
            parameters=d["n"],
            initial=sqrt(d["initial"]),
            final=sqrt(d["final"]),
            change=sqrt(d["change"]),
            relative=sqrt(d["change"] / d["initial"]) if d["initial"] else None,
            optimizer_rms={
                slot: sqrt(mass / d["n"]) for slot, mass in moments[k].items()
            },
        )
        for k, d in stats.items()
    }


def projected(model, depth):
    """Take derivatives of exact sums from the native objective, normalized per full batch."""
    import mlx.core as mx
    import mlx.nn as nn
    from cahokia.iii.objectives import objective, EVENT

    full = objective(model, "event", depth)
    tr = model.config.training
    indices = [EVENT.index(k) for k in ("assistant", "routing", "fields", "places")]

    def part(*args):
        weights = args[-1]
        _, stats = full(*args[:-1])
        denom = args[-2]
        a, r, f, p = [stats[j, 0] for j in indices]
        losses = mx.stack(
            [
                (a - r) * tr.answer_weight / denom[0],
                r * tr.answer_weight / denom[0],
                f * tr.field_weight / denom[1],
                p * tr.place_weight / denom[2],
            ]
        )
        return mx.sum(losses * weights)

    return mx.compile(
        nn.value_and_grad(model, part), inputs=model.state, outputs=model.state
    )


def partial(fn, work, index, guard):
    import mlx.core as mx
    from mlx.utils import tree_map, tree_flatten

    choice = mx.array([float(j == index) for j in range(4)])
    total = None
    cost = 0.0
    for batch in work.batches:
        guard()
        value, g = fn(*batch, choice)
        total = g if total is None else tree_map(mx.add, total, g)
        mx.eval(total, value)
        cost += value.item()
    return dict(tree_flatten(total)), cost


def statistics(a, b, spec):
    """L2 norms by group and the full flattened dot product computed on the device."""
    import mlx.core as mx

    if a.keys() != b.keys():
        raise ValueError("different gradient layouts")
    terms = defaultdict(list)
    dots = []
    # Limit simultaneous temporary products for the embedding and block matrices.
    for i, (k, x) in enumerate(a.items()):
        terms[component(k, spec)].append(mx.sum(x * x))
        dots.append(mx.sum(x * b[k]))
        if i % 16 == 15:
            mx.eval(dict(terms), dots)
    totals = {k: mx.sum(mx.stack(v)) for k, v in terms.items()}
    dot = mx.sum(mx.stack(dots))
    mx.eval(totals, dot)
    groups = {k: sqrt(v.item()) for k, v in totals.items()}
    return dict(
        norm=sqrt(fsum(x * x for x in groups.values())), dot=dot.item(), groups=groups
    )


def breakdown(stepper, event, text, fn, guard):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    model = stepper.model
    spec = model.config.model
    grad, _, ev = stepper.gradients(event, guard=guard)
    full = dict(tree_flatten(grad))
    total = ev["gradient_norm"]
    parts = {}
    summed = {}
    for i, name in enumerate(("reply", "route", "fields", "places")):
        g, cost = partial(fn, event, i, guard)
        s = statistics(g, full, spec)
        parts[name] = dict(s, loss=cost, projection=s["dot"] / (total**2))
        summed = {k: (x + summed[k] if k in summed else x) for k, x in g.items()}
        mx.eval(summed)
        del g
    residual = {k: summed[k] - v for k, v in full.items()}
    error = statistics(residual, full, spec)["norm"] / total
    del summed, residual
    guard()
    natural, _, tr = stepper.gradients(text, guard=guard)
    cross = statistics(dict(tree_flatten(natural)), full, spec)
    observed_loss = fsum(x["loss"] for x in parts.values())
    if abs(observed_loss - ev["loss"]) > 0.002 * max(1, ev["loss"]):
        raise ArithmeticError("decomposed losses do not reproduce the event objective")
    return dict(
        loss=ev["loss"],
        labels={k: v["count"] for k, v in ev["losses"].items()},
        event_norm=total,
        text_norm=tr["gradient_norm"],
        event_text_cosine=cross["dot"] / (total * tr["gradient_norm"]),
        component_residual=error,
        parts=parts,
        coherence=total / fsum(x["norm"] for x in parts.values()),
        sum_squared_ratio=total**2 / fsum(x["norm"] ** 2 for x in parts.values()),
    )


def probes(stepper, corpus, engine, guard):
    """All endpoints see the identical six Confluence batches at their assigned depths."""
    cfg = stepper.model.config
    material = release.evidence("seal")
    blocked = set(map(tuple, material["blocked"]))

    def original(index):
        return practice.examples(cfg, corpus.tokenizer, engine, index, blocked)

    return decompose(stepper, corpus, material, original, guard)


def panel(order, work):
    """Bind both halves of every pair before computing any derivative."""
    return [
        dict(
            event=e["index"],
            depth=e["depth"],
            matched=fingerprint([work[e["update"] - 25176], t["work"][0]]),
        )
        for e, t in selected(order)
    ]


def decompose(stepper, corpus, material, batch_at, guard):
    from cahokia.iii.objectives import event_work, text_work

    cfg = stepper.model.config
    results = []
    previous = None
    for e, t in selected(window.trial()["order"]):
        d = e["depth"]
        if d != previous:
            fn = projected(stepper.model, d)
            previous = d
        batch = batch_at(e["index"])
        work = event_work(batch, cfg.training.event_microbatch)
        text = text_work(*corpus.batch(t["index"] * 4096, 4096, 1024), d)
        if (
            work.identity != material["work"][e["update"] - 25176]
            or text.identity != t["work"][0]
        ):
            raise ValueError("unmatched objective probe")
        results.append(
            dict(
                event=e["index"],
                depth=d,
                matched=fingerprint([work.identity, text.identity]),
                **breakdown(stepper, work, text, fn, guard),
            )
        )
    return results
