"""Matched diagnostic readouts on a single immutable model. No deployment decisions here."""

import mlx.core as mx
from cahokia.iii.events import NAMES
from cahokia.iii.artifacts import sign
from .data import rows
from .features import collect, timing
from .fit import fit, predict, shuffled, SEEDS
from .metrics import score, decide, comparison


def native(raw, n):
    allowed = mx.array([*range(n), *range(32, 40)])
    return mx.stack(
        [allowed[mx.argmax(raw[:, 0, start + allowed], axis=-1)] for start in (8, 48)], axis=1
    )


def plans(specs, n):
    for label, split, condition in [
        ("fit", "fit", "base"),
        ("test", "test", "base"),
        ("names", "test", "names"),
        ("wording", "test", "wording"),
        ("wide", "test", "wide"),
        ("short", "short", "base"),
        ("time", "test", "time"),
        ("irrelevant", "test", "extra"),
    ]:
        events = [
            r
            for s in specs
            if s["split"] == split
            and len(s["values"]) == n
            and (condition != "extra" or s["extra"])
            for r in rows(s, condition, controls=False)
        ]
        if events:
            yield label, events
    controls = [r for s in specs if s["split"] == "test" and len(s["values"]) == n for r in rows(s)]
    yield "addition", [r for r in controls if r.event.required and r.event.program[0][0] == 2]
    yield "repeat", [r for r in controls if r.event.required and r.roles[0] == r.roles[1]]


def train(features, events, specs, guard):
    n = events[0].n
    targets = mx.array([list(r.labels) for r in events])
    names = {s["root"]: s["names"] for s in specs if s["split"] == "fit"}
    identities = mx.array(
        [[NAMES["train"].index(names[r.event.root][j]) for j in r.roles] for r in events]
    )
    fits = {}
    report = {}

    def add(key, node, candidates=None, seed=SEEDS[0], *, name=False):
        model, meta = fit(
            features[node],
            identities if name else targets,
            len(NAMES["train"]) if name else n,
            seed,
            guard,
            candidates,
        )
        fits[key] = (model, node)
        report[key] = meta

    for node in ("first", "second", "decision", "user", "anchor"):
        add("linear_" + node, node)
        add("identity_" + node, node, name=True)
    # Literal-end keys are contextual. Assignment-token keys are an oracle diagnostic.
    k = features["literal"]
    for suffix, seed in zip(("", "_replica"), SEEDS, strict=True):
        add("pointer" + suffix, "first", k, seed)
        add("late" + suffix, "second", k, seed)
        add("scrambled" + suffix, "first", shuffled(k, seed, "fit"), seed)
    add("oracle_keys", "first", features["oracle_key"])
    return fits, report


def difference(x, y):
    # Energy and signed coordinate-independent change as well as cosine.
    diff = mx.sqrt(mx.mean((x - y) ** 2, axis=-1))
    return dict(
        rms=diff.mean().item(),
        cosine=mx.mean(x * y).item(),
        max_rms=diff.max().item(),
        max_coordinate=mx.max(mx.abs(x - y)).item(),
    )


def contrasts(events, features):
    index = {(r.event.root, r.order, r.roles): i for i, r in enumerate(events)}

    def compare(change):
        idx = mx.array([index[(r.event.root, *change(r))] for r in events])
        return {
            k: difference(features[k], features[k][idx])
            for k in ("first", "second", "decision", "user", "anchor")
        }

    result = dict(
        reversal=compare(lambda r: (r.order, r.roles[::-1])),
        display=compare(lambda r: (r.order[::-1], r.roles)),
    )
    if events[0].n == 3:
        for j in range(2):

            def change(r):
                a, b = r.roles
                c = 3 - a - b
                return (r.order, (c, b) if not j else (a, c))

            result[("left", "right")[j]] = compare(change)
    result["candidate"] = difference(features["literal"][:, 0], features["literal"][:, 1])
    return result


def evaluate(events, features, fits, label, specs):
    n = events[0].n
    k = features["literal"]
    candidates = {}
    result = {}
    for mode, source in (("native", "native"), ("delayed", "delayed")):
        raw = features[source]
        candidates[mode] = native(raw, n)
    candidates["position"] = mx.broadcast_to(mx.array([0, 1]), (len(events), 2))
    for name, (parameters, node) in fits.items():
        if name.startswith("identity_"):
            continue
        candidate = None
        if parameters["candidates"] is not None:
            candidate = features["oracle_key"] if name == "oracle_keys" else k
        if name.startswith("scrambled"):
            seed = SEEDS[int(name.endswith("_replica"))]
            candidate = shuffled(k, seed, label)
        candidates[name] = predict(parameters, features[node], candidate).argmax(axis=-1)
    for name in ("pointer", "late"):
        model, node = fits[name]
        candidates["shuffle_test" if name == "pointer" else "late_shuffle"] = predict(
            model, features[node], shuffled(k, SEEDS[0], label)
        ).argmax(axis=-1)
    for prefix in ("", "embedding_"):
        q = features[prefix + "oracle_query"]
        keys = features[prefix + "oracle_key"]
        candidates[prefix + "oracle_alignment"] = (q @ keys.swapaxes(1, 2)).argmax(axis=-1)
    mx.eval(candidates)
    for mode, v in candidates.items():
        result[mode] = score(events, v.tolist(), equivalent=label == "addition")
    for mode, source in (("native", "native"), ("delayed", "delayed")):
        op = features[source][:, :, :8].argmax(axis=-1)
        ok = op[:, 0] == (2 if label == "addition" else 3)
        result[mode].update(opcode=ok.sum().item(), single=(ok & (op[:, 1] == 0)).sum().item())
    if label in ("fit", "test", "wide", "wording", "short"):
        names = {s["root"]: s["names"] for s in specs}
        true = mx.array(
            [[NAMES["train"].index(names[e.event.root][j]) for j in e.roles] for e in events]
        )
        for key, (parameters, node) in fits.items():
            if key.startswith("identity_"):
                ok = predict(parameters, features[node]).argmax(axis=-1) == true
                result[key] = dict(
                    left=ok[:, 0].sum().item(),
                    right=ok[:, 1].sum().item(),
                    both=ok.all(axis=-1).sum().item(),
                    total=len(events),
                )
    return result


def run(plan, model, tok, specs, binding, guard):
    results, training, cost, changes = {}, {}, {}, {}
    for n in (2, 3):
        direct = [
            r
            for s in specs
            if s["split"] == "fit" and len(s["values"]) == n
            for r in rows(s)
            if not r.event.required
        ]
        d, cost["direct" + str(n)] = collect(model, tok, direct, guard)
        # Assistant decision states see the entire prompt and no answer or CALL.
        direct_fit, training["direct" + str(n)] = fit(
            d["decision"], mx.array([list(r.labels) for r in direct]), n, SEEDS[0], guard
        )
        del d
        for label, events in plans(specs, n):
            key = label + str(n)
            features, cost[key] = collect(
                model, tok, events, guard, audit=True, check=label == "test"
            )
            if label == "fit":
                fits, training[key] = train(features, events, specs, guard)
            if label == "test":
                changes[key] = contrasts(events, features)
                original = {k: features[k] for k in ("first", "second", "decision")}
                cost["timing" + str(n)] = timing(model, tok, events[:16], guard)
            elif label in ("names", "wide", "wording", "time", "irrelevant"):
                sub = [
                    i
                    for i, r in enumerate(test_events)
                    if label != "irrelevant"
                    or (r.roles == (0, 1) and r.event.root in {e.event.root for e in events})
                ]
                if [test_events[i].labels for i in sub] != [r.labels for r in events]:
                    raise ValueError("confounded representation comparison")
                changes[key] = {
                    k: difference(x[mx.array(sub)], features[k]) for k, x in original.items()
                }
            if label == "test":
                test_events = events
            result = evaluate(events, features, fits, label, specs)
            direct_scores = predict(direct_fit, features["decision"]).argmax(axis=-1)
            result["retrieval_transfer"] = dict(
                left=(direct_scores[:, 0] == mx.array([e.labels[0] for e in events])).sum().item(),
                right=(direct_scores[:, 0] == mx.array([e.labels[1] for e in events])).sum().item(),
            )
            results[key] = result
            del features
            guard()
    decision = decide(results, "pointer")
    exploratory = {
        k: comparison(results["test3"][k], results["test3"]["native"], k)
        for k in (
            "linear_first",
            "linear_second",
            "late",
            "delayed",
            "oracle_keys",
            "pointer_replica",
        )
    }
    return sign(
        dict(
            scope=plan["scope"],
            binding=binding,
            training=training,
            cost=cost,
            changes=changes,
            results=results,
            decision=decision,
            exploratory=exploratory,
        )
    )
