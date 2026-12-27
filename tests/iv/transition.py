"""Native verification of the amended course on the exact incoming state. No optimizer step."""

from dataclasses import asdict
import math

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map
import numpy as np

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.config import TURN
from cahokia.iv.amendment import scope
from cahokia.iv.batch import TERMS, AUX
from cahokia.iv.campaign import home, session, locked
from cahokia.iv.checkpoint import Store, exact, publish, checked
from cahokia.iv.course import BUDGET_RESERVE, Course, check_continuation, inputs
from cahokia.iv.decoder import decode
from cahokia.iv.journal import Journal
from cahokia.iv.model import Assembly
from cahokia.iv.objectives import COEFFICIENTS, components
from cahokia.iv.assignment import selection, identification
from cahokia.iv.optimize import Hybrid, validate
from cahokia.iv.repair_material import BOUNDARY, EVENTS, event_rows, start
from cahokia.iv.schedule import Work, MAX_TEXT, bucket, event_depth, Cursor
from cahokia.iv.training import prepare, Stepper, memory, device
from tests.iv.native import causal, sequence
from tests.iv.head_scores import probe


def check_relative_terms(out, batch, cpu, logits):
    """Independent scalar log odds, including likelihood of legal commutative alternatives."""
    history = out["history"]
    ordinary = sum(components(aux, out["memory"], batch) for aux in history) / len(history)
    read = history[-1]["lookup"]
    actual, _ = selection(batch, read, logits, ordinary)
    expected = 0.0
    for i, v in enumerate(ordinary.tolist()):
        address = cpu["role"][i, 0]
        rival = cpu["rival"][i]
        if address >= 0:
            values = np.asarray(read[i], dtype=float)
            v = (v + np.logaddexp.reduce(values) - values[address]) / 2
            gap = values[rival[0]] - values[address]
        elif cpu["contrast"][i]:
            values = np.asarray(logits[i], dtype=float)

            def mass(instruction):
                op, x, y = map(int, instruction)
                if op == 1:
                    return values[x]
                start = 40 + 1600 * (op - 2)
                p = values[start + x * 40 + y]
                if op in (2, 4, 6, 7) and x != y:
                    return np.logaddexp(p, values[start + y * 40 + x])
                return p

            gap = mass(rival) - mass(cpu["tape"][i, 0])
        if cpu["contrast"][i]:
            n = int(np.sum(cpu["role"][i] >= 0))
            v = (v + n * np.logaddexp(0.0, gap)) / 2
        expected += v
    np.testing.assert_allclose(actual.item(), expected, rtol=2e-5, atol=2e-5)
    scale = cpu["name_scale"][0]
    mapping = np.asarray(history[0]["mapping"], dtype=float)
    loss, hits = identification(history[0], batch, mx.array(0.0))
    reference = 0.0
    hit = 0
    for i, j in zip(*np.nonzero(cpu["anchors"][..., 0] >= 0), strict=True):
        a, b = cpu["anchors"][i, j]
        z = mapping[i, j]
        hit += int(a <= np.argmax(z) < b)
        reference += np.logaddexp.reduce(z) - np.mean(z[a:b])
    np.testing.assert_allclose(loss.item(), reference * scale / 2, rtol=2e-5, atol=2e-5)
    if hits.item() != hit:
        raise ValueError("incorrect name attention count")


def verify_observation(model, data, tick):
    """Compare ordinary and instrumented passes, then change only the future payload."""
    for cpu in data.batches:
        tick()
        batch = tree_map(mx.array, cpu)

        def forward(observe, return_payload):
            return model.event(
                batch["x"],
                data.item.depth,
                prompt=batch["prompt"],
                returns=return_payload,
                observe=observe,
            )

        full = forward(True, batch["payload"])
        ordinary = forward(False, batch["payload"])
        altered = forward(True, mx.concatenate([batch["payload"][1:], batch["payload"][:1]]))
        for other in (ordinary, altered):
            for key in ("route", "slots"):
                np.testing.assert_array_equal(
                    np.asarray(full["memory"][key]), np.asarray(other["memory"][key])
                )
            np.testing.assert_array_equal(np.asarray(full["writer"]), np.asarray(other["writer"]))
        a = full["hidden"].astype(mx.float32)
        b = ordinary["hidden"].astype(mx.float32)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        hidden = altered["hidden"].astype(mx.float32)
        for i, end in enumerate(cpu["prompt"]["end"]):
            np.testing.assert_array_equal(
                np.asarray(a[i, : end + 1]), np.asarray(hidden[i, : end + 1])
            )
        for key in ("mapping", "lookup"):
            np.testing.assert_array_equal(
                np.asarray(full["history"][-1][key]), np.asarray(altered["history"][-1][key])
            )
        for j, failure in enumerate(cpu["failure"]):
            if failure:
                if (
                    full["active"][j].any().item()
                    or cpu["route"][j] != -1
                    or (cpu["place"][j] >= 0).any()
                    or cpu["writes"][j].any()
                ):
                    raise ValueError("unavailable payload entered computation or reading")

        # Unshifted future actions cannot change first-action logits or the memory.
        def first(tape):
            return decode(model, full["memory"], full["writer"], forced=tape)["logits"][:, 0]

        logits = first(batch["tape"])
        np.testing.assert_array_equal(
            np.asarray(logits), np.asarray(first(mx.zeros_like(batch["tape"])))
        )
        check_relative_terms(full, batch, cpu, logits)


def samples():
    """First actual event, each bucket, both unavailable inputs and each depth."""
    cursor = BOUNDARY
    while cursor.next(MAX_TEXT).stream == "text":
        cursor = cursor.advance(cursor.next(MAX_TEXT))
    first = cursor.next(MAX_TEXT)
    yield first
    sizes = {128, 256, 512, 1024} - {first.context}
    depths = {1, 2, 3} - {first.depth}
    unmet = {"unavailable", "invalid", "prefix", "eighth", "revised", "clock"}
    for phase in range(first.phase, 5):
        for i in range(start(phase), EVENTS[phase]):
            context = bucket(phase, i)
            depth = event_depth(phase, i)
            if not unmet and context not in sizes and depth not in depths:
                continue
            rows = event_rows(phase, i)
            flags = {r.result.status for r in rows if r.result}
            if any(len(r.program) == 8 for r in rows):
                flags.add("eighth")
            if i % 4 == 2:
                flags.add("prefix")
            if any(r.family == "revision" for r in rows):
                flags.add("revised")
            if any(r.family == "temporal" for r in rows):
                flags.add("clock")
            if context in sizes or depth in depths or flags & unmet:
                item = Work("event", phase, i, depth, context, i % 4 == 2)
                if item != first:
                    yield item
                sizes.discard(context)
                depths.discard(depth)
                unmet -= flags
                if not (sizes or depths or unmet):
                    return
    raise ValueError("insufficient verification coverage")


def gradients(owner, model, opt, corpus, body, tick):
    stepper = Stepper(model, opt)
    result = []
    seen = set()
    for item in samples():
        data = prepare(corpus, item, repair=body["repair"])
        rows = event_rows(item.phase, item.index)
        for r in rows:
            if r.result and r.result.status != "ok":
                if r.answer != (*corpus.tokenizer.encode("unknown").ids, TURN):
                    raise ValueError("wrong unavailable response")
                if not any(
                    other.request == r.request and other.result and other.result.status == "ok"
                    for other in rows
                ):
                    raise ValueError("unpaired return input")
        if (
            not result or data.counts["unavailable"] or data.counts["invalid"]
        ) and item.context <= 256:
            verify_observation(model, data, tick)
        g, n, metrics = stepper.gradients(data, tick)
        sums = metrics["signals"]
        normalized = metrics["losses"].copy()
        counts = metrics["counts"]
        for old, new in (
            ("previous", "balanced_previous"),
            ("version", "balanced_version"),
            ("same", "grounded_same"),
            ("role", "grounded_role"),
        ):
            if counts.get(old, 0):
                normalized[old] = sums[new] / counts[old]
        expected = sum(
            weight * normalized.get(name, 0)
            for weight, name in zip(COEFFICIENTS, (*TERMS, *AUX), strict=True)
        )
        if not math.isclose(expected, metrics["loss"], rel_tol=1e-5, abs_tol=1e-5):
            raise ArithmeticError("optimizer denominators do not reproduce objective")
        seen.update(k for k, v in metrics["gradients"].items() if v > 0)
        result.append(
            dict(
                item=asdict(item),
                work=data.identity,
                loss=metrics["loss"],
                preclip=n.item(),
                peak=memory(),
                counts=counts,
                gradients=metrics["gradients"],
                signals=sums,
            )
        )
        print(item, round(metrics["loss"], 4), round(n.item(), 3), memory(), flush=True)
        del g, n
        tick()
    required = {
        "binding",
        "memory",
        "action",
        "decoder",
        "answer.output",
        "answer.route",
        "reader",
        "clock",
        "compare",
        "prefix",
        "interface.carry",
        "bridge",
        "shared",
    }
    if not required <= seen:
        raise ArithmeticError("inactive gradient groups: " + repr(required - seen))
    return result


def qualify(owner):
    if not __debug__ or locked(home() / "supervisor.lock"):
        raise ValueError("run native verification with assertions and no supervisor")

    def tick():
        if owner.tick(memory(), training=True):
            raise InterruptedError(owner.pause)

    host = device()
    corpus, material, schedule = inputs(tick)
    line, parent, body = scope(owner, host, corpus, material, schedule, tick)
    store = Store(owner, line["identity"])
    model = Assembly()
    opt = Hybrid(model)
    if store.pair() != parent or store.restore(model, opt) != parent:
        raise ValueError("wrong incoming roll")
    with Journal(home(), owner.id) as journal:
        if journal.seek(parent) or journal.position != BOUNDARY.update:
            raise ValueError("unsettled journal")
    course = Course(corpus, schedule, line["capacity"])
    data = course.prepare(BOUNDARY, dict(parent["run"], repair=body["repair"]))
    check_continuation(model, data, parent["next"])
    print("Exact restoration and next input", data.identity, flush=True)
    event, _ = causal(model, corpus.tokenizer, DecimalEngine(), owner)
    sequence(model, event)
    tick()
    attention = probe(model, tick)
    probes = gradients(owner, model, opt, corpus, body, tick)
    # Re-open the pinned files after *all* backward passes to detect any state mutation.
    validate(opt, BOUNDARY.clocks)
    for filename, tree in (("model", model.trainable_parameters()), ("optimizer", opt.state)):
        source = home() / "pins" / "before-repair" / (filename + ".safetensors")
        exact(mx.load(str(source)), dict(tree_flatten(tree)))
    check_continuation(model, data, parent["next"])
    if store.pair() != parent or Cursor(**parent["cursor"]) != BOUNDARY:
        raise ValueError("moved boundary")
    tick()
    path = home() / "repair.json"
    report = dict(
        scope=body,
        job=owner.id,
        probes=probes,
        attention=attention,
        clocks=parent["clocks"],
        next_work=data.identity,
        peak=memory(),
    )
    if path.exists():
        prior = checked(path)
        if prior["scope"] != body:
            raise ValueError("changed qualification scope")
        return prior
    return publish(path, report)


if __name__ == "__main__":
    with session("grounded-verification", reserve=BUDGET_RESERVE, seconds=1800) as owner:
        receipt = qualify(owner)
        owner.show(
            state="verified transition",
            applied=BOUNDARY.update,
            durable=BOUNDARY.update,
            labels=BOUNDARY.labels,
            validation=receipt["identity"],
        )
        print(receipt["identity"], round(owner.elapsed, 3), owner.peak)
