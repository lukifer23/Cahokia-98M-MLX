"""Keep the Deliberation model, loss, Stepper, journal, health, optimizer and save schedule."""

from dataclasses import replace
from math import isfinite
import signal
from time import monotonic

import mlx.core as mx
from mlx.utils import tree_flatten

from cahokia.iii.artifacts import sign, write_json
from cahokia.iii.config import FIELDS, OPS, ADDRESSES
from cahokia.iii.objectives import event_work
from cahokia.iii.snapshots import digests, head
from cahokia.iii.training import validate_optimizer
from scripts.binding import storage
from scripts.deliberation import checks, custody as prior, migration, spec, worker
from scripts.retention import book
from . import custody, curriculum, history, material, policy, teacher


class Practice(migration.Practice):
    def __init__(self, prepared, corpus):
        super().__init__(prepared, corpus)
        self.stream = curriculum.Stream(self.cfg, corpus.tokenizer, self.engine, self.material)


def incoming(plan, i, x, b, guard):
    state = x.trail.state
    if plan["boundary"] != x.trail.describe() or plan["run"] != x.parent.run["identity"]:
        raise ValueError("changed incoming boundary")
    at = monotonic()
    path = x.parent.pin if state["update"] == spec.BASE else head(x.folder / "checkpoints")
    practice = (
        Practice(x.prepared, b.corpus)
        if x.prepared is not None
        else migration.Practice(x.frozen.prepared, b.corpus)
    )
    stepper, p = migration.reload(b, practice, x.parent.run, state, path)
    proof = sign(
        dict(
            ledger=i,
            decision=plan["identity"],
            run=plan["run"],
            checkpoint=state["identity"],
            tensors=state["tensors"],
            proof=state["next"],
            seconds=monotonic() - at,
        )
    )
    write_json(x.folder / "restored" / f"{i}.json", proof)
    guard()
    return stepper, teacher.Progress(**vars(p)), practice, proof


def engineering(stepper, practice, guard):
    """Actual scheduled rows. Check all pass depths and differentiate without applying."""
    net = stepper.model
    before = digests(net, stepper.opt)
    net.eval()
    selected = {}
    for j in sorted(curriculum.plan()):
        if j % 16 == 0:
            guard()
        batch = practice.batch(j)
        if batch.depth == 1:
            continue
        if any(len(ex.event.program) == 8 and ex.event.required for ex in batch.examples):
            selected.setdefault("bounded", batch)
        if any(
            ex.event.family == "integrated"
            and ex.event.clock.elapsed is not None
            and ex.event.required
            for ex in batch.examples
        ):
            selected.setdefault("elapsed", batch)
        if len(selected) == 2:
            break
    ex = next(
        ex
        for ex in selected["bounded"].examples
        if ex.event.required and len(ex.event.program) == 8
    )
    outputs = []
    paths = {}
    for d in (1, 2, 3):
        guard()
        forward, report = checks.causal(net, ex, d, practice.engine)
        paths[str(d)] = report
        outputs.append(forward.writer)
    if (
        not mx.array_equal(outputs[1], outputs[2]).item()
        or mx.array_equal(outputs[0], outputs[1]).item()
    ):
        raise ArithmeticError("different commitment point")
    # Check the observer on a real training call before it is used for held-out
    # inference. It must recover the very same selected tape, including a halt.
    from .observe import Trace, intervention

    trace = Trace(net)
    reply = intervention(
        trace, practice.corpus.tokenizer, practice.engine, ex.event, "marker", depth=3, guard=guard
    )
    selected_tape = trace.programs(ex.event, reply, net.commit(3))["selected"]
    representations = trace.states(net.commit(3))
    if any(not mx.all(mx.isfinite(v)).item() for v in representations.values()):
        raise ArithmeticError("nonfinite commitment probe")
    paths["3"].update(observed_writes=len(selected_tape), measured_passes=list(representations))
    net.train()
    reports = {}
    for k in ("bounded", "elapsed"):
        group = selected[k]
        work = event_work(group, practice.cfg.training.event_microbatch)
        grads, _, stats = stepper.gradients(work, guard=guard)
        flat = dict(tree_flatten(grads))
        activity = {
            name: mx.linalg.norm(flat[name]).item() for name in net.config.model.additions()
        }
        writer = flat["writer.weight"][-FIELDS:]
        final = {
            name: mx.linalg.norm(part).item()
            for name, part in (
                ("opcode", writer[:OPS]),
                ("left", writer[OPS : OPS + ADDRESSES]),
                ("right", writer[OPS + ADDRESSES :]),
            )
        }
        if (
            any(not isfinite(v) or v < 0 for v in (*activity.values(), *final.values()))
            or k == "elapsed"
            and not all(activity.values())
            or k == "bounded"
            and not all(final.values())
        ):
            raise ArithmeticError("missing or nonfinite supervision")
        reports[k] = dict(
            work=work.identity,
            depth=group.depth,
            fields=work.counts["fields"],
            eighth=final,
            activity=activity,
            **stats,
        )
    if digests(net, stepper.opt) != before:
        raise ArithmeticError("engineering checks altered tensors")
    return dict(paths=paths, gradients=reports, memory=guard())


def fork(plan, i, x, b, practice, p, guard, show):
    show("linking-migrated-origin", applied=p.update, durable=p.update)
    origin = custody.linked(x, plan, i, create=True)
    state = origin.state
    linked, after = migration.reload(b, practice, origin.run, state, origin.pin)
    if (
        p != after
        or after.cursor != spec.START
        or list(validate_optimizer(practice.cfg, linked.opt, p.update)) != state["rates"]
    ):
        raise ValueError("changed AdamW or Muon state, schedule or cursor")
    show("bounded-native-paths")
    tests = engineering(linked, practice, guard)
    if (
        practice.proof(linked, after) != state["next"]
        or digests(linked.model, linked.opt) != state["tensors"]
    ):
        raise ArithmeticError("fork changed the exact next loss or clock")
    return dict(
        lineage=origin.run,
        linked=state["identity"],
        next=state["next"],
        tensors=state["tensors"],
        rates=state["rates"],
        engineering=tests,
    )


def sustained(plan, i, x, practice, stepper, p, guard, limits, show):
    """Ask the inherited worker to save at a boundary on the first pressure warning."""
    previous = signal.getsignal(signal.SIGTERM)
    warning = None

    def monitor(margin=20):
        nonlocal warning
        memory = guard(margin)
        reading = limits.last_reading
        landing = not reading["on_ac"] and reading["battery_percent"] <= 27
        if (limits.guard.strikes or landing) and warning is None:
            # The inherited train loop installs a managed pause handler for
            # the duration of training. No signal is sent to another process.
            pause = signal.getsignal(signal.SIGTERM)
            if not callable(pause) or pause is previous:
                raise RuntimeError("managed pause unavailable")
            warning = limits.last_reading
            pause(signal.SIGTERM, None)
            show("resource-pause", memory=memory, reading=warning)
        return memory

    data, saved, rows = worker.train(plan, i, x, practice, stepper, p, monitor, limits, show)
    if warning is not None:
        data["pressure_warning" if limits.guard.strikes else "resource_warning"] = warning
        if data["reason"] == "operator-pause":
            data["reason"] = "resource-pause"
    return data, saved, rows


def execute(plan, i, x, b, guard, limits, show):
    job = plan["job"]
    if job == "repair":
        storage.commit(x.folder, x.intent, x.parent.config, x.parent.run)
        x.intent = None
        history.verify(x)
    stepper, p, practice, proof = incoming(plan, i, x, b, guard)
    state = x.trail.state
    show(
        "restored",
        applied=x.trail.progress.update,
        durable=p.update,
        checkpoint=state["identity"],
        next=proof["proof"],
        tensors=proof["tensors"],
        memory=guard(),
        reading=limits.last_reading,
    )
    if "reconstitution" in plan:
        from .reexecute import run

        data = run(plan, i, x, b, practice, stepper, p, guard, limits, show)
    elif job in book.TRAIN:
        data, saved, rows = sustained(plan, i, x, practice, stepper, p, guard, limits, show)
        if job == "qualify" and data["applied"] == policy.COVER:
            show("qualification-reload", applied=policy.COVER, durable=policy.COVER)
            fresh, after = migration.reload(
                b, practice, x.parent.run, saved, head(x.folder / "checkpoints")
            )
            if (
                after.update != policy.COVER
                or len(rows) != 128
                or [r["work"] for r in rows] != x.prepared["work"][:128]
            ):
                raise ValueError("qualification deviated from seal")
            data["qualification"] = checks.qualification(
                fresh, practice, plan, i, saved, rows, guard
            )
    else:
        data = dict(
            applied=x.trail.progress.update,
            durable=p.update,
            checkpoint=state["identity"],
            chain=plan["boundary"]["continuity"],
        )
        if job == "prepare":
            data["prepared"] = material.build(b, x, practice.engine, guard, show)
        elif job == "fork":
            data.update(fork(plan, i, x, b, practice, p, guard, show))
        elif job == "repair":
            data["publication"] = plan["repair"]["identity"]
        else:
            from . import assessment

            if job in policy.POST:
                prior.check_pin(
                    replace(x.parent, directory=x.folder, state=state),
                    x.folder / "checkpoints",
                    job == "review",
                )
            stepper.model.eval()
            data.update(assessment.measure(plan, i, x, b, practice, stepper, guard, show))
        if (
            digests(stepper.model, stepper.opt) != state["tensors"]
            or practice.proof(stepper, p) != state["next"]
        ):
            raise ArithmeticError("read-only operation changed tensors, clock or next work")
    return dict(data, restore=proof["identity"])
