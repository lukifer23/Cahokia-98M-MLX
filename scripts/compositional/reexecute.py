"""One bounded native re-execution. No new scheduled work, training arm or selection."""

from collections import Counter
from math import isfinite
from time import monotonic

import mlx.core as mx
from mlx.utils import tree_flatten

from cahokia.iii.artifacts import sign
from cahokia.iii.manager import Journal
from cahokia.iii.snapshots import digests, head
from cahokia.iii.state import boundary
from cahokia.iii.training import validate_optimizer
from scripts.binding import storage
from scripts.confluence_next import recovery, worker as native
from scripts.deliberation import migration, runtime, spec
from scripts.iii_pair.worker import verify_rolls
from scripts.retention import book
from scripts.retention.custody import wire
from . import reconstitution as audit


def repeat(stepper, work, update, guard):
    """Differentiate the same real minibatches twice. Neither gradient is applied."""
    at = monotonic()
    before = digests(stepper.model, stepper.opt)
    grads, _, a = stepper.gradients(work, guard=guard)
    again, _, b = stepper.gradients(work, guard=guard)
    guard()
    left, right = map(lambda g: dict(tree_flatten(g)), (grads, again))
    if (
        a["loss"] != b["loss"]
        or a["losses"] != b["losses"]
        or left.keys() != right.keys()
        or left.keys() != stepper.model.config.model.inventory().keys()
        or sum(v.size for v in left.values()) != 82051792
    ):
        raise ArithmeticError("different fixed-state forward or gradient inventory")
    differences = {}
    for k, v in left.items():
        w = right[k]
        if w.shape != v.shape or w.dtype != v.dtype:
            raise ArithmeticError("incompatible repeated gradient")
        differences[k] = (mx.sum(v != w), mx.max(mx.abs(v - w)))
    mx.eval(differences)
    changed = {}
    for k, (count, peak) in differences.items():
        if not isfinite(peak.item()):
            raise ArithmeticError("nonfinite repeat")
        if count.item():
            changed[k] = dict(count=count.item(), maximum=peak.item())
    if digests(stepper.model, stepper.opt) != before:
        raise ArithmeticError("repeated gradient check changed training state")
    return dict(
        update=update,
        work=work.identity,
        tensors=before,
        changed=changed,
        norms=[a["gradient_norm"], b["gradient_norm"]],
        loss=a["loss"],
        seconds=monotonic() - at,
    )


def run(plan, i, x, baseline, practice, stepper, p, guard, limits, show):
    cfg = practice.cfg
    state = x.trail.state
    scheduled = x.prepared["work"]
    interval = audit.interval_for(plan)
    if (
        plan["reconstitution"] != audit.scope(x.trail.describe(), scheduled, interval)
        or plan["start"] != plan["end"]
        or plan["job"] != "train"
        or x.intent
        or p.update != interval.saved
        or x.trail.pending != audit.original(x, interval)
    ):
        raise PermissionError("different physical reconstruction")
    root = x.folder / "reexecution"
    if root.resolve() != root:
        raise ValueError("redirected physical journal")
    root.mkdir(exist_ok=True)
    journal = Journal(root, i, state["chain"], plan["identity"])
    probes = []
    stepper.model.train()
    first = None
    try:
        for old in x.trail.pending:
            guard(90)
            update = p.update + 1
            if update in interval.probes:
                pair = repeat(stepper, practice.work(p), update, guard)
                probes.append(pair)
                book.ensure(
                    root / f"{i}-{update}.json",
                    sign(dict(ledger=i, decision=plan["identity"], **pair)),
                )
            row = dict(native.apply(practice, stepper, p), health=None, original=old["identity"])
            if old["health"] is not None:
                # This observation belongs only to the abandoned state.
                row["prior_health"] = old["health"]
            journal.append(row)
            changes = audit.compare(old, row, cfg.training.clip_norm)
            if changes and first is None:
                first = update
            if update == interval.saved + 1 and row["loss"] != old["loss"]:
                raise ArithmeticError("first loss after restore changed")
            if update in interval.probes and row["loss"] != probes[-1]["loss"]:
                raise ArithmeticError("different forward when applying")
            # Keep the original, authenticated time to the next health observation.
            p = recovery.advance(cfg, practice.total, scheduled, p, old, base=spec.BASE)
            if update % 16 == 0 or update in interval.probes or update == interval.applied:
                show(
                    "re-executing",
                    rebuilt=update,
                    first_difference=first,
                    unequal_gradients=[
                        sum(v["count"] for v in pair["changed"].values()) for pair in probes
                    ],
                    memory=guard(80),
                    reading=limits.last_reading,
                )
    finally:
        try:
            journal.sync()
        finally:
            journal.close()
    if p != x.trail.progress or p.update != plan["start"]:
        raise ArithmeticError("wrong endpoint of reconstruction")
    rows, summary = audit.logs(x, i, plan)
    if summary["first_difference"] != first or rows[-1]["identity"] != journal.digest:
        raise ValueError("physical journal changed")
    guard(75)
    proof = practice.proof(stepper, p)
    if proof["work"] != scheduled[p.update - spec.BASE]:
        raise ArithmeticError("wrong successor")
    record = sign(
        dict(
            ledger=i,
            decision=plan["identity"],
            probes=probes,
            next=proof,
            tensors=digests(stepper.model, stepper.opt),
            summary=summary,
            journal=journal.digest,
        )
    )
    book.ensure(root / f"{i}.json", record)
    chain = plan["boundary"]["continuity"]
    why = "reconstitution-" + record["identity"]
    # Keep the exact metadata even after rotation, including an interrupted publish.
    expected = wire(
        boundary(
            cfg,
            x.parent.run,
            p,
            parent=state["identity"],
            decision=plan["identity"],
            ledger=i,
            digests=record["tensors"],
            rates=validate_optimizer(cfg, stepper.opt, p.update),
            probe=proof,
            reason=why,
            chain=chain,
        )
    )
    book.ensure(root / f"{i}-state.json", expected)
    at = monotonic()
    saved = storage.publish(x, plan, i, stepper, p, state, proof, chain, why, limits)
    seconds = monotonic() - at
    if saved != expected:
        raise ValueError("different reconstructed checkpoint")
    show(
        "verifying-reconstruction",
        durable=p.update,
        checkpoint=saved["identity"],
        memory=guard(45),
        reading=limits.last_reading,
    )
    verify_rolls(x.folder, cfg, x.parent.run, saved)
    _, after = migration.reload(
        baseline, practice, x.parent.run, saved, head(x.folder / "checkpoints")
    )
    if p != after:
        raise ArithmeticError("reloaded cursor mismatch")
    return dict(
        applied=p.update,
        durable=p.update,
        checkpoint=saved["identity"],
        chain=chain,
        saved=saved,
        reconstitution=record["identity"],
        replayed=len(rows),
        reason="reconstitution",
        saves=[[p.update, seconds]],
        blocks=runtime.blocks(x.trail.rows, plan["control_rate"]),
        streams=dict(Counter(r["stream"] for r in x.trail.rows)),
        natural=p.exposure["natural"],
    )
