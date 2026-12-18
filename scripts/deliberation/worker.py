"""Successor work on the III production Stepper, Journal, health and publication paths."""

from collections import Counter
from dataclasses import replace
import signal
from time import monotonic, time

from cahokia.iii.manager import Journal
from cahokia.iii.snapshots import digests, head
from scripts.binding import storage as disk
from scripts.confluence_next import elementary, recovery, worker as native
from scripts.iii_pair.worker import verify_rolls
from scripts.retention import book, extended_worker as ext
from . import checks, custody as c, history, material, migration, release, runtime, spec


def train(plan, i, x, practice, stepper, p, guard, limits, show):
    cfg = practice.cfg
    stepper.model.train()
    state = x.trail.state
    rows = list(x.trail.rows)
    rates = runtime.blocks(rows, plan["control_rate"])
    saves = []
    stop = False
    last = monotonic()

    def pause(*_):
        nonlocal stop
        stop = True

    def advance(row):
        return recovery.advance(cfg, practice.total, x.prepared["work"], p, row, base=spec.BASE)

    def save(chain, why):
        nonlocal state, last
        if p.update == state["update"]:
            return
        at = monotonic()
        proof = practice.proof(stepper, p)
        state = disk.publish(x, plan, i, stepper, p, state, proof, chain, why, limits)
        last = monotonic()
        saves.append([p.update, last - at])
        show(
            "saved",
            applied=p.update,
            durable=state["update"],
            checkpoint=state["identity"],
            next=state["next"],
            reading=limits.last_reading,
            memory=guard(10),
        )

    handlers = {s: signal.signal(s, pause) for s in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)}
    try:
        for old in x.trail.pending:
            guard(90)
            if stop:
                raise InterruptedError("managed stop during reconstruction")
            recovery.verify_rebuilt(old, native.apply(practice, stepper, p))
            p = advance(old)
            if (
                p.update in (spec.BASE + 1, plan["start"])
                or monotonic() - last >= cfg.training.save_seconds
            ):
                save(old["identity"], "reconstructed")
        if p != x.trail.progress or state["chain"] != plan["boundary"]["continuity"]:
            raise ArithmeticError("uncovered history")
        reason = "slice"
        journal = Journal(x.folder, i, state["chain"], plan["identity"])
        try:
            while p.update < plan["end"]:
                due = p.validation_seconds >= cfg.training.validation_seconds
                margin = (135 if due else 75) + (120 if plan["job"] == "qualify" else 0)
                if stop or limits.left < margin or time() + margin >= plan["deadline"] - 10:
                    reason = "operator-pause" if stop else "bounded-stop"
                    break
                guard(50)
                review = None
                if due:
                    show("health", applied=p.update, durable=state["update"])
                    review = ext.health(
                        x.folder, plan, i, stepper, practice, p, journal.sync(), guard
                    )
                rec = dict(native.apply(practice, stepper, p), health=review)
                p = advance(rec)
                journal.append(rec)
                rows.append(rec)
                if p.update == plan["start"] + 1:
                    save(journal.sync(), "cover")
                if len(rows) % runtime.BLOCK == 0:
                    rates.append(runtime.block(rows[-runtime.BLOCK :], plan["control_rate"]))
                    if elementary.too_slow(rates):
                        reason = "throughput-stop"
                        break
                if monotonic() - last >= cfg.training.save_seconds:
                    save(journal.sync(), "rolling")
                if p.update % 8 == 0 or rec["stream"] == "event":
                    show(
                        "training",
                        applied=p.update,
                        durable=state["update"],
                        checkpoint=state["identity"],
                        cursor=vars(p.cursor),
                        memory=guard(10),
                        reading=limits.last_reading,
                        next=list(p.cursor.next(cfg)),
                        natural=p.exposure["natural"],
                        rate=rates[-1]["rate"] if rates else None,
                        reference=plan["control_rate"],
                        blocks=len(rates),
                        journal=journal.digest,
                        **{
                            k: rec[k]
                            for k in (
                                "stream",
                                "loss",
                                "losses",
                                "gradient_norm",
                                "gradient_groups",
                                "clip_multiplier",
                            )
                        },
                    )
            save(journal.sync(), reason)
            if journal.digest != state["chain"]:
                raise ArithmeticError("unpublished journal")
        finally:
            try:
                journal.sync()
            finally:
                journal.close()
        if p.update >= spec.BASE + 2:
            verify_rolls(x.folder, cfg, x.parent.run, state)
        if p.update == spec.END:
            c.check_pin(
                replace(x.parent, directory=x.folder, state=state), x.folder / "checkpoints", True
            )
            limits.space()
        counts = Counter(r["stream"] for r in rows)
        return (
            dict(
                applied=p.update,
                durable=state["update"],
                checkpoint=state["identity"],
                chain=state["chain"],
                replayed=len(x.trail.pending),
                reason=reason,
                saves=saves,
                blocks=rates,
                streams=dict(counts),
                natural=p.exposure["natural"],
            ),
            state,
            rows,
        )
    finally:
        for s, fn in handlers.items():
            signal.signal(s, fn)


def execute(plan, i, x, b, guard, limits, show):
    job = plan["job"]
    if job == "repair":
        disk.commit(x.folder, x.intent, x.parent.config, x.parent.run)
        x.intent = None
        history.verify(x)
    stepper, p, practice, proof = migration.incoming(plan, i, x, b, guard)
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
    if job in book.TRAIN:
        data, saved, rows = train(plan, i, x, practice, stepper, p, guard, limits, show)
        if job == "qualify" and data["applied"] == release.COVER:
            show("qualification-reload", applied=release.COVER, durable=release.COVER)
            fresh, after = migration.reload(
                b, practice, x.parent.run, saved, head(x.folder / "checkpoints")
            )
            if after.update != release.COVER or len(rows) != 128:
                raise ValueError("incorrect qualification coverage")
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
            data["prepared"] = material.build(b, x.historical, practice.engine, guard, show)
        elif job == "migrate":
            data.update(migration.migrate(plan, i, x, b, stepper, p, guard, limits, show))
        elif job == "repair":
            data["publication"] = plan["repair"]["identity"]
        else:
            from . import assessment

            stepper.model.eval()
            data.update(assessment.measure(plan, i, x, b, practice, stepper, guard, show))
        if (
            digests(stepper.model, stepper.opt) != state["tensors"]
            or practice.proof(stepper, p) != state["next"]
        ):
            raise ArithmeticError("read-only job changed incoming tensors or next work")
    return dict(data, restore=proof["identity"])
