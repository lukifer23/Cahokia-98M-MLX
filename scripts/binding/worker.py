"""Reuse the native optimizer, event loss, evaluation clock and scientific step receipts."""

import signal
from time import monotonic, time

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.config import fingerprint
from cahokia.iii.manager import Journal
from cahokia.iii.objectives import event_work
from cahokia.iii.snapshots import digests
from cahokia.iii.training import next_work
from scripts.confluence_next import elementary, recovery, worker as native
from scripts.iii_pair.worker import verify_rolls
from scripts.retention import book, extended_worker as ext
from . import curriculum, custody as c, material, storage
from .material import START


class Practice(native.Practice):
    def __init__(self, x, corpus):
        super().__init__(
            x.parent.config,
            corpus,
            DecimalEngine(),
            x.prepared["reserved"],
            x.parent.run["targets"],
        )
        self.prepared = x.prepared
        self.stream = curriculum.Stream(self.cfg, corpus.tokenizer, self.engine, self.material)

    def work(self, p):
        j = p.update - START
        s = self.prepared["summary"]
        if p.cursor.stage != 1 or not 0 <= j <= s["steps"]:
            raise ValueError("outside elementary schedule")
        name, n, depth = p.cursor.next(self.cfg)
        if name == "event":
            batch = self.stream.batch(n)
            if (
                batch.depth != depth
                or fingerprint(dict(batch.exposure()))
                != self.prepared["events"][n - curriculum.FIRST]
            ):
                raise ValueError("different procedural labels")
            work = event_work(batch, self.cfg.training.event_microbatch)
        else:
            work = next_work(self.cfg, self.corpus, self.engine, p)
        if j == s["steps"]:
            if name != "text" or vars(p.cursor) != s["end"]:
                raise ValueError("different endpoint witness")
        elif work.identity != self.prepared["work"][j]:
            raise ValueError("unmatched realized work")
        return work


def agreement(row, ref):
    """Compare recorded quantities only. Own-state reconstruction remains exact."""
    if any(
        row[k] != ref[k] for k in ("work", "update", "exposure", "stream", "depth", "lr_fraction")
    ):
        raise ValueError("different shared text application")
    return dict(
        update=row["update"],
        work=row["work"],
        exact={
            k: row[k] == ref[k]
            for k in ("loss", "losses", "gradient_norm", "gradient_groups", "clip_multiplier")
        },
        delta={k: row[k] - ref[k] for k in ("loss", "gradient_norm", "clip_multiplier")},
    )


def train(plan, i, x, practice, stepper, p, guard, limits, show):
    cfg = practice.cfg
    stepper.model.train()
    state = x.trail.state
    rows = [*x.matched.trail.rows, *x.trail.rows]
    rates = elementary.blocks(rows, plan["control_rate"])
    saves = []
    stop = False
    last = monotonic()

    def pause(*_):
        nonlocal stop
        stop = True

    def advance(row):
        return recovery.advance(cfg, practice.total, x.prepared["work"], p, row, base=START)

    def save(chain, why):
        nonlocal state, last
        if state["update"] == p.update:
            return
        at = monotonic()
        state = storage.publish(
            x, plan, i, stepper, p, state, practice.proof(stepper, p), chain, why, limits
        )
        last = monotonic()
        saves.append([p.update, last - at])
        show(
            "saved",
            applied=p.update,
            durable=state["update"],
            checkpoint=state["identity"],
            next=state["next"],
        )

    handlers = {s: signal.signal(s, pause) for s in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)}
    try:
        for old in x.trail.pending:
            guard(75)
            if stop:
                raise InterruptedError("reconstruction paused")
            recovery.verify_rebuilt(old, native.apply(practice, stepper, p))
            p = advance(old)
            if (
                p.update in (START + 1, plan["start"])
                or monotonic() - last >= cfg.training.save_seconds
            ):
                save(old["identity"], "reconstructed")
        if p != x.trail.progress or state["chain"] != plan["boundary"]["continuity"]:
            raise ArithmeticError("uncovered work")
        reason = "slice"
        journal = Journal(x.folder, i, state["chain"], plan["identity"])
        try:
            while p.update < plan["end"]:
                due = p.validation_seconds >= cfg.training.validation_seconds
                margin = 135 if due else 75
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
                j = p.update - START - 1
                if j < 3:
                    agreement(rec, x.control.trail.rows[j])
                if j == 3 and (
                    rec["stream"] != "event" or rec["work"] == x.control.trail.rows[j]["work"]
                ):
                    raise ValueError("incorrect first divergence")
                if p.update == plan["start"] + 1:
                    save(journal.sync(), "cover")
                if len(rows) % elementary.BLOCK == 0:
                    rates.append(elementary.block(rows[-elementary.BLOCK :], plan["control_rate"]))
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
                        rate=rates[-1]["rate"],
                        memory=guard(10),
                        reading=limits.last_reading,
                        next=list(p.cursor.next(cfg)),
                        natural=p.exposure["natural"],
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
                raise ArithmeticError("uncovered journal")
        finally:
            try:
                journal.sync()
            finally:
                journal.close()
        if state["update"] >= START + 2:
            verify_rolls(x.folder, cfg, x.parent.run, state)
        added = rows[len(x.matched.trail.rows) :]
        if len(added) >= 64:
            x.validate_activity(added[:64])
        return dict(
            applied=p.update,
            checkpoint=state["identity"],
            chain=state["chain"],
            replayed=len(x.trail.pending),
            reason=reason,
            saves=saves,
            blocks=rates,
            common=[agreement(r, x.control.trail.rows[k]) for k, r in enumerate(added[:3])],
        )
    finally:
        for s, f in handlers.items():
            signal.signal(s, f)


def execute(plan, i, x, b, guard, limits, show):
    job = plan["job"]
    if job == "repair":
        from .release import training_history

        storage.commit(x.folder, x.intent, x.parent.config, x.parent.run)
        x.intent = None
        training_history(x)
        if x.trail.describe() != plan["boundary"]:
            raise ValueError("changed recovery boundary")
    practice = ext.Practice(x.control, b.corpus) if job == "seal" else Practice(x, b.corpus)
    stepper, p, proof = ext.restore_head(plan, i, x, b, practice, guard)
    state = x.trail.state
    show(
        "restored",
        checkpoint=proof["checkpoint"],
        durable=p.update,
        applied=x.trail.progress.update,
        next=proof["proof"],
    )
    if job in book.TRAIN:
        data = train(plan, i, x, practice, stepper, p, guard, limits, show)
    else:
        data = dict(
            applied=x.trail.progress.update,
            durable=p.update,
            checkpoint=state["identity"],
            chain=plan["boundary"]["continuity"],
        )
        if job == "seal":
            show("rotation-test")
            data["rotation"] = storage.exercise(x.control, x.folder)
            guard()
            prepared = c.prior.wire(material.build(b, x.control, guard, show))
            src = c.origin(x.parent, plan, i, fingerprint(prepared), publish=True)
            data.update(prepared=prepared, lineage=src.run["identity"], fork=src.state["identity"])
        elif job == "repair":
            data["publication"] = plan["repair"]["identity"]
        else:
            from . import assessment

            stepper.model.eval()
            data.update(assessment.assess(plan, i, x, b, practice, stepper, guard, limits, show))
        if (
            digests(stepper.model, stepper.opt) != state["tensors"]
            or practice.proof(stepper, p) != state["next"]
        ):
            raise ArithmeticError("assessment changed checkpoint")
    return dict(data, restore=proof["identity"])
