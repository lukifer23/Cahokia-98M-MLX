"""Metered corrected fork using the native model, optimizer, review and checkpoint code."""

from collections import Counter
from dataclasses import replace
import signal
from time import monotonic, time

from mlx.utils import tree_flatten
from cahokia.iii.artifacts import sign, write_json, check, read_json
from cahokia.iii.config import fingerprint
from cahokia.iii.evaluation import evaluate
from cahokia.iii.limits import LimitExceeded
from cahokia.iii.manager import Journal
from cahokia.iii.model import CahokiaIII
from cahokia.iii.objectives import event_work
from cahokia.iii.protocol import Review, TIERS
from cahokia.iii.snapshots import digests, head, restore, publish, pin
from cahokia.iii.state import verify_boundary
from cahokia.iii.training import Stepper, new_optimizer, next_work
from scripts.confluence import spec
from scripts.confluence.model import Confluence
from scripts.confluence.worker import check_paths, migrate, movement
from scripts.confluence_analysis import managed, training
from scripts.iii_pair.worker import first_boundary, verify_rolls
from scripts.iii_select.learn import load
from . import admit, recovery, rehearsal, visible


class Practice:
    def __init__(self, cfg, corpus, engine, material, total):
        self.cfg = cfg
        self.corpus = corpus
        self.engine = engine
        self.material = material
        self.total = total
        self.blocked = set(map(tuple, material["blocked"]))
        self.forbidden = set(material["forbidden"])

    def batch(self, index):
        data = rehearsal.examples(
            self.cfg,
            self.corpus.tokenizer,
            self.engine,
            index,
            self.blocked,
            self.forbidden,
        )
        offset = index - visible.FIRST
        if (
            not 0 <= offset < 256
            or fingerprint(dict(data.exposure())) != self.material["events"][offset]
        ):
            raise ValueError("unmatched accepted event exposure")
        return data

    def work(self, p):
        stream, index, _ = p.cursor.next(self.cfg)
        if stream == "event":
            w = event_work(self.batch(index), self.cfg.training.event_microbatch)
        else:
            w = next_work(self.cfg, self.corpus, self.engine, p)
        if (
            p.update < spec.END
            and self.material["work"][p.update - spec.BASE] != w.identity
        ):
            raise ValueError("unmatched work identity")
        return w

    def proof(self, stepper, p):
        w = self.work(p)
        return dict(
            work=w.identity,
            schedule=list(p.scheduled(self.cfg, self.total)),
            fraction=p.fraction(self.cfg, self.total),
            loss=stepper.evaluate(w),
        )

    def check(self, net, guard, base=None):
        return check_paths(
            net,
            self.batch(visible.FIRST),
            self.corpus.tokenizer,
            self.engine,
            guard,
            base,
        )


def restored(plan, i, run, state, source, archive, practice, guard):
    start = monotonic()
    cfg = practice.cfg
    net = Confluence(load(archive)[0]["pool"])
    if net.config.model != cfg.model:
        raise ValueError("changed integrated architecture")
    net._config = cfg
    opt = new_optimizer(net)
    path = admit.folder()
    path.mkdir(exist_ok=True)
    migration = {}
    if state == source.state:
        base = CahokiaIII(source.config)
        old = new_optimizer(base)
        restore(source.pin, source.config, source.run, base, old, state["identity"])
        base.eval()
        net.eval()
        migration = migrate(base, old, net, opt, spec.BASE)
        if migration != dict(weights=119, slots=160, new_moments=14):
            raise ArithmeticError("changed migration inventory")
        migration["paths"] = practice.check(net, guard, base)
        if digests(base, old) != state["tensors"]:
            raise ArithmeticError("changed rollback state")
        del base, old
        p = verify_boundary(source.config, source.run, state)
        if not (path / "lineage.json").exists():
            write_json(path / "lineage.json", run)
    else:
        restore(head(path / "checkpoints"), cfg, run, net, opt, state["identity"])
        p = verify_boundary(cfg, run, state)
    check(read_json(path / "lineage.json"), run["identity"])
    stepper = Stepper(net, opt)
    actual = practice.proof(stepper, p)
    tensors = digests(net, opt)
    expected = plan["initialization"]["tensors"] if migration else state["tensors"]
    if actual != state["next"] or tensors != expected:
        raise ArithmeticError("fresh process restoration mismatch")
    proof = sign(
        dict(
            ledger=i,
            decision=plan["identity"],
            checkpoint=state["identity"],
            tensors=tensors,
            proof=actual,
            migration=migration,
            run=run["identity"],
        )
    )
    write_json(managed.home() / "restored" / f"{i}.json", proof)
    guard()
    return (
        stepper,
        p,
        dict(
            restoration=proof["identity"],
            restore_seconds=monotonic() - start,
            migration=migration,
        ),
    )


def apply(practice, stepper, p):
    begin = monotonic()
    w = practice.work(p)
    trace = w.stream == "event" and (
        p.update < admit.QUALIFIED or p.cursor.event_steps % 32 == 0
    )
    if trace:
        before = {
            k: v
            for k, v in tree_flatten(stepper.model.trainable_parameters())
            if k
            in (
                "blend",
                "selector.conv",
                "reader.progress.remaining",
                "writer.weight",
                "reader.output.weight",
                "clock.weight",
                "blocks.5.q.weight",
                "blocks.0.q.weight",
                "embedding",
            )
        }
    cold = (w.stream, w.depth) not in stepper.kernels
    prep = monotonic() - begin
    rec = stepper.step(w, p.fraction(practice.cfg, practice.total), p.update + 1)
    rec.update(cold=cold, preparation_seconds=prep)
    if trace:
        rec["movement"] = movement(stepper.model, before)
    rec["active_seconds"] = monotonic() - begin
    return rec


def blocks(rows, rate):
    return [
        training.block(rows[j : j + 384], rate) for j in range(0, len(rows) - 383, 384)
    ]


def train(plan, i, run, stepper, p, trail, practice, limits, guard):
    path = admit.folder()
    cfg = practice.cfg
    total = practice.total
    material = practice.material
    work = material["work"]
    last = start = monotonic()
    stopped = False
    state = trail.state
    rows = list(trail.rows)
    rates = blocks(rows, material["control_rate"])
    saves = []
    reviews = []
    replayed = 0
    net = stepper.model
    net.train()

    def pause(*_):
        nonlocal stopped
        stopped = True

    def save(chain, reason):
        nonlocal state, last
        if p.update == state["update"]:
            return
        begin = monotonic()
        meta = dict(
            ledger=i,
            decision=plan["identity"],
            parent=state["identity"],
            probe=practice.proof(stepper, p),
            chain=chain,
            reason=reason,
        )
        if p.update == spec.BASE + 1:
            _, state = first_boundary(path, run, stepper, p, **meta)
        else:
            _, state = publish(path / "checkpoints", run, net, stepper.opt, p, **meta)
        last = monotonic()
        saves.append([p.update, last - begin])

    def status(phase, **extra):
        info = sign(
            dict(
                ledger=i,
                decision=plan["identity"],
                run=run["identity"],
                phase=phase,
                applied=p.update,
                durable=state["update"],
                checkpoint=state["identity"],
                elapsed=monotonic() - start,
                reading=limits.last_reading,
                end=plan["end"],
                text=p.cursor.text_steps,
                events=p.cursor.event_steps,
                natural=p.exposure["natural"],
                rates=[b["rate"] for b in rates],
                replayed=replayed,
                **extra,
            )
        )
        write_json(path / "status.json", info, replace=True)
        write_json(managed.home() / "progress" / f"{i}.json", info, replace=True)

    prior_signals = {
        sig: signal.signal(sig, pause)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    }
    try:
        for old in trail.pending:
            guard(50)
            if stopped:
                raise InterruptedError("interrupted during deterministic recovery")
            new = apply(practice, stepper, p)
            recovery.verify_rebuilt(old, new)
            p = recovery.advance(cfg, total, work, p, old)
            replayed += 1
            if p.update == spec.BASE + 1 or p.update == plan["start"]:
                save(old["identity"], "reconstructed")
            if replayed % 8 == 0:
                status("reconstructing")
        if p != trail.progress or state["chain"] != plan["boundary"]["continuity"]:
            raise ValueError("unreconciled recovery")
        journal = Journal(path, i, state["chain"], plan["identity"])
        reason = "matched-endpoint" if plan["end"] == spec.END else "qualified-window"
        paused = False
        try:
            status("restored", memory=guard())
            while p.update < plan["end"]:
                if stopped or limits.left < 75 or time() + 90 >= plan["deadline"]:
                    paused = True
                    reason = "bounded-stop"
                    break
                guard(50)
                health = None
                if p.validation_seconds >= cfg.training.validation_seconds:
                    if limits.left < 150:
                        paused = True
                        reason = "bounded-stop"
                        break
                    status("validating")
                    begin = monotonic()
                    ctx = dict(
                        ledger=i,
                        decision=plan["identity"],
                        update=p.update,
                        chain=journal.digest,
                    )
                    review = evaluate(
                        net,
                        practice.corpus,
                        Review(roots=TIERS["health"]),
                        dict(ctx, run=run["identity"]),
                        guard=guard,
                    )
                    net.train()
                    obj = sign(dict(ctx, review=review))
                    write_json(path / "periodic" / f"{i}-{p.update}.json", obj)
                    reviews.append([p.update, monotonic() - begin])
                    health = obj["identity"]
                    guard(40)
                rec = apply(practice, stepper, p)
                rec["health"] = health
                p = recovery.advance(cfg, total, work, p, rec)
                journal.append(rec)
                rows.append(rec)
                if p.update == plan["start"] + 1:
                    save(journal.sync(), "cover")
                if len(rows) % 384 == 0:
                    rates.append(training.block(rows[-384:], material["control_rate"]))
                    if len(rates) >= 2 and all(b["slow"] for b in rates[-2:]):
                        paused = True
                        reason = "throughput-stop"
                        break
                if monotonic() - last >= cfg.training.save_seconds:
                    save(journal.sync(), "rolling")
                if p.update % 8 == 0 or rec["stream"] == "event":
                    status(
                        "training",
                        memory=guard(),
                        stream=rec["stream"],
                        loss=rec["loss"],
                        gradient=rec["gradient_norm"],
                        multiplier=rec["clip_multiplier"],
                        groups=rec["gradient_groups"],
                    )
            save(journal.sync(), reason)
            if journal.digest != state["chain"]:
                raise ValueError("uncovered journal")
        except LimitExceeded:
            if limits.left > 15:
                save(journal.sync(), "resource-stop")
            status("resource-stop")
            raise
        finally:
            journal.close()
        gradients = Counter()
        for r in rows:
            if r["stream"] == "event":
                gradients.update(r["gradient_groups"])
        if not paused:
            if not all(
                gradients[k] > 0
                for k in (
                    "selector",
                    "blend",
                    "reader",
                    "writer",
                    "bridge",
                    "clock",
                    "shared",
                )
            ):
                raise ArithmeticError("inactive pathway")
            verify_rolls(path, cfg, run, state)
            if p.update == spec.END:
                pin(path, "endpoint", cfg, run, state["identity"])
        status(reason, memory=guard())
        return dict(
            paused=paused,
            reason=reason,
            applied=p.update,
            checkpoint=state["identity"],
            chain=state["chain"],
            replayed=replayed,
            health=reviews,
            saves=saves,
            blocks=rates,
            gradients=dict(gradients),
        )
    finally:
        for sig, handler in prior_signals.items():
            signal.signal(sig, handler)


def perform(
    plan,
    i,
    refs,
    corpus,
    engine,
    run,
    trail,
    material,
    archive,
    limits,
    guard,
    done,
    cfg,
):
    practice = Practice(cfg, corpus, engine, material, run["targets"])
    parent = refs["parent"]
    stepper, p, metadata = restored(
        plan, i, run, trail.state, parent, archive, practice, guard
    )
    if plan["job"] in admit.TRAIN:
        data = train(plan, i, run, stepper, p, trail, practice, limits, guard)
        _, after, _ = admit.load_boundary(cfg, parent, archive, done, through=i)
        if (
            after.pending
            or after.state["identity"] != data["checkpoint"]
            or after.progress.update != data["applied"]
            or after.state["chain"] != data["chain"]
        ):
            raise ValueError("missing durable updates")
        state = after.state
        if not data["paused"] and plan["job"] == "qualify-repair":
            stepper.model.eval()
            data["checks"] = practice.check(stepper.model, guard)
    else:
        from .assessment import assess

        state = trail.state
        stepper.model.eval()
        data = assess(plan, i, run, stepper, refs, practice, trail, guard, done)
    if (
        state["update"] > spec.BASE
        and digests(stepper.model, stepper.opt) != state["tensors"]
    ):
        raise ArithmeticError("model differs from restored or newly published state")
    guard()
    return dict(data, **metadata)
