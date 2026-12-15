"""Production compiled step and checkpoint machinery, confined to one matched arm."""

from dataclasses import replace
from time import monotonic
import signal

from cahokia.iii.artifacts import check, read_json, sign, space, write_json
from cahokia.iii.device import check_memory
from cahokia.iii.manager import Journal
from cahokia.iii.limits import LimitExceeded
from cahokia.iii.protocol import Review, TIERS
from cahokia.iii.snapshots import GENERATION, digests, head, inspect, pin, publish
from cahokia.iii.state import boundary
from scripts.iii_foundation.curriculum import matched_batches

from .exposure import ARMS, BASE, END, verify_step


def work_for(stepper, data, engine, progress, arm, policy=None):
    from cahokia.iii.training import next_work
    from cahokia.iii.objectives import event_work

    cfg = stepper.model.config
    stream, index, _ = progress.cursor.next(cfg)
    if arm in ("routing", "triple") and stream == "event" and progress.update < END:
        from cahokia.iii.batch import event_batch
        if arm == "triple":
            from scripts.iii_route.three import apply
        else:
            from scripts.iii_route.practice import apply

        if not policy:
            raise ValueError("missing routing policy")
        batch = event_batch(cfg, data.tokenizer, engine, 0, index)
        batch = apply(cfg, data.tokenizer, engine, batch, policy.get(str(index), []))
        return event_work(batch, cfg.training.event_microbatch)
    if arm == "paired" and stream == "event" and progress.update < END:
        batch = matched_batches(cfg, data.tokenizer, engine, index)[1]
        return event_work(batch, cfg.training.event_microbatch)
    return next_work(cfg, data, engine, progress)


def next_probe(stepper, data, engine, progress, arm, total, policy=None):
    cfg = stepper.model.config
    work = work_for(stepper, data, engine, progress, arm, policy)
    return dict(
        work=work.identity,
        schedule=list(progress.scheduled(cfg, total)),
        fraction=progress.fraction(cfg, total),
        loss=stepper.evaluate(work),
    )


def first_boundary(home, run, stepper, progress, **kwargs):
    """Only the first applied step has an external parent, in a different lineage."""
    from cahokia.training.checkpoint import save_checkpoint
    from cahokia.iii.training import finite_state, validate_optimizer

    model, opt = stepper.model, stepper.opt
    cfg = model.config
    if (
        progress.update != BASE + 1
        or kwargs["parent"] != run["experiment"]["parent"]
        or head(home / "checkpoints") is not None
        or not finite_state(model, opt).item()
    ):
        raise ValueError("bad fork boundary")
    space()
    begin = monotonic()
    state = boundary(
        cfg,
        run,
        progress,
        digests=digests(model, opt),
        rates=validate_optimizer(cfg, opt, progress.update),
        **kwargs,
    )
    path = save_checkpoint(home / "checkpoints", model, opt, state)
    if path != head(home / "checkpoints"):
        raise ArithmeticError("first publication missing")
    inspect(path, cfg, run, expected=state["identity"])
    write_json(
        home / "publications" / (path.name + ".json"),
        sign(
            dict(
                generation=path.name,
                parent=state["parent"],
                state=state["identity"],
                chain=state["chain"],
                ledger=state["ledger"],
                seconds=monotonic() - begin,
            )
        ),
    )
    return path, state


def verify_rolls(home, cfg, run, state):
    rolls = home / "checkpoints"
    generations = sorted(p for p in rolls.iterdir() if GENERATION.fullmatch(p.name))
    if len(generations) != 2 or head(rolls) != generations[-1]:
        raise ValueError("expected two published recovery rolls")
    inspect(generations[-1], cfg, run, expected=state["identity"])
    inspect(generations[0], cfg, run, expected=state["parent"])


def train(home, plan, row, run, progress, state, stepper, data, engine, exposure, limits):
    from cahokia.iii.evaluation import evaluate

    arm = plan["job"]
    policy = exposure.get("policy")
    if arm in ("routing", "triple"):
        if not policy or run["experiment"]["arm"] != arm or plan["exposure"] != exposure["identity"]:
            raise ValueError("unbound routing data")
    if arm not in (*ARMS, "routing", "triple") or plan["updates"] + progress.update != END:
        raise ValueError("invalid training authority")
    cfg = stepper.model.config
    total = run["targets"]
    if (home / "lineage.json").exists():
        check(read_json(home / "lineage.json"), run["identity"])
    else:
        write_json(home / "lineage.json", run)
    stop = False
    block_seconds = 0.0
    previous_rate = None

    def pause(*_):
        nonlocal stop
        stop = True

    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, pause)
    journal = Journal(home, row, state["chain"], plan["identity"])
    last_save = monotonic()
    worst = 0.0

    def save(reason):
        nonlocal state, last_save, worst
        if state["update"] == progress.update:
            return
        start = monotonic()
        proof = next_probe(stepper, data, engine, progress, arm, total, policy)
        meta = dict(
            parent=state["identity"],
            decision=plan["identity"],
            ledger=row,
            probe=proof,
            reason=reason,
            chain=journal.sync(),
        )
        if progress.update == BASE + 1:
            _, state = first_boundary(home, run, stepper, progress, **meta)
        else:
            _, state = publish(
                home / "checkpoints", run, stepper.model, stepper.opt, progress, **meta
            )
        last_save = monotonic()
        worst = max(worst, last_save - start)

    def guard():
        return check_memory(limits, max(25, 2 * worst + 10))

    def status(phase, **details):
        write_json(
            home / "status.json",
            sign(
                dict(
                    ledger=row,
                    decision=plan["identity"],
                    phase=phase,
                    applied=progress.update,
                    durable=state["update"],
                    remaining=END - progress.update,
                    resources=limits.last_reading,
                    **details,
                )
            ),
            replace=True,
        )

    try:
        while progress.update < END:
            if stop or limits.left <= max(35, 2 * worst + 15):
                save("managed-stop")
                status("paused")
                raise RuntimeError("arm paused, new decision required")
            guard()
            begin = monotonic()
            work = work_for(stepper, data, engine, progress, arm, policy)
            fraction = progress.fraction(cfg, total)
            update = progress.update + 1
            verify_step(
                arm,
                exposure["order"],
                dict(
                    update=update,
                    stream=work.stream,
                    depth=work.depth,
                    lr_fraction=fraction,
                    work=work.identity,
                    exposure=work.counts,
                ),
            )
            prep = monotonic() - begin
            record = stepper.step(work, fraction, update)
            record["preparation_seconds"] = prep
            elapsed = monotonic() - begin
            progress = progress.applied(cfg, total, record)
            progress = replace(
                progress, validation_seconds=progress.validation_seconds + elapsed
            )
            journal.append(record)
            memory = guard()
            if update == plan["start"] + 1:
                save("cover")
                if arm in ("routing", "triple") and state["tensors"] != plan["first_tensors"]:
                    status("paused", reason="first tensor mismatch")
                    raise ValueError("different first application from control")
            if arm in ("routing", "triple"):
                block_seconds += record["synchronized_seconds"]
                if (update - BASE) % 384 == 0:
                    # Two complete exposure periods per block. Avoid single-step noise.
                    rate = 352 * cfg.training.text_targets / block_seconds
                    block_seconds = 0.0
                    ratio = rate / plan["control_rate"]
                    write_json(home / "rates" / f"{update}.json", sign(dict(
                        update=update, ratio=ratio, rate=rate, ledger=row,
                        previous=previous_rate, investigate=ratio <= 0.95,
                    )))
                    if previous_rate is not None and max(previous_rate, ratio) <= 0.90:
                        save("throughput-stop")
                        status("paused", ratio=ratio)
                        raise RuntimeError("sustained throughput regression")
                    previous_rate = ratio
            if progress.validation_seconds >= cfg.training.validation_seconds:
                status("validating", memory=memory)
                started = monotonic()
                measured = evaluate(
                    stepper.model,
                    data,
                    Review(roots=TIERS["health"]),
                    dict(run=run["identity"], update=update, ledger=row, chain=journal.digest),
                    guard=guard,
                )
                write_json(
                    home / "periodic" / f"{row}-{update}.json",
                    sign(
                        dict(
                            update=update,
                            ledger=row,
                            stage=0,
                            review=measured,
                            seconds=monotonic() - started,
                        )
                    ),
                )
                progress = replace(progress, validation_seconds=0.0)
            if monotonic() - last_save >= cfg.training.save_seconds:
                save("rolling")
            status("training", memory=memory, stream=work.stream, loss=record["loss"])
        save("matched-endpoint")
        guard()
        verify_rolls(home, cfg, run, state)
        pin(home, "endpoint", cfg, run, state["identity"])
        status("preserved", memory=guard())
        return state
    except LimitExceeded as exc:
        if limits.left > max(5, worst + 2):
            save("resource-stop")
        status("limited", reason=str(exc))
        raise
    finally:
        journal.close()
