"""Integrated source-bound migration, training and proof of continuation."""

from collections import Counter
from dataclasses import replace
from time import time, monotonic
import signal
import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten
from cahokia.iii.admission import run_path
from cahokia.iii.artifacts import sign, write_json, read_json, check
from cahokia.iii.checks import check_forward
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.device import activate
from cahokia.iii.evaluation import evaluate
from cahokia.iii.inference import intervention
from cahokia.iii.limits import LimitExceeded
from cahokia.iii.manager import Journal, receipts
from cahokia.iii.model import CahokiaIII
from cahokia.iii.objectives import event_work
from cahokia.iii.protocol import Review, TIERS
from cahokia.iii.provenance import binding
from cahokia.iii.snapshots import restore, head, digests, publish, pin
from cahokia.iii.state import verify_boundary
from cahokia.iii.training import Stepper, new_optimizer, next_work, finite_state, validate_optimizer
from scripts.iii_pair.worker import first_boundary, verify_rolls
from scripts.iii_select.learn import load
from . import spec, practice
from .model import Confluence
from .release import branch, home, evidence, ticket


def migrate(base, old, model, opt, update):
    """Copy every matching leaf including the current rates and all three clocks."""
    original = dict(tree_flatten(base.trainable_parameters()))
    slots = dict(tree_flatten(old.state))
    model.load_weights(list(original.items()), strict=False)
    values = dict(tree_flatten(opt.state))
    if not slots.keys() <= values.keys():
        raise ValueError("optimizer layout")
    values.update(slots)
    opt.state = tree_unflatten(list(values.items()))
    opt.init(model.trainable_parameters())
    mx.eval(model.state, opt.state)
    validate_optimizer(model.config, opt, update)
    for a, b in [
        (original, dict(tree_flatten(model.trainable_parameters()))),
        (slots, dict(tree_flatten(opt.state))),
    ]:
        if not mx.all(mx.stack([mx.array_equal(v, b[k]) for k, v in a.items()])).item():
            raise ValueError("copied tensor changed")
    added = [v for k, v in tree_flatten(opt.state) if k not in slots]
    if (
        len(added) != 14
        or any(mx.any(v != 0).item() for v in added)
        or not finite_state(model, opt).item()
    ):
        raise ArithmeticError("wrong new moments")
    return dict(weights=len(original), slots=len(slots), new_moments=len(added))


def check_paths(model, batch, tok, engine, guard, other=None):
    guard()
    event = next(ex for ex in batch.examples if ex.event.family == "action" and ex.event.required)
    args = dict(
        positions=mx.array([event.position]),
        clock=mx.array([event.event.clock.features()]),
        returns=mx.array([event.payload]),
    )
    ids = mx.array([event.x])
    whole = model.forward(ids, 2, **args)
    if other is not None:
        old = other.forward(ids, 2, **args)
        if not all(mx.array_equal(x, y).item() for x, y in zip(whole, old, strict=True)):
            raise ArithmeticError("migration changed event")
    at = event.position
    cache = model.new_cache(2, ids.shape[1])
    model.forward(ids[:, :at], 2, cache=cache, clock=args["clock"])
    marker = model.forward(
        ids[:, at : at + 1], 2, cache=cache, positions=mx.array([0]), returns=args["returns"]
    )
    dif = mx.max(mx.abs(whole.writer - marker.writer)).item()
    if dif > 0.25:
        raise ArithmeticError("cached writer mismatch")
    changed = model.forward(mx.where(mx.arange(ids.shape[1]) > at, 0, ids), 2, **args)
    if not mx.array_equal(whole.writer, changed.writer).item():
        raise ArithmeticError("future leakage")
    for mode in ("autonomous", "marker", "verified"):
        res = intervention(model, tok, engine, event.event, mode, guard=guard)
        if other is not None:
            before = intervention(other, tok, engine, event.event, mode, guard=guard)
            if replace(before, seconds=0) != replace(res, seconds=0):
                raise ArithmeticError("changed migration dispatch")
    return dict(writer=dif, depths=check_forward(model, mx.bfloat16, 0.25))


def build_work(stepper, corpus, engine, p, blocked):
    cfg = stepper.model.config
    stream, i, _ = p.cursor.next(cfg)
    if stream == "event" and p.cursor.stage == 0:
        return event_work(
            practice.examples(cfg, corpus.tokenizer, engine, i, blocked),
            cfg.training.event_microbatch,
        )
    return next_work(cfg, corpus, engine, p)


def proof(stepper, corpus, engine, p, total, blocked):
    cfg = stepper.model.config
    schedule = p.scheduled(cfg, total)
    if schedule is None:
        return None
    work = build_work(stepper, corpus, engine, p, blocked)
    return dict(
        work=work.identity,
        schedule=list(schedule),
        fraction=p.fraction(cfg, total),
        loss=stepper.evaluate(work),
    )


def replay(prod, parent, run, state, manifest):
    p = verify_boundary(Config.load(), prod, parent)
    chain = parent["chain"]
    cfg = spec.config()
    for path in sorted((branch() / "steps").glob("*.jsonl"), key=lambda x: int(x.stem)):
        plan = ticket(int(path.stem))
        if plan["run"] != run["identity"] or p.update != plan["start"]:
            raise ValueError("misbound release journal")
        for r in receipts(path):
            if (
                r["previous"] != chain
                or r["decision"] != plan["identity"]
                or r["ledger"] != int(path.stem)
                or r["update"] > plan["end"]
            ):
                raise ValueError("journal continuity")
            if r["update"] <= spec.END and r["work"] != manifest["work"][p.update - spec.BASE]:
                raise ValueError("changed applied work")
            p = p.applied(cfg, run["targets"], r)
            chain = r["identity"]
    actual = verify_boundary(cfg, run, state)
    if (
        replace(p, validation_seconds=actual.validation_seconds) != actual
        or state["chain"] != chain
    ):
        raise ValueError("uncovered or missing work")
    return actual


def movement(model, before):
    new = dict(tree_flatten(model.trainable_parameters()))
    return {
        k: [mx.linalg.norm(new[k] - old).item(), mx.linalg.norm(old).item()]
        for k, old in before.items()
    }


def train(plan, i, run, state, stepper, corpus, engine, p, material, blocked, limits, guard):
    cfg = spec.config()
    folder = branch()
    total = run["targets"]
    step = stepper.step
    journal = Journal(folder, i, state["chain"], plan["identity"])
    last = monotonic()
    stop = False

    def pause(*_):
        nonlocal stop
        stop = True

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, pause)
    saves = []

    def save(reason):
        nonlocal state, last
        if p.update == state["update"]:
            return
        begin = monotonic()
        next0 = proof(stepper, corpus, engine, p, total, blocked)
        meta = dict(
            ledger=i,
            decision=plan["identity"],
            parent=state["identity"],
            probe=next0,
            chain=journal.sync(),
            reason=reason,
        )
        if p.update == spec.BASE + 1:
            _, state = first_boundary(folder, run, stepper, p, **meta)
        else:
            _, state = publish(folder / "checkpoints", run, stepper.model, stepper.opt, p, **meta)
        last = monotonic()
        saves.append([p.update, last - begin])

    def status(phase, **extra):
        write_json(
            home() / "status.json",
            sign(
                dict(
                    phase=phase,
                    ledger=i,
                    decision=plan["identity"],
                    applied=p.update,
                    durable=state["update"],
                    end=plan["end"],
                    reading=limits.last_reading,
                    **extra,
                )
            ),
            replace=True,
        )

    block = 0.0
    rates = []
    start = monotonic()
    health = []
    gradients = Counter()
    try:
        while p.update < plan["end"]:
            if stop or limits.left < 50 or time() + 60 >= plan["deadline"]:
                save("bounded-stop")
                status("paused")
                return dict(
                    paused=True, checkpoint=state["identity"], applied=p.update, saves=saves
                )
            guard(35)
            begin = monotonic()
            work = build_work(stepper, corpus, engine, p, blocked)
            if p.update < spec.END and work.identity != material["work"][p.update - spec.BASE]:
                raise ValueError("unmatched batch")
            trace = work.stream == "event" and (
                p.update < spec.BASE + 64 or p.cursor.event_steps % 32 == 0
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
                    )
                }
            prep = monotonic() - begin
            first = (work.stream, work.depth) not in stepper.kernels
            rec = step(work, p.fraction(cfg, total), p.update + 1)
            rec.update(preparation_seconds=prep, cold=first)
            if trace:
                rec["movement"] = movement(stepper.model, before)
            if work.stream == "event":
                gradients.update(rec["gradient_groups"])
            p = p.applied(cfg, total, rec)
            p = replace(p, validation_seconds=p.validation_seconds + monotonic() - begin)
            journal.append(rec)
            block += rec["synchronized_seconds"]
            if p.update == plan["start"] + 1:
                save("cover")
            if p.validation_seconds >= cfg.training.validation_seconds:
                status("validating")
                t = monotonic()
                review = evaluate(
                    stepper.model,
                    corpus,
                    Review(roots=TIERS["health"]),
                    dict(run=run["identity"], update=p.update, ledger=i, chain=journal.digest),
                    guard=guard,
                )
                write_json(
                    folder / "periodic" / f"{i}-{p.update}.json",
                    sign(dict(review=review, update=p.update, ledger=i)),
                )
                health.append([p.update, monotonic() - t])
                p = replace(p, validation_seconds=0.0)
            if monotonic() - last >= cfg.training.save_seconds:
                save("rolling")
            if (p.update - plan["start"]) % 384 == 0:
                rates.append(352 * 4096 / block)
                block = 0.0
                if len(rates) >= 2 and max(rates[-2:]) <= 0.90 * material["control_rate"]:
                    save("throughput-stop")
                    status("throughput-stop", rates=rates)
                    return dict(
                        paused=True,
                        checkpoint=state["identity"],
                        applied=p.update,
                        saves=saves,
                        rates=rates,
                    )
            if p.update % 8 == 0 or work.stream == "event":
                status(
                    "training",
                    loss=rec["loss"],
                    stream=work.stream,
                    elapsed=monotonic() - start,
                    rates=rates,
                    memory=guard(),
                )
        save("qualified-window" if plan["job"] == "qualify" else "matched-endpoint")
        verify_rolls(folder, cfg, run, state)
        if not all(
            gradients[k] > 0
            for k in ("selector", "blend", "reader", "writer", "bridge", "clock", "shared")
        ):
            raise ArithmeticError("inactive integrated pathway")
        if p.update == spec.END:
            pin(folder, "endpoint", cfg, run, state["identity"])
        status("preserved", memory=guard())
        return dict(
            paused=False,
            checkpoint=state["identity"],
            applied=p.update,
            gradients=dict(gradients),
            saves=saves,
            health=health,
            rates=rates,
        )
    except LimitExceeded:
        if limits.left > 15:
            save("resource-stop")
        status("resource-stop")
        raise
    finally:
        journal.close()


def perform(plan, i, corpus, engine, prod, parent, run, state, archive, limits, guard):
    device = activate()
    guard()
    t = monotonic()
    material = evidence("seal")
    blocked = set(map(tuple, material["blocked"]))
    cfg = spec.config()
    net = Confluence(load(archive)[0]["pool"])
    opt = new_optimizer(net)
    path = branch()
    path.mkdir(exist_ok=True)
    migration = {}
    if state == parent:
        base = CahokiaIII(Config.load())
        old = new_optimizer(base)
        source = run_path() / "pins" / "foundation-band"
        restore(source, base.config, prod, base, old, parent["identity"])
        base.eval()
        net.eval()
        migration = migrate(base, old, net, opt, spec.BASE)
        guard()
        sample = practice.examples(cfg, corpus.tokenizer, engine, 2096, blocked)
        migration["paths"] = check_paths(net, sample, corpus.tokenizer, engine, guard, base)
        if digests(base, old) != parent["tensors"]:
            raise ValueError("changed parent")
        del base, old
        p = verify_boundary(Config.load(), prod, parent)
        if not (path / "lineage.json").exists():
            write_json(path / "lineage.json", run)
        check(read_json(path / "lineage.json"), run["identity"])
    else:
        restore(head(path / "checkpoints"), cfg, run, net, opt, state["identity"])
        verify_rolls(path, cfg, run, state)
        p = replay(prod, parent, run, state, material)
    stepper = Stepper(net, opt)
    if proof(stepper, corpus, engine, p, run["targets"], blocked) != state["next"]:
        raise ArithmeticError("fresh process next-work mismatch")
    seconds = monotonic() - t
    write_json(
        home() / "restored" / f"{i}.json",
        sign(
            dict(
                decision=plan["identity"],
                checkpoint=state["identity"],
                proof=state["next"],
                tensors=digests(net, opt),
                migration=migration,
            )
        ),
    )
    guard()
    if plan["job"] in ("qualify", "train", "resume"):
        net.train()
        d = train(plan, i, run, state, stepper, corpus, engine, p, material, blocked, limits, guard)
        if not d["paused"]:
            from .release import roll

            current = roll(run)
            replay(prod, parent, run, current, material)
            if plan["job"] == "qualify":
                net.eval()
                d["checks"] = check_paths(
                    net,
                    practice.examples(cfg, corpus.tokenizer, engine, 2096, blocked),
                    corpus.tokenizer,
                    engine,
                    guard,
                )
    else:
        net.eval()
        if plan["job"] == "review":
            from .review import assess

            d = assess(net, corpus, engine, run, state, plan, i, guard)
        else:
            d = dict(verified=state["identity"])
        if digests(net, opt) != state["tensors"]:
            raise ValueError("evaluation changed model")
    return dict(d, device=device, restore_seconds=seconds, migration=migration, memory=guard())
