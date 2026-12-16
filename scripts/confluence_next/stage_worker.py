"""One native elementary trajectory, with a fresh proof before each operation."""

from collections import Counter
from time import monotonic, time
import signal

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.artifacts import check, read_json, sign, write_json
from cahokia.iii.config import fingerprint
from cahokia.iii.evaluation import evaluate
from cahokia.iii.limits import LimitExceeded
from cahokia.iii.manager import Journal
from cahokia.iii.objectives import event_work
from cahokia.iii.protocol import Review, TIERS, gates, verify_scope
from cahokia.iii.provenance import binding
from cahokia.iii.snapshots import digests, head, restore
from cahokia.iii.state import verify_boundary
from cahokia.iii.training import Stepper, new_optimizer, next_work
from scripts.confluence.model import Confluence
from scripts.confluence.review import focused, decision
from scripts.confluence_analysis import audit, managed, standard, training, supplement
from scripts.iii_pair.worker import verify_rolls
from scripts.iii_refine import study
from scripts.iii_select.learn import load
from . import elementary as stage
from . import recovery, stage_material, stage_storage, worker


class Practice(worker.Practice):
    def __init__(self, source, corpus, exclusions, schedule):
        super().__init__(
            source.config, corpus, DecimalEngine(), exclusions, source.run["targets"]
        )
        self.schedule = schedule

    def work(self, p):
        if p.cursor.stage == 0 and p.update == stage.BASE:
            return super().work(p)
        stream, index, _ = p.cursor.next(self.cfg)
        offset = p.update - stage.BASE
        if (
            p.cursor.stage != 1
            or not 0 <= offset <= stage.STEPS
            or offset != p.cursor.local
        ):
            raise ValueError("wrong elementary position")
        if stream == "event":
            batch, _ = stage_material.accepted(
                self.cfg,
                self.corpus.tokenizer,
                self.engine,
                index,
                self.blocked,
                self.forbidden,
            )
            if fingerprint(dict(batch.exposure())) != self.schedule["events"][index]:
                raise ValueError("changed accepted exposure")
            w = event_work(batch, self.cfg.training.event_microbatch)
        else:
            w = next_work(self.cfg, self.corpus, self.engine, p)
        expected = (
            self.schedule["work"][offset]
            if offset < stage.STEPS
            else self.schedule["next"]
        )
        if w.identity != expected:
            raise ValueError("unsealed elementary work")
        return w


def restored(
    plan, i, source, state, archive, initial, practice, guard, *, transition=None
):
    cfg, run = source.config, source.run
    original = state["identity"] == source.state["identity"]
    path = source.pin if original else head(stage.folder() / "checkpoints")
    net = Confluence(load(archive)[0]["pool"])
    if net.config.model != cfg.model:
        raise ValueError("different integrated model")
    net._config = cfg
    opt = new_optimizer(net)
    actual = restore(path, cfg, run, net, opt, state["identity"])
    if actual != state or state["identity"] != plan["boundary"]["checkpoint"]:
        raise ValueError("unexpected restore source")
    p = verify_boundary(cfg, run, state)
    stepper = Stepper(net, opt)
    old = practice.proof(stepper, p)
    if old != state["next"] or old != plan["boundary"]["next"]:
        raise ArithmeticError("next-work replay mismatch")
    advanced = practice.proof(stepper, initial) if original else None
    if original:
        if transition is not None and advanced != transition:
            raise ArithmeticError("changed elementary transition probe")
        p = initial
    tensors = digests(net, opt)
    if tensors != state["tensors"] or tensors != plan["boundary"]["tensors"]:
        raise ArithmeticError("changed tensors")
    result = sign(
        dict(
            ledger=i,
            decision=plan["identity"],
            run=run["identity"],
            checkpoint=state["identity"],
            proof=old,
            tensors=tensors,
            advanced=advanced,
        )
    )
    write_json(managed.home() / "restored" / f"{i}.json", result)
    guard()
    return stepper, p, result


def promote(plan, i, source, exclusions, corpus, archive, initial, guard):
    material = stage_material.describe(
        source.config,
        corpus,
        DecimalEngine(),
        initial,
        source.run["targets"],
        exclusions,
        stage.STEPS,
        guard,
    )
    practice = Practice(source, corpus, exclusions, material)
    stepper, p, proof = restored(
        plan, i, source, source.state, archive, initial, practice, guard
    )
    if (
        not proof["advanced"]
        or p != initial
        or digests(stepper.model, stepper.opt) != source.state["tensors"]
    ):
        raise ValueError("promotion changed model or optimizer")
    return dict(
        cursor=vars(p.cursor),
        material=material,
        advanced=proof["advanced"],
        restoration=proof["identity"],
    )


def train(plan, i, source, practice, stepper, p, trail, guard, limits):
    path = stage.folder()
    path.mkdir(exist_ok=True)
    if not (path / "lineage.json").exists():
        write_json(path / "lineage.json", source.run)
    check(read_json(path / "lineage.json"), source.run["identity"])
    cfg, run = source.config, source.run
    net = stepper.model
    net.train()
    rows = list(trail.rows)
    state = trail.state
    first = last = monotonic()
    replayed = 0
    control = plan["acceptance"]["control_rate"]
    blocks = stage.blocks(rows, control)
    stopped = False
    saves = []
    reviews = []
    ticket = dict(ledger=i, decision=plan["identity"])
    progress_path = managed.home() / "progress" / f"{i}.json"

    def pause(*_):
        nonlocal stopped
        stopped = True

    def status(phase, **fields):
        report = sign(
            dict(
                **ticket,
                run=run["identity"],
                phase=phase,
                applied=p.update,
                durable=state["update"],
                checkpoint=state["identity"],
                end=plan["end"],
                replayed=replayed,
                elapsed=monotonic() - first,
                rates=[x["rate"] for x in blocks],
                reading=limits.last_reading,
                text=p.cursor.text_steps,
                events=p.cursor.event_steps,
                natural=p.exposure["natural"],
                cursor=vars(p.cursor),
                **fields,
            )
        )
        write_json(progress_path, report, replace=True)
        write_json(path / "status.json", report, replace=True)

    def save(chain, reason):
        nonlocal last, state
        if state["update"] == p.update:
            return
        start = monotonic()
        status("saving")
        state = stage_storage.publish(
            path,
            source,
            stepper,
            p,
            state,
            plan["storage"],
            **ticket,
            probe=practice.proof(stepper, p),
            chain=chain,
            reason=reason,
        )
        last = monotonic()
        saves.append([p.update, last - start])

    def apply_next(pos, row):
        return recovery.advance(
            cfg, practice.total, practice.schedule["work"], pos, row, base=stage.BASE
        )

    def validation(chain):
        start = monotonic()
        status("validating")
        ctx = dict(**ticket, update=p.update, chain=chain)
        panel = Review(roots=TIERS["health"])
        record = evaluate(
            net, practice.corpus, panel, dict(ctx, run=run["identity"]), guard=guard
        )
        net.train()
        health = sign(dict(ctx, review=record))
        write_json(path / "periodic" / f"{i}-{p.update}.json", health)
        reviews.append([p.update, monotonic() - start])
        guard(40)
        return health["identity"]

    signals = {
        n: signal.signal(n, pause)
        for n in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    }
    try:
        for old in trail.pending:
            guard(60)
            if stopped:
                raise InterruptedError("stopped during elementary recovery")
            rec = worker.apply(practice, stepper, p)
            recovery.verify_rebuilt(old, rec)
            p = apply_next(p, old)
            replayed += 1
            if p.update in (stage.BASE + 1, plan["start"]):
                save(old["identity"], "reconstructed")
            if replayed % 8 == 0:
                status("reconstructing")
        if p != trail.progress or state["chain"] != plan["boundary"]["continuity"]:
            raise ValueError("incomplete deterministic recovery")
        journal = Journal(path, i, state["chain"], plan["identity"])
        reason = "elementary-limit"
        try:
            status("restored", memory=guard())
            while p.update < plan["end"]:
                due = p.validation_seconds >= cfg.training.validation_seconds
                if (
                    stopped
                    or limits.left < (150 if due else 75)
                    or time() + 90 >= plan["deadline"]
                ):
                    reason = "operator-pause" if stopped else "bounded-stop"
                    break
                guard(50)
                health = validation(journal.digest) if due else None
                rec = worker.apply(practice, stepper, p)
                rec["health"] = health
                p = apply_next(p, rec)
                journal.append(rec)
                rows.append(rec)
                if p.update == plan["start"] + 1:
                    save(journal.sync(), "cover")
                if len(rows) % stage.BLOCK == 0:
                    blocks.append(stage.block(rows[-stage.BLOCK :], control))
                    if stage.too_slow(blocks):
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
                raise ValueError("uncovered applications")
        except LimitExceeded:
            if limits.left > 15:
                save(journal.sync(), "resource-stop")
            status("resource-stop")
            raise
        finally:
            journal.close()
        if state["update"] >= stage.BASE + 2:
            verify_rolls(path, cfg, run, state)
        gradients = Counter()
        for r in rows:
            if r["stream"] == "event":
                gradients.update(r["gradient_groups"])
        if blocks and not all(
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
            raise ArithmeticError("inactive integrated pathway")
        status(reason, memory=guard())
        return dict(
            paused=p.update != plan["end"],
            reason=reason,
            applied=p.update,
            checkpoint=state["identity"],
            chain=state["chain"],
            replayed=replayed,
            saves=saves,
            health=reviews,
            blocks=blocks,
            gradients=dict(gradients),
        )
    finally:
        for n, prior in signals.items():
            signal.signal(n, prior)


def assess(plan, i, source, practice, stepper, initial, trail, refs, guard):
    start = monotonic()
    state = trail.state
    path = stage.folder()
    run, cfg = source.run, source.config
    ledger = dict(ledger=i, decision=plan["identity"])
    net = stepper.model
    net.eval()
    costs = {}

    def status(name=None, **info):
        guard()
        elapsed = monotonic() - start
        if name:
            costs[name] = elapsed
        write_json(
            managed.home() / "progress" / f"{i}.json",
            sign(
                dict(
                    **ledger,
                    checkpoint=state["identity"],
                    completed=costs,
                    elapsed=elapsed,
                    **info,
                )
            ),
            replace=True,
        )

    verify_rolls(path, cfg, run, state)
    stage_storage.pin(path, source, state["identity"], plan["storage"])
    status("pinned")
    data = stage_material.describe(
        cfg,
        practice.corpus,
        practice.engine,
        initial,
        practice.total,
        practice.material,
        len(trail.rows),
        guard,
        applied=trail.rows,
    )
    ids = data.pop("work")
    events = data.pop("events")
    p = trail.progress
    exposure = Counter(initial.exposure)
    exposure.update(data["exposure"])
    if (
        state["chain"] != trail.rows[-1]["identity"]
        or ids != practice.schedule["work"][: len(ids)]
        or events != practice.schedule["events"][: len(events)]
        or data["next"] != state["next"]["work"]
        or data["cursor"] != vars(p.cursor)
        or dict(exposure) != p.exposure
        or data["remaining_period"] != p.period_exposure
        or p.cursor.in_band(cfg, practice.total)
    ):
        raise ValueError("inconsistent elementary exposure")
    data.update(
        work_digest=fingerprint(ids), event_digest=fingerprint(events), applied=len(ids)
    )
    status("material")
    record = evaluate(
        net,
        practice.corpus,
        Review(),
        dict(binding(run, state), **ledger),
        guard=guard,
        progress=lambda n, total: status(roots=n) if n % 64 == 0 else None,
    )
    verify_scope(record, plan["review"])
    destination = path / "reviews" / (record["identity"] + ".json")
    write_json(destination, record)
    record = check(read_json(destination), record["identity"])
    status("standard")
    companion = focused(net, practice.corpus.tokenizer, practice.engine, guard)
    audit.validate_focus(companion, study.prior())
    item = sign(dict(**ledger, focus=companion, review=record["identity"]))
    target = path / "focused" / f"{i}.json"
    write_json(target, item)
    companion = check(read_json(target), item["identity"])["focus"]
    status("focused")
    base, control = refs["parent"].review, refs["control"].review
    retention = decision(record, companion, base, control)
    result = audit.verify_decision(record, companion, retention, base, control)
    longitudinal = gates(record, 1, source.review)
    status("decision")
    paired = {}
    for name, other in dict(refs, corrected=source).items():
        paired[name] = standard.paired(other.review, record)
        guard()
    previous = managed.evidence(plan["acceptance"]["review_ledger"])["data"]["focus"]
    focus_delta = supplement.focus_pairs(previous, companion)
    status("paired")
    if (
        digests(net, stepper.opt) != state["tensors"]
        or practice.proof(stepper, p) != state["next"]
    ):
        raise ArithmeticError("evaluation changed elementary state")
    return dict(
        verified=state["identity"],
        chain=state["chain"],
        exposure=data,
        review=record["identity"],
        standard=result,
        longitudinal=longitudinal,
        in_band=p.cursor.in_band(cfg, practice.total),
        focus=companion,
        focus_delta=focus_delta,
        focused_receipt=item["identity"],
        foundation_retention=retention,
        paired=paired,
        gradients=training.gradients(trail.rows),
        costs=costs,
    )


def perform(
    plan,
    i,
    source,
    material,
    corpus,
    archive,
    initial,
    promotion,
    trail,
    refs,
    guard,
    limits,
):
    practice = Practice(source, corpus, material, promotion["material"])
    stepper, p, proof = restored(
        plan,
        i,
        source,
        trail.state,
        archive,
        initial,
        practice,
        guard,
        transition=promotion["advanced"],
    )
    if plan["job"] == "train-elementary":
        data = train(plan, i, source, practice, stepper, p, trail, guard, limits)
    elif plan["job"] == "review-elementary":
        data = assess(plan, i, source, practice, stepper, initial, trail, refs, guard)
    else:
        raise ValueError("unregistered elementary operation")
    return dict(data, restoration=proof["identity"])
