"""Elementary continuation on the prepared schedule. No stage change or new initialization."""

from dataclasses import replace
import signal
from time import monotonic, time

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.artifacts import sign, write_json, read_json, check
from cahokia.iii.config import fingerprint
from cahokia.iii.manager import Journal
from cahokia.iii.objectives import event_work
from cahokia.iii.protocol import Review, TIERS, verify_scope
from cahokia.iii.provenance import binding
from cahokia.iii.snapshots import digests, head, inspect, restore
from cahokia.iii.state import verify_boundary
from cahokia.iii.training import Stepper, new_optimizer, next_work

from scripts.confluence_next import elementary, recovery, worker as native
from scripts.iii_pair.worker import verify_rolls
from . import assessment, book, curriculum, extended_storage as disk
from .material import END as START


def prepared_event(cfg, tok, engine, index, depth, blocked, forbidden, prepared):
    """Use the cumulative stage index, including the five batches of the open period."""
    start = prepared["summary"]["start"]
    j = index - (start["event_steps"] - start["start_event"])
    if not 0 <= j < len(prepared["events"]):
        raise ValueError("event outside prepared interval")
    batch = curriculum.examples(cfg, tok, engine, index, blocked, forbidden)
    if depth != batch.depth or fingerprint(dict(batch.exposure())) != prepared["events"][j]:
        raise ValueError("unmatched event supervision")
    return event_work(batch, cfg.training.event_microbatch)


class Practice(native.Practice):
    def __init__(self, x, corpus):
        super().__init__(
            x.parent.config,
            corpus,
            DecimalEngine(),
            x.matched.seal["data"]["reserved"],
            x.parent.run["targets"],
        )
        self.prepared = x.prepared
        self.summary = self.prepared["summary"]

    def work(self, p):
        i = p.update - START
        if p.cursor.stage != 1 or not 0 <= i <= self.summary["steps"]:
            raise ValueError("outside prepared stage")
        stream, index, depth = p.cursor.next(self.cfg)
        if stream == "event":
            work = prepared_event(
                self.cfg,
                self.corpus.tokenizer,
                self.engine,
                index,
                depth,
                self.blocked,
                self.forbidden,
                self.prepared,
            )
        else:
            work = next_work(self.cfg, self.corpus, self.engine, p)
        # At the endpoint read the next text batch for the saved proof only.
        if i == self.summary["steps"]:
            if stream != "text" or vars(p.cursor) != self.summary["end"]:
                raise ValueError("different next untrained batch")
        elif work.identity != self.prepared["work"][i]:
            raise ValueError("different work from prepared slice")
        return work


def restore_head(plan, i, x, b, practice, guard):
    from scripts.confluence.model import Confluence
    from scripts.iii_select.learn import load

    cfg = practice.cfg
    state = x.trail.state
    path = x.parent.pin if state["update"] == START else head(x.folder / "checkpoints")
    net = Confluence(load(b.selector)[0]["pool"])
    if net.config.model != cfg.model:
        raise ValueError("unmatched model")
    net._config = cfg
    opt = new_optimizer(net)
    bound = plan["boundary"]
    if restore(path, cfg, x.parent.run, net, opt, bound["checkpoint"]) != state:
        raise ValueError("unmatched checkpoint")
    p = verify_boundary(cfg, x.parent.run, state)
    stepper = Stepper(net, opt)
    proof = practice.proof(stepper, p)
    tensors = digests(net, opt)
    if (
        proof != state["next"]
        or proof != bound["next"]
        or tensors != state["tensors"]
        or tensors != bound["tensors"]
        or bound["durable"] != p.update
    ):
        raise ArithmeticError("optimizer, cursor or next loss mismatch")
    item = sign(
        dict(
            ledger=i,
            decision=plan["identity"],
            run=plan["run"],
            checkpoint=state["identity"],
            tensors=tensors,
            proof=proof,
        )
    )
    write_json(x.folder / "restored" / f"{i}.json", item)
    guard()
    return stepper, p, item


def health(folder, plan, i, stepper, practice, p, chain, guard):
    from cahokia.iii.evaluation import evaluate

    ctx = dict(ledger=i, decision=plan["identity"], chain=chain, update=p.update)
    stepper.model.eval()
    try:
        r = evaluate(
            stepper.model,
            practice.corpus,
            Review(roots=TIERS["health"]),
            dict(ctx, run=plan["run"]),
            guard=guard,
        )
    finally:
        stepper.model.train()
    verify_scope(r, plan["evaluation"]["health"])
    item = sign(dict(ctx, review=r))
    path = folder / "periodic" / f"{i}-{p.update}.json"
    write_json(path, item)
    return check(read_json(path), item["identity"])["identity"]


def train(plan, i, x, practice, stepper, p, guard, limits, show):
    """Use the production application and receipt verifier, including any uncovered tail."""
    cfg = practice.cfg
    net = stepper.model
    net.train()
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
        start = monotonic()
        state = disk.publish(
            x.folder,
            x.parent,
            stepper,
            p,
            state,
            plan["storage"],
            ledger=i,
            decision=plan["identity"],
            reason=why,
            probe=practice.proof(stepper, p),
            chain=chain,
        )
        last = monotonic()
        saves.append([p.update, last - start])
        show("saved", applied=p.update, durable=state["update"], checkpoint=state["identity"])

    handlers = {s: signal.signal(s, pause) for s in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)}
    try:
        for old in x.trail.pending:
            guard(75)
            if stop:
                raise InterruptedError("operator stopped reconstruction")
            rebuilt = native.apply(practice, stepper, p)
            recovery.verify_rebuilt(old, rebuilt)
            p = advance(old)
            if (
                p.update in (START + 1, plan["start"])
                or monotonic() - last >= cfg.training.save_seconds
            ):
                save(old["identity"], "reconstructed")
        if p != x.trail.progress or state["chain"] != plan["boundary"]["continuity"]:
            raise ArithmeticError("uncovered recovery work")
        journal = Journal(x.folder, i, state["chain"], plan["identity"])
        reason = "slice"
        try:
            while p.update < plan["end"]:
                due = p.validation_seconds >= cfg.training.validation_seconds
                margin = 135 if due else 75
                if stop or limits.left < margin or time() + margin >= plan["deadline"]:
                    reason = "operator-pause" if stop else "bounded-stop"
                    break
                guard(50)
                review = None
                if due:
                    show("health", applied=p.update, durable=state["update"])
                    review = health(x.folder, plan, i, stepper, practice, p, journal.sync(), guard)
                rec = dict(native.apply(practice, stepper, p), health=review)
                p = advance(rec)
                journal.append(rec)
                rows.append(rec)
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
                raise ArithmeticError("uncovered continuation history")
        finally:
            try:
                journal.sync()
            finally:
                journal.close()
        if state["update"] >= START + 2:
            verify_rolls(x.folder, cfg, x.parent.run, state)
        if p.update >= START + 64:
            x.validate_activity(rows[len(x.matched.trail.rows) :])
        return dict(
            applied=p.update,
            checkpoint=state["identity"],
            chain=state["chain"],
            replayed=len(x.trail.pending),
            reason=reason,
            saves=saves,
            blocks=rates,
        )
    finally:
        for s, handler in handlers.items():
            signal.signal(s, handler)


def review(plan, i, x, b, practice, stepper, guard, show):
    """Restore in a separate process, close at the first eligible exposure, never promote."""
    from cahokia.iii.evaluation import evaluate
    from cahokia.training.milestones import pin_checkpoint
    from scripts.confluence.review import focused
    from scripts.confluence_analysis import crossed, managed, standard, transfer
    from . import diagnostics, material

    state = x.trail.state
    cfg = practice.cfg
    net = stepper.model
    net.eval()
    if (
        x.trail.pending
        or state["update"] != x.prepared["summary"]["update"]
        or not x.trail.progress.cursor.in_band(cfg, practice.total)
    ):
        raise PermissionError("extension endpoint required")
    verify_rolls(x.folder, cfg, x.parent.run, state)
    disk.room(x.folder, plan["storage"])
    pins = x.folder / "pins"
    pin = pins / "endpoint"
    if pin.resolve() != pin:
        raise ValueError("redirected extension milestone")
    if not pin.exists():
        pin_checkpoint(x.folder / "checkpoints", pins, "endpoint")
    if inspect(pin, cfg, x.parent.run, expected=state["identity"]) != state:
        raise ValueError("changed extension endpoint")
    ctx = dict(binding(x.parent.run, state), decision=plan["identity"], ledger=i)
    tok, engine = b.corpus.tokenizer, practice.engine
    ev = plan["evaluation"]
    locked = material.exclusions(cfg, tok, engine, b.old, guard)
    if fingerprint(locked) != x.prepared["summary"]["reserved"]:
        raise ValueError("changed training exclusions")

    def panel(name, protocol, scope):
        show(name)
        r = evaluate(
            net,
            b.corpus,
            protocol,
            ctx,
            guard=guard,
            progress=lambda n, _: show(name, roots=n) if n % 64 == 0 else None,
        )
        verify_scope(r, scope)
        path = x.folder / name / (r["identity"] + ".json")
        write_json(path, r)
        return check(read_json(path), r["identity"])

    dev = panel("reviews", Review(), x.matched.seal["data"]["development"])
    show("focused")
    focus = focused(net, tok, engine, guard)
    measured = assessment.review_result(b, replace(x.matched, trail=x.trail), dev, focus, guard)
    write_json(x.folder / "focused" / f"{i}.json", sign(dict(binding=ctx, measurement=measured)))
    transfer.check_scope(ev["transfer"], dev["panel"])
    held = panel("transfer", transfer.TRANSFER, ev["transfer"])
    if {r["scenario"] for r in held["roots"]} & {r["scenario"] for r in dev["roots"]}:
        raise ValueError("transfer overlaps development")
    old = x.matched.history.done["transfer-candidate"]
    previous = diagnostics.transfer_record(
        book.ticket(old), old, x.parent, book.evidence(old)["data"]
    )
    audit = managed.evidence(410)["data"]
    blocked = set(map(tuple, audit["excluded"]))
    scope = crossed.seal(cfg, tok, engine, blocked, guard)
    if ev["crossed"] != scope["material"] or fingerprint(scope) != fingerprint(audit["crossed"]):
        raise ValueError("unmatched arithmetic")
    rows = []
    for j, group in enumerate(crossed.generate(blocked)):
        if j % 8 == 0:
            show("crossed", roots=j)
        rows.append([crossed.observe(net, tok, engine, e, guard) for e in group])
    arithmetic = crossed.summarize(rows)
    if arithmetic["groups"] != 64 or arithmetic["counts"]["autonomous/all"]["n"] != 896:
        raise ValueError("changed crossed denominator")
    history = diagnostics.held_states(net, tok, engine, ev["state"], guard)
    show("order-and-time")
    contrasts = order_and_time(x, net, tok, engine, dev, guard)
    if (
        digests(net, stepper.opt) != state["tensors"]
        or practice.proof(stepper, x.trail.progress) != state["next"]
    ):
        raise ArithmeticError("assessment changed candidate")
    return dict(
        applied=state["update"],
        checkpoint=state["identity"],
        chain=state["chain"],
        development=measured,
        matched=standard.paired(x.parent.review, dev),
        transfer_review=held["identity"],
        transfer=standard.transfer(held),
        contrasts=contrasts,
        held_change=standard.paired_transfer(previous, held),
        state=history,
        arithmetic=arithmetic,
        observations=rows,
        composition=False,
    )


def order_and_time(x, net, tok, engine, dev, guard):
    """Replay the diagnostic interventions on the new endpoint with unchanged roots."""
    from cahokia.iii.protocol import scenario_plan
    from . import contrast

    groups, prompts = [], []
    for root in dev["roots"]:
        family = root["family"]
        if family not in ("records", "time"):
            continue
        spec = scenario_plan(x.parent.config, tok, engine, Review(), family, root["index"])
        if spec.identity != root["scenario"]:
            raise ValueError("different diagnostic roots")
        known = {r["member"]: r for r in root["rows"] if r["condition"] == "autonomous"}
        if family == "records":
            measured = {}
            for e in spec.events:
                changed = contrast.reversed_display(e)
                prompts.append(fingerprint(changed.text))
                measured[e.member] = contrast.display(
                    net, tok, engine, e, changed, known[e.member], guard
                )
        else:
            measured = contrast.elapsed(net, tok, engine, spec.events, known, guard)
        groups.append(dict(root=spec.identity, family=family, observed=measured))
    ref = book.evidence(x.matched.history.done["contrast-candidate"])["data"]
    if fingerprint(prompts) != ref["swapped"]:
        raise ValueError("unmatched display challenge")
    return dict(summary=contrast.summarize(groups), records=groups, swapped=ref["swapped"])
