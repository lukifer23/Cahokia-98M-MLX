"""One independently recoverable branch. Use the native optimizer, steps and publications."""

from collections import Counter
from time import monotonic, time
import signal

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.artifacts import sign, write_json, read_json, check
from cahokia.iii.config import fingerprint
from cahokia.iii.evaluation import evaluate
from cahokia.iii.limits import LimitExceeded
from cahokia.iii.manager import Journal
from cahokia.iii.objectives import event_work
from cahokia.iii.protocol import Review, verify_scope
from cahokia.iii.provenance import binding
from cahokia.iii.snapshots import digests, head, restore
from cahokia.iii.state import verify_boundary, boundary
from cahokia.iii.training import Stepper, new_optimizer, next_work, validate_optimizer
from scripts.confluence.model import Confluence
from scripts.confluence_next import worker as native, elementary, stage_storage, recovery
from scripts.iii_pair.worker import verify_rolls
from scripts.iii_select.learn import load
from . import book, custody as c, curriculum, monitor
from .material import BASE, END, CHECKS


class Practice(native.Practice):
    def __init__(self, b, x):
        super().__init__(
            b.source.config,
            b.corpus,
            DecimalEngine(),
            x.seal["data"]["reserved"],
            b.source.run["targets"],
        )
        self.schedule = x.schedule

    def work(self, p):
        stream, index, d = p.cursor.next(self.cfg)
        j = p.update - BASE
        if j == 0 and p.cursor.stage == 0 and stream == "text":
            return next_work(self.cfg, self.corpus, self.engine, p)
        if p.cursor.stage != 1 or j != p.cursor.local or not 0 <= j <= END - BASE:
            raise ValueError("work outside registered elementary comparison")
        if stream == "event":
            batch = curriculum.examples(
                self.cfg, self.corpus.tokenizer, self.engine, index, self.blocked, self.forbidden
            )
            if (
                batch.depth != d
                or fingerprint(dict(batch.exposure())) != self.schedule["events"][index]
            ):
                raise ValueError("unsealed event labels")
            w = event_work(batch, self.cfg.training.event_microbatch)
        else:
            w = next_work(self.cfg, self.corpus, self.engine, p)
        expected = self.schedule["next"] if p.update == END else self.schedule["work"][j]
        if w.identity != expected:
            raise ValueError("different work from sealed input")
        return w


def restored(plan, i, b, x, practice, guard):
    """Read the actual selected pin or latest roll and prove its saved loss before use."""
    reference = plan["job"].endswith("-control")
    approved = plan["boundary"]
    cfg = b.source.config
    run = x.run
    if reference:
        state = b.control.state
        path = elementary.folder() / "pins" / "overnight"
        run = b.control.run
        if plan["evaluate"] != b.control.describe():
            raise ValueError("unexpected reference arm")
        approved = dict(b.control.describe(), next=state["next"])
    elif plan["job"] == "fork":
        book.ensure(c.folder() / "lineage.json", run)
        state, path = c.fork_pin(b, run, plan, i)
        if state["parent"] != approved["checkpoint"]:
            raise ValueError("different fork parent")
    else:
        state = x.trail.state
        path = (
            c.folder() / "origins" / str(x.history.done["fork"])
            if state == x.origin.state
            else (
                head(c.folder() / "checkpoints")
                if plan["job"] in book.TRAIN + ("review",)
                else c.folder() / "pins" / "endpoint"
            )
        )
        if state["identity"] != approved["checkpoint"]:
            raise ValueError("different durable head")
    net = Confluence(load(b.selector)[0]["pool"])
    if net.config.model != cfg.model:
        raise ValueError("different model geometry")
    net._config = cfg
    opt = new_optimizer(net)
    if restore(path, cfg, run, net, opt, state["identity"]) != state:
        raise ValueError("different restored branch")
    if plan["job"] in book.TRAIN and state["update"] == BASE:
        from .opening import MatchedOpening

        stepper = MatchedOpening(net, opt, plan, i, b.rows[0], guard)
    else:
        stepper = Stepper(net, opt)
    p = verify_boundary(cfg, run, state)
    proof = practice.proof(stepper, p)
    # Use the control's probe order before capturing the restored tensor digests.
    advanced = None
    if p.update == BASE:
        p = x.initial or b.initial
        advanced = practice.proof(stepper, p)
        if advanced != plan["inputs"]["first"]:
            raise ArithmeticError("wrong first stage-one application")
    tensors = digests(net, opt)
    if (
        proof != state["next"]
        or proof != approved["next"]
        or tensors != state["tensors"]
        or tensors != approved["tensors"]
    ):
        raise ArithmeticError("loss or optimizer restoration mismatch")
    receipt = sign(
        dict(
            ledger=i,
            decision=plan["identity"],
            run=run["identity"],
            checkpoint=approved["checkpoint"],
            loaded=state["identity"],
            proof=proof,
            tensors=tensors,
            advanced=advanced,
        )
    )
    write_json(c.home() / "restored" / f"{i}.json", receipt)
    guard()
    return stepper, p, state, receipt


def fork(plan, i, b, x, practice, stepper, p, state, proof, guard, progress):
    """A real pre-training Standard reference on the new lineage for native longitudinal gates."""
    net = stepper.model
    net.eval()
    record = evaluate(
        net,
        practice.corpus,
        Review(),
        dict(binding(x.run, state), ledger=i, decision=plan["identity"]),
        guard=guard,
        progress=lambda n, total: progress("foundation", roots=n) if n % 64 == 0 else None,
    )
    verify_scope(record, x.seal["data"]["development"])
    path = c.folder() / "reviews" / (record["identity"] + ".json")
    write_json(path, record)
    c.same_review(b.source.review, check(read_json(path), record["identity"]))
    if digests(net, stepper.opt) != c.TENSORS or practice.proof(stepper, p) != proof["advanced"]:
        raise ArithmeticError("reference changed incoming state")
    return dict(
        state=state["identity"],
        review=record["identity"],
        first=proof["advanced"],
        cursor=vars(p.cursor),
    )


def first_cover(b, stepper, practice, p, plan, i):
    """Test today's tensors against the historical signed hash, even after rotation."""
    row = b.rows[0]
    original = recovery.advance(
        practice.cfg,
        practice.total,
        b.promotion["data"]["material"]["work"],
        b.initial,
        row,
        base=BASE,
    )
    expected = check(read_json(sorted((elementary.folder() / "publications").glob("*.json"))[0]))
    # Match stage_storage.publish's evaluation order and retain the exact inputs
    # even if equality fails. The witness is private and never a candidate pin.
    from cahokia.iii.training import finite_state

    probe = practice.proof(stepper, p)
    if (
        probe != practice.proof(stepper, original)
        or not finite_state(stepper.model, stepper.opt).item()
    ):
        raise ArithmeticError("nonfinite first application or different next work")
    proposal = boundary(
        practice.cfg,
        b.source.run,
        original,
        parent=c.CORRECTION,
        ledger=row["ledger"],
        decision=row["decision"],
        digests=digests(stepper.model, stepper.opt),
        rates=validate_optimizer(practice.cfg, stepper.opt, BASE + 1),
        probe=probe,
        chain=row["identity"],
        reason="cover",
    )
    verify_boundary(practice.cfg, b.source.run, proposal)
    write_json(
        c.home() / "control-cover" / f"{i}.json",
        sign(dict(ledger=i, decision=plan["identity"], comparison=proposal, publication=expected)),
    )
    if (
        expected["state"] != proposal["identity"]
        or expected["chain"] != row["identity"]
        or expected["ledger"] != 428
    ):
        raise ArithmeticError("first post-step model or optimizer differs from control")
    return expected["state"]


def train(plan, i, b, x, practice, stepper, p, state, guard, limits, progress):
    path = c.folder()
    cfg = practice.cfg
    net = stepper.model
    net.train()
    rows = list(x.trail.rows)
    replayed = 0
    blocks = elementary.blocks(rows, plan["control_rate"])
    stopped = False
    saves, health, checks = [], [], []
    last = monotonic()

    def pause(*args):
        nonlocal stopped
        stopped = True

    def show(phase, **extra):
        progress(
            phase,
            applied=p.update,
            durable=state["update"],
            checkpoint=state["identity"],
            end=plan["end"],
            replayed=replayed,
            rates=[r["rate"] for r in blocks],
            cursor=vars(p.cursor),
            natural=p.exposure["natural"],
            memory=guard(10),
            reading=limits.last_reading,
            **extra,
        )

    def save(chain, reason):
        nonlocal state, last
        if p.update == state["update"]:
            return
        start = monotonic()
        show("saving")
        state = stage_storage.publish(
            path,
            x.origin,
            stepper,
            p,
            state,
            plan["storage"],
            ledger=i,
            decision=plan["identity"],
            probe=practice.proof(stepper, p),
            chain=chain,
            reason=reason,
        )
        last = monotonic()
        saves.append([p.update, last - start])

    def advance(rec):
        return recovery.advance(cfg, practice.total, x.schedule["work"], p, rec, base=BASE)

    previous = {n: signal.signal(n, pause) for n in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)}
    try:
        for old in x.trail.pending:
            guard(60)
            if stopped:
                raise InterruptedError("recovery paused")
            rec = native.apply(practice, stepper, p)
            recovery.verify_rebuilt(old, rec)
            if "opening_digests" in old and digests(net, stepper.opt) != old["opening_digests"]:
                raise ArithmeticError("reconstructed opening tensor mismatch")
            p = advance(old)
            replayed += 1
            if (
                p.update in (BASE + 1, plan["start"])
                or monotonic() - last >= cfg.training.save_seconds
            ):
                save(old["identity"], "reconstructed")
            if replayed % 8 == 0:
                show("reconstructing")
        if p != x.trail.progress or state["chain"] != plan["boundary"]["continuity"]:
            raise ValueError("incomplete deterministic recovery")
        journal = Journal(path, i, state["chain"], plan["identity"])
        reason = "qualification" if plan["job"] == "qualify" else "matched-limit"
        try:
            show("restored")
            while p.update < plan["end"]:
                due = p.validation_seconds >= cfg.training.validation_seconds
                fixed = p.update - BASE in CHECKS
                margin = 195 if fixed else 135 if due else 75
                if stopped or limits.left < margin or time() + margin >= plan["deadline"]:
                    reason = "operator-pause" if stopped else "bounded-stop"
                    break
                guard(50)
                markers = {}
                for label, required, log in (
                    ("health", due, health),
                    ("intermediate", fixed, checks),
                ):
                    markers[label] = None
                    if required:
                        show(label)
                        markers[label], cost = monitor.observe(
                            stepper,
                            practice,
                            p,
                            plan,
                            i,
                            journal.sync(),
                            guard,
                            fixed=label == "intermediate",
                        )
                        log.append(cost)
                rec = dict(native.apply(practice, stepper, p), **markers)
                offset = p.update - BASE
                if offset < 9:
                    recovery.verify_rebuilt(b.rows[offset], rec)
                elif offset == 9 and (
                    rec["stream"] != "event" or rec["work"] == b.rows[offset]["work"]
                ):
                    raise ArithmeticError("wrong first intervention")
                p = advance(rec)
                if offset == 0:
                    rec["matched_cover"] = first_cover(b, stepper, practice, p, plan, i)
                    rec["opening_proof"] = stepper.witness["identity"]
                if offset in (0, 8, 9):
                    rec["opening_digests"] = digests(net, stepper.opt)
                journal.append(rec)
                rows.append(rec)
                if p.update == plan["start"] + 1:
                    save(journal.sync(), "cover")
                if len(rows) % elementary.BLOCK == 0:
                    blocks.append(elementary.block(rows[-elementary.BLOCK :], plan["control_rate"]))
                    if elementary.too_slow(blocks):
                        reason = "throughput-stop"
                        break
                if monotonic() - last >= cfg.training.save_seconds:
                    save(journal.sync(), "rolling")
                if p.update % 8 == 0 or rec["stream"] == "event":
                    show(
                        "training",
                        stream=rec["stream"],
                        loss=rec["loss"],
                        losses=rec["losses"],
                        gradient=rec["gradient_norm"],
                        multiplier=rec["clip_multiplier"],
                        groups=rec["gradient_groups"],
                    )
            save(journal.sync(), reason)
            if journal.digest != state["chain"]:
                raise ValueError("uncovered training applications")
        except LimitExceeded:
            if limits.left > 20:
                save(journal.sync(), "resource-stop")
            raise
        finally:
            journal.close()
        if state["update"] >= BASE + 2:
            verify_rolls(path, cfg, x.run, state)
        gradients = Counter()
        for row in rows:
            if row["stream"] == "event":
                gradients.update(row["gradient_groups"])
        if p.update >= BASE + 64 and not all(
            gradients[k] > 0
            for k in ("selector", "blend", "reader", "writer", "bridge", "clock", "shared")
        ):
            raise ArithmeticError("inactive integrated pathway")
        show(reason)
        return dict(
            paused=p.update != plan["end"],
            reason=reason,
            applied=p.update,
            checkpoint=state["identity"],
            chain=state["chain"],
            replayed=replayed,
            saves=saves,
            health=health,
            checks=checks,
            blocks=blocks,
            gradients=dict(gradients),
        )
    finally:
        for n, prior in previous.items():
            signal.signal(n, prior)
