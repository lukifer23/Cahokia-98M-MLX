"""Managed III worker. Invoked only via an inherited lock and a spent operator ticket."""

from dataclasses import replace
import sys
import time

from cahokia.campaign import compute_session
from cahokia.compute.decimal import DecimalEngine

from .accounting import admit_time, require_completed
from .admission import advance, item, qualification_receipt, calibration, check_preflight
from .artifacts import read_json, write_json, check, sign, space
from .config import Config, fingerprint
from .corpus import Corpus, preparation
from .device import activate, check_memory
from .limits import Limits, LimitExceeded
from .manager import Supervisor, Journal, verify_chain
from .provenance import clean_revision, lineage, binding, validate_run
from .snapshots import head, restore, publish, digests, pin, inspect
from .state import Progress, verify_boundary


class RequestedPause(Exception):
    pass


class Job:
    def __init__(self, supervisor, row, limits):
        self.supervisor = supervisor
        self.plan = supervisor.plan
        self.request = supervisor.request
        self.key = supervisor.digest
        self.home = supervisor.root
        self.rolls = self.home / "checkpoints"
        self.row = row
        self.limits = limits
        self.config = Config.parse(self.plan["config"])
        self.run = validate_run(self.config, self.plan["run"])
        self.total = self.run["targets"]
        self.engine = DecimalEngine()
        self.state = None
        self.path = None
        self.progress = Progress()
        self.journal = None
        self.save_cost = 0.0
        self.step_cost = 0.0
        self.started = time.monotonic()
        self.last_save = self.started
        self.qualifying = supervisor.kind == "qualify"
        self.checked_restore = False

    def private(self, category):
        return item(self.home / category, self.key)

    def status(self, stage, **values):
        self.supervisor.update(stage, ledger=self.row, applied=self.progress.update, **values)

    def guard(self, margin=5.0):
        if self.supervisor.paused:
            raise RequestedPause
        return check_memory(self.limits, margin)

    def prepare(self):
        from .artifacts import root
        from .model import CahokiaIII
        from .training import new_optimizer, Stepper

        if clean_revision() != self.plan["revision"]:
            raise ValueError("approved Git revision changed")
        check(read_json(self.home / "lineage.json"), self.run["identity"])
        self.supervisor.update("active", ledger=self.row, operation="restore")
        self.data = Corpus(root("data", self.run["data_name"]), self.run["data"])
        if (
            preparation(self.run["data_name"], self.data) != self.plan["preparation"]
            or lineage(self.config, self.run["data_name"], self.data, self.total) != self.run
        ):
            raise ValueError("campaign registration changed")
        self.guard()
        start = time.monotonic()
        self.model = CahokiaIII(self.config)
        self.opt = new_optimizer(self.model)
        self.path = head(self.rolls)
        expected = self.plan["parent"]
        if self.supervisor.leg:
            expected = self.supervisor.status["proof_parent"]
        if (expected is None) != (self.path is None):
            raise ValueError("unexpected latest generation")
        if expected is not None:
            self.state = restore(self.path, self.config, self.run, self.model, self.opt, expected)
            calibration(self.config, self.run, self.state)
            verify_chain(self.home, self.state, self.run)
            self.progress = verify_boundary(self.config, self.run, self.state)
        # restore() replaces optimizer state dictionaries. Capture that tree only now.
        self.stepper = Stepper(self.model, self.opt)
        if expected is not None:
            probe = self.stepper.probe(self.data, self.engine, self.progress, self.total)
            if probe != self.state["next"]:
                raise ArithmeticError("resume inputs, depth, rate or loss changed")
            self.checked_restore = True
            write_json(
                self.private(f"restore-{self.supervisor.leg}"),
                sign(
                    dict(
                        state=expected,
                        tensors=self.state["tensors"],
                        ledger=self.row,
                        update=self.progress.update,
                        probe=probe,
                        seconds=time.monotonic() - start,
                    )
                ),
            )
        if self.progress.update != self.plan["start_update"] + self.supervisor.leg:
            raise ValueError("unexpected applied boundary")
        if self.request["promotion"]:
            self.progress = advance(self.config, self.run, self.state, self.request["promotion"])
        self.status(
            "active",
            operation=self.supervisor.kind,
            restore_seconds=time.monotonic() - start,
            verified_parent=expected,
            memory=self.guard(),
        )

    def snapshot(self, reason, *, witness=None):
        if self.state is not None and self.progress.update == self.state["update"]:
            return
        start = time.monotonic()
        self.status("saving", operation=reason)
        probe = self.stepper.probe(self.data, self.engine, self.progress, self.total)
        parent = self.state["identity"] if self.state else None
        self.path, self.state = publish(
            self.rolls,
            self.run,
            self.model,
            self.opt,
            self.progress,
            parent=parent,
            decision=self.key,
            ledger=self.row,
            probe=probe,
            reason=reason,
            witness=witness,
            chain=self.journal.sync(),
        )
        self.last_save = time.monotonic()
        self.save_cost = max(self.save_cost, self.last_save - start)
        self.status(
            "active",
            operation="saved",
            generation=self.path.name,
            save_seconds=self.last_save - start,
        )

    def validation(self):
        from .evaluation import evaluate
        from .protocol import Review, TIERS

        self.status("validating", operation="periodic health")
        begin = time.monotonic()
        # Ineligible for progression. This can occur between durable generations.
        review = Review(roots=TIERS["health"])
        measured = evaluate(
            self.model,
            self.data,
            review,
            dict(
                run=self.run["identity"],
                update=self.progress.update,
                ledger=self.row,
                chain=self.journal.digest,
            ),
            guard=self.guard,
        )
        result = sign(
            dict(
                update=self.progress.update,
                ledger=self.row,
                stage=self.progress.cursor.stage,
                review=measured,
                seconds=time.monotonic() - begin,
            )
        )
        write_json(self.home / "periodic" / f"{self.row}-{self.progress.update}.json", result)
        self.progress = replace(self.progress, validation_seconds=0.0)

    def training(self):
        from .qualification import preflight
        from .state import overfit

        if self.qualifying == self.progress.qualified:
            raise ValueError("wrong optimization phase")
        if not self.qualifying:
            qualification_receipt(self.run)
        chain = self.state["chain"] if self.state else fingerprint([self.run["identity"], 0])
        self.journal = Journal(self.home, self.row, chain, self.key)
        if self.state is None:
            proof = preflight(self.stepper, self.data, self.engine, self.guard)
            check_preflight(proof, self.config)
            loss = self.stepper.probe(self.data, self.engine, self.progress, self.total)["loss"]
            evidence = sign(dict(ledger=self.row, decision=self.key, loss=loss, proof=proof))
            write_json(item(self.home / "initial", evidence["identity"]), evidence)
            self.progress = replace(
                self.progress, initial_loss=loss, calibration=evidence["identity"]
            )
            self.snapshot("initialized")
            calibration(self.config, self.run, self.state)
        first = True
        maximum = self.plan["start_update"] + self.request["updates"]
        while self.progress.update < maximum:
            if self.progress.scheduled(self.config, self.total) is None:
                break
            margin = max(20.0, 2 * self.save_cost + 1.5 * self.step_cost + 5.0)
            self.guard(margin)
            begin = time.monotonic()
            self.progress, metrics = self.stepper.advance(
                self.data, self.engine, self.progress, self.total
            )
            elapsed = time.monotonic() - begin
            self.step_cost = max(elapsed, self.step_cost * 0.9)
            self.progress = replace(
                self.progress, validation_seconds=self.progress.validation_seconds + elapsed
            )
            self.journal.append(metrics)
            memory = self.guard(margin=max(5.0, self.save_cost))
            self.status(
                "active",
                operation="training",
                loss=metrics["loss"],
                gradient_norm=metrics["gradient_norm"],
                stream=metrics["stream"],
                depth=metrics["depth"],
                memory=memory,
                resources=self.limits.last_reading,
            )
            if self.qualifying and self.progress.opening == 1:
                self.snapshot("first-update")
                if self.supervisor.leg:
                    raise RuntimeError("invalid second proof request")
                self.supervisor.status["proof_parent"] = self.state["identity"]
                return "proof", self.state["identity"]
            if self.qualifying and (
                self.progress.opening % 4 == 0 or self.progress.update == maximum
            ):
                current = self.opening_loss()
                if overfit(self.progress.initial_loss, current, self.progress.opening):
                    if not self.checked_restore:
                        raise ValueError("a fresh restore is mandatory before qualification")
                    self.guard(max(15, 2 * self.save_cost + 5))
                    self.progress = replace(self.progress, qualified=True)
                    self.snapshot(
                        "qualified",
                        witness=dict(
                            final=current, leg=self.supervisor.leg, restore=self.restored()
                        ),
                    )
                    return self.certify()
            if self.progress.validation_seconds >= self.config.training.validation_seconds:
                self.validation()
            if first or time.monotonic() - self.last_save >= self.config.training.save_seconds:
                self.snapshot("cover" if first else "rolling")
            first = False
        self.snapshot("opening-stop" if self.qualifying else "window-boundary")
        return ("limited" if self.qualifying else "complete"), self.state["identity"]

    def restored(self):
        return check(read_json(self.private(f"restore-{self.supervisor.leg}")))["identity"]

    def opening_loss(self):
        from .state import opening_batch
        from .objectives import event_work

        work = event_work(
            opening_batch(self.config, self.data.tokenizer, self.engine),
            self.config.training.event_microbatch,
        )
        return self.stepper.evaluate(work)

    def certify(self):
        from .snapshots import GENERATION
        from .admission import opening_evidence

        opening_evidence(self.run, self.state)
        retained = sorted(p for p in self.rolls.iterdir() if GENERATION.fullmatch(p.name))
        if len(retained) != 2 or retained[-1] != self.path:
            raise ValueError("rotation did not preserve exactly two recovery rolls")
        self.guard()
        parent = inspect(retained[0], self.config, self.run)
        if parent["identity"] != self.state["parent"]:
            raise ValueError("opening rolls have different ancestry")
        self.guard()
        pin(self.home, "opening", self.config, self.run, self.state["identity"])
        self.guard()
        result = sign(
            dict(
                run=self.run["identity"],
                ledger=self.row,
                decision=self.key,
                passed=True,
                state=self.state["identity"],
                leg=self.supervisor.leg,
                initial=self.progress.initial_loss,
                final=self.state["witness"]["final"],
                opening=self.progress.opening,
                rolls=[p.name for p in retained],
                restore=self.restored(),
            )
        )
        write_json(self.private("certifications"), result)
        return "complete", result["identity"]

    def readonly(self):
        from .artifacts import root

        result = None
        if self.supervisor.kind == "confirm":
            if (
                not self.checked_restore
                or self.opening_loss() != self.state["witness"]["final"]
                or digests(self.model, self.opt) != self.state["tensors"]
            ):
                raise ArithmeticError("interrupted qualification did not reproduce")
            return self.certify()
        if self.supervisor.kind in ("review", "final"):
            from .protocol import Review, verify_scope
            from .evaluation import evaluate

            self.model.eval()
            review = Review(**self.request["review"])
            data = self.data
            context = dict(binding(self.run, self.state), ledger=self.row, decision=self.key)
            if self.supervisor.kind == "final":
                from .custody import Release, verify_final

                data = Release(self)
                context["commitment"] = self.plan["scope"]["commitment"]

            def progress(done, total):
                if done == total or done % 4 == 0:
                    self.status("reviewing", operation=review.split, completed=done, total=total)

            evidence = evaluate(
                self.model,
                data,
                review,
                context,
                guard=self.guard,
                progress=progress,
            )
            if self.supervisor.kind == "final":
                verify_final(evidence, self.plan["scope"])
            else:
                verify_scope(evidence, self.plan["scope"])
            target = item(root("reports", self.run["name"]), evidence["identity"])
            result = evidence["identity"]
        elif self.supervisor.kind == "export":
            from .portable import export_bundle

            qualification_receipt(self.run)
            target = root("exports", self.request["export"])
            artifact = export_bundle(target, self.config, self.data, self.path, self.state)
            result = artifact["identity"]
        else:
            raise ValueError("unexpected operation")
        if digests(self.model, self.opt) != self.state["tensors"]:
            raise ArithmeticError("read-only operation changed campaign state")
        self.guard()
        if self.supervisor.kind in ("review", "final"):
            write_json(target, evidence)
        return "complete", result

    def run_window(self):
        try:
            self.prepare()
            if self.supervisor.kind in ("qualify", "train"):
                return self.training()
            return self.readonly()
        except (RequestedPause, LimitExceeded) as exc:
            reason = "operator" if isinstance(exc, RequestedPause) else str(exc)
            if self.journal and self.progress.update:
                self.snapshot(reason)
            self.supervisor.status["reason"] = reason
            return ("paused" if reason == "operator" else "limited"), None
        finally:
            if self.journal:
                self.journal.close()


def dispatch(managed):
    import math
    from .accounting import entries

    key = managed.digest
    plan = managed.plan
    phase = "iii-" + managed.kind
    timeout = managed.ticket["deadline"]
    ledger = {}
    remaining = math.ceil(timeout - time.monotonic())
    if remaining <= 0:
        raise TimeoutError("ticket expired")
    before = admit_time(managed.kind, remaining, recover=managed.request["recover"])
    if managed.leg:
        if managed.kind != "qualify" or before["tail"] != plan["budget"]["tail"] + 1:
            raise ValueError("unapproved proof continuation")
        row = require_completed(before["tail"], phase)
        if managed.status["ledger"] != row["id"]:
            raise ValueError("wrong proof row")
    elif before != plan["budget"]:
        raise ValueError("campaign boundary changed since approval")

    with compute_session(phase, receipt=ledger) as left:
        row = ledger["ledger_row_id"]
        if row != before["tail"] + 1 or left < remaining:
            raise RuntimeError("budget changed before lock acquisition")
        limits = Limits(timeout)
        limits.check()
        space()
        info = activate()
        managed.update("active", ledger=row, device=info)
        job = Job(managed, row, limits)
        try:
            status, result = job.run_window()
        finally:
            import gc
            import mlx.core as mx

            mx.synchronize()
            del job
            gc.collect()
            mx.clear_cache()
        if status == "proof" and (managed.paused or limits.left < 20):
            status, result = ("paused" if managed.paused else "limited"), None
        if status != "proof":
            outcome = sign(
                dict(
                    decision=key,
                    ledger=row,
                    result=result,
                    status=status,
                    applied=managed.status["applied"],
                    seconds=time.monotonic() - managed.ticket["started"],
                    peak=mx.get_peak_memory(),
                )
            )
            write_json(item(managed.root / "outcomes", key), outcome)
    if status == "complete" and managed.kind in ("qualify", "confirm"):
        # Publish only after the bound outcome AND ledger have closed.
        proposed = check(read_json(item(managed.root / "certifications", key)), result)
        write_json(managed.root / "qualified.json", qualification_receipt(plan["run"], proposed))
    if status == "proof":
        managed.restart()
    else:
        managed.update(
            status,
            result=result,
            charged_seconds=sum(
                r["seconds"] for r in entries() if plan["budget"]["tail"] < r["id"] <= row
            ),
        )


def main(argv):
    managed = Supervisor(argv[0], int(argv[1]), int(argv[2]))
    try:
        dispatch(managed)
    except BaseException as exc:
        managed.update("failed", error=type(exc).__name__, detail=str(exc)[:512])
        raise


if __name__ == "__main__":
    main(sys.argv[1:])
