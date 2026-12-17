"""One explicit approval per metered attempt in the separate retention window."""

import argparse
import json
from time import monotonic, time

from cahokia.campaign import artifact_home, compute_session
from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.accounting import budget, entries, exclusive, require_completed
from cahokia.iii.admission import item, run_path
from cahokia.iii.artifacts import check, read_json, sign, storage, write_json
from cahokia.iii.config import fingerprint
from cahokia.iii.protocol import Review, TIERS, scope, verify_scope
from cahokia.iii.provenance import clean_revision
from cahokia.iii.snapshots import head
from scripts.confluence import release
from scripts.confluence_analysis import audit, completion, interruption, transfer
from scripts.confluence_next import elementary, stage_storage
from . import admission, book, custody as c, material, monitor


def seal(b, guard, progress):
    cfg = b.source.config
    corpus = b.corpus
    engine = DecimalEngine()
    reserved = material.exclusions(cfg, corpus.tokenizer, engine, b.old, guard)
    progress("exclusions")
    schedule = material.build(cfg, corpus, engine, b.initial, b.rows, reserved, guard)
    if (
        schedule["work"][0] != b.promotion["data"]["advanced"]["work"]
        or schedule["next"] != b.control.state["next"]["work"]
    ):
        raise ArithmeticError("different natural comparison boundaries")
    progress("material")
    dev = scope(cfg, corpus, Review())
    for src in (*b.refs.values(), b.control, b.source):
        verify_scope(src.review, dev)
    ev = dict(
        transfer=scope(cfg, corpus, transfer.TRANSFER),
        intermediate=scope(cfg, corpus, monitor.INTERIM),
        health=scope(cfg, corpus, Review(roots=TIERS["health"])),
        completion=completion.material(corpus),
        long=monitor.key(monitor.long_panel()),
        crossed=reserved["crossed"],
        state=reserved["state_panels"],
    )
    transfer.check_scope(ev["transfer"], dev["panel"])
    progress("scopes")
    domains = audit.natural(corpus, 106000384, 152215552, guard)
    return dict(
        schedule=schedule,
        reserved=reserved,
        control_rate=b.old["control_rate"],
        development=dev,
        evaluation=ev,
        natural=domains,
        baseline=b.describe(),
        work=fingerprint(schedule["work"]),
    )


def perform(plan, i, b, x, guard, limits):
    started = monotonic()

    def progress(phase, **details):
        write_json(
            c.home() / "progress" / f"{i}.json",
            sign(
                dict(
                    ledger=i,
                    decision=plan["identity"],
                    phase=phase,
                    elapsed=monotonic() - started,
                    **details,
                )
            ),
            replace=True,
        )

    progress("custody")
    if plan["job"] == "seal":
        return seal(b, guard, progress)
    from . import worker
    from cahokia.iii.snapshots import digests

    practice = worker.Practice(b, x)
    stepper, p, state, proof = worker.restored(plan, i, b, x, practice, guard)
    progress("restored", checkpoint=state["identity"], applied=p.update, durable=state["update"])
    if plan["job"] == "fork":
        result = worker.fork(plan, i, b, x, practice, stepper, p, state, proof, guard, progress)
    elif plan["job"] == "diagnose-cover":
        from .reproducibility import observe

        result = observe(plan, b, stepper, practice, p, guard)
    elif plan["job"] in book.TRAIN:
        result = worker.train(plan, i, b, x, practice, stepper, p, state, guard, limits, progress)
    else:
        from . import assessment, contrast

        stepper.model.eval()
        if plan["job"] == "runway":
            from . import runway

            result = runway.prepare(plan, b, x, practice, guard, progress)
        elif plan["job"].startswith("contrast-"):
            result = contrast.measure(plan, b, x, practice, stepper.model, guard, progress)
        else:
            result = assessment.assess(plan, i, b, x, practice, stepper, guard, progress)
            if plan["job"] == "verify" and "contrast-control" in x.history.done:
                result["contrasts"] = contrast.replay(x)
        if (
            digests(stepper.model, stepper.opt) != state["tensors"]
            or practice.proof(stepper, p) != state["next"]
        ):
            raise ArithmeticError("assessment changed state")
    return dict(result, restore=proof["identity"])


def execute(identity):
    proposed = check(read_json(item(c.home() / "plans", identity)), identity)
    plan, x = admission.proposal(
        proposed["job"], proposed["seconds"], proposed["recovery"] is not None
    )
    if plan != proposed:
        raise ValueError("stale retention proposal")
    handle = {}
    with compute_session(plan["phase"], receipt=handle) as available:
        i = handle["ledger_row_id"]
        if i != plan["budget"]["tail"] + 1:
            raise RuntimeError("ledger race")
        write_json(c.home() / "tickets" / f"{i}.json", sign(dict(ledger=i, decision=identity)))
        limits = stage_storage.StageLimits(monotonic() + plan["seconds"], plan["storage"])
        device = None

        def guard(margin=20):
            if time() + margin >= c.DEADLINE:
                raise TimeoutError("elapsed window exhausted")
            if device:
                from cahokia.iii.device import check_memory

                return check_memory(limits, margin)
            return limits.check(margin=margin)

        try:
            rows = entries()
            if (
                rows[-1]["id"] != i
                or budget(interruption.before(rows, rows[-1], plan["recovery"])) != plan["budget"]
                or available < plan["seconds"]
                or time() + plan["seconds"] + plan["reserve"] >= c.DEADLINE
            ):
                raise RuntimeError("admission changed")
            guard()
            b = c.baseline()
            actual = c.wire(b.describe())
            if any(actual[k] != v for k, v in plan["inputs"].items()):
                raise ValueError("wrong input custody")
            if plan["job"] != "seal":
                from cahokia.iii.device import activate

                device = activate()
            guard()
            data = perform(plan, i, b, x, guard, limits)
            if (
                clean_revision() != plan["revision"]
                or c.sources() != plan["scripts"]
                or c.protocol() != plan["protocol"]
                or release.production() != (b.refs["parent"].run, b.refs["parent"].state)
                or check(
                    read_json(head(elementary.folder() / "checkpoints") / "state.json"), c.CONTROL
                )
                != b.control.state
            ):
                raise ValueError("source, rollback or elementary control changed")
            usage = guard(8)
            if device:
                data.update(device=device, memory=usage)
            result = sign(
                dict(
                    ledger=i,
                    decision=identity,
                    job=plan["job"],
                    data=data,
                    resources=limits.last_reading,
                )
            )
            write_json(item(c.home() / "evidence", result["identity"]), result)
            guard(3)
        except BaseException as exc:
            write_json(
                c.home() / "failed" / f"{i}.json",
                sign(dict(ledger=i, decision=identity, error=type(exc).__name__, detail=str(exc))),
            )
            raise
    row = require_completed(i, plan["phase"])
    rec = sign(
        dict(
            ledger=i,
            decision=identity,
            result=result["identity"],
            seconds=row["seconds"],
            finished=row["finish_utc"],
        )
    )
    write_json(c.home() / "receipts" / f"{i}.json", rec)
    book.evidence(i)
    return rec


def historical_report():
    """The caller owns run.lock. The original reader probes compute.lock itself."""
    from scripts.confluence_analysis.elementary_result import verify_idle

    lock = artifact_home() / "compute.lock"
    with exclusive(lock):
        before = entries()
        if not before or any(r["finish_utc"] is None for r in before):
            raise PermissionError("open or missing ledger")
        book.history(before)
    verify_idle()
    result = c.archive()
    verify_idle()
    with exclusive(lock):
        if entries() != before:
            raise RuntimeError("compute changed during historical replay")
        return json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":"))


def main():
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="action", required=True)
    propose = sub.add_parser("propose")
    propose.add_argument("job", choices=book.JOBS)
    propose.add_argument("--seconds", type=int)
    propose.add_argument("--recover", action="store_true")
    sub.add_parser("run").add_argument("--approve", required=True)
    for name in ("status", "storage", "archive", "replay"):
        sub.add_parser(name)
    a = cli.parse_args()
    if a.action == "status":
        out = book.status()
    elif a.action == "storage":
        out = dict(current=storage(), planned=book.allocation(True))
    else:
        with exclusive(run_path() / "run.lock"):
            if a.action == "run":
                out = execute(a.approve)
            elif a.action == "propose":
                plan, _ = admission.proposal(a.job, a.seconds, a.recover)
                book.ensure(c.home() / "window.json", c.WINDOW)
                out = book.ensure(item(c.home() / "plans", plan["identity"]), plan)
            elif a.action == "archive":
                print(historical_report())
                return
            else:
                with exclusive(artifact_home() / "compute.lock"):
                    rows = entries()
                    if rows[-1]["finish_utc"] is None:
                        raise PermissionError("open ledger")
                    h = book.history(rows)
                    x = admission.context(h, admission.inputs())
                    out = dict(
                        done=h.done,
                        chain=h.chain,
                        boundary=x.trail.describe() if x.trail else None,
                        run=x.run["identity"] if x.run else None,
                        authority=book.measure(rows, time()),
                    )
    print(json.dumps(out, indent=2, sort_keys=True))
