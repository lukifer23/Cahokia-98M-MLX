"""Separate, initially unregistered authority for the sealed elementary continuation."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from time import monotonic, time

from cahokia.campaign import artifact_home, compute_session
from cahokia.iii.accounting import admit_time, budget, entries, exclusive, locked, require_completed
from cahokia.iii.admission import item, run_path
from cahokia.iii.artifacts import check, read_json, root, sign, write_json
from cahokia.iii.config import fingerprint
from cahokia.iii.protocol import validate, verify_scope
from cahokia.iii.provenance import binding, clean_revision, validate_run
from cahokia.iii.snapshots import head, inspect
from cahokia.iii.state import verify_boundary
from scripts.confluence import release
from scripts.confluence_analysis import endpoint, interruption
from scripts.confluence_next import elementary, recovery
from scripts.iii_pair.worker import verify_rolls
from . import (
    admission,
    amendment,
    assessment,
    book,
    custody as c,
    development as dev,
    extended_storage as disk,
    result,
    runway,
)
from .material import END as START

HANDOFF = "4c3414e5a56fdd9e6bb6a56c3a1af7dab9ba384f84cab8dc9bae0a2082fb45c7"
TAIL = 445
END = 76369
ELAPSED = 18 * 3600
ACTIVE = 16 * 3600
JOBS = {
    "train": book.Job("iii-train", 18000, 2760),
    "review": book.Job("iii-confluence-review", 2700, 60),
}


def folder():
    return root("runs", runway.VERSION)


def handoff():
    h = check(dev.publication("iii-retention-handoff"), HANDOFF)
    if (
        not h["eligible"]
        or h["authorization"]
        or h["composition"]
        or h["prepared"]["version"] != runway.VERSION
    ):
        raise PermissionError("ineligible elementary handoff")
    return h


def authority(start, revision, scripts):
    """A description only. Enrollment needs operator approval and a new exclusive file."""
    return sign(
        c.wire(
            dict(
                version=runway.VERSION,
                revision=revision,
                scripts=scripts,
                protocol=c.protocol(),
                handoff=HANDOFF,
                after=TAIL,
                start=start,
                deadline=start + ELAPSED,
                active=ACTIVE,
                maximum=disk.MAXIMUM,
                jobs={k: vars(v) for k, v in JOBS.items()},
                first=START + 1,
                last=END,
                stage=1,
                composition=False,
            )
        )
    )


def account(rows, window, now, seconds=0, reserve=0):
    start, deadline = window["start"], window["deadline"]
    if (
        not math.isfinite(now)
        or type(start) is not int
        or now < start
        or deadline != start + ELAPSED
        or window["active"] != ACTIVE
        or any(type(v) is not int or v < 0 for v in (seconds, reserve))
    ):
        raise ValueError("invalid extension bounds")
    spent = 0.0
    padding = 0
    for k, r in enumerate(rows, TAIL + 1):
        t = datetime.fromisoformat(r["start_utc"]).timestamp()
        duration = r["seconds"]
        if (
            r["id"] != k
            or not start <= t < deadline
            or padding
            or (duration is not None and (not math.isfinite(duration) or duration < 0))
        ):
            raise ValueError("invalid extension interval")
        if r["finish_utc"] is None:
            padding = 15
        elif (
            duration is None
            or not t <= datetime.fromisoformat(r["finish_utc"]).timestamp() <= deadline
        ):
            raise ValueError("invalid extension charge")
        spent += duration or 0
    if seconds and (
        spent + padding + seconds + reserve > ACTIVE or now + seconds + reserve + 60 >= deadline
    ):
        raise TimeoutError("insufficient extension time including reserves")
    return dict(
        spent=spent,
        interrupted_reserve=padding,
        left=ACTIVE - spent - padding,
        elapsed_left=deadline - now,
    )


def horizon(job, boundary, slices):
    start = boundary["applied"]
    covered = boundary["durable"]
    if not START <= covered <= start <= END or len(boundary["tail"]) != start - covered:
        raise ValueError("inconsistent coverage")
    if job == "review":
        if covered != END:
            raise PermissionError("review requires durable band endpoint")
        return END
    if job != "train" or covered == END:
        raise PermissionError("elementary training closed")
    # A failed last save can require reconstruction without any new application.
    if start == END:
        return END
    return next(s["end"] for s in slices if s["start"] <= start < s["end"])


@dataclass
class Context:
    folder: Path
    matched: admission.Context
    parent: endpoint.Source
    prepared: dict
    history: book.History
    trail: recovery.Trail | None = None

    @staticmethod
    def validate_activity(rows):
        gradients = Counter()
        for row in rows:
            if row["stream"] == "event":
                gradients.update(row["gradient_groups"])
        if not all(
            gradients[k] > 0
            for k in ("selector", "blend", "writer", "reader", "clock", "bridge", "shared")
        ):
            raise ArithmeticError("inactive integrated pathway")


def original(rows):
    """Replay the closed experimental prefix independently of any later attempts."""
    sealed = handoff()
    prefix = [r for r in rows if r["id"] <= TAIL]
    if budget(prefix)["digest"] != sealed["ledger"]:
        raise ValueError("unrecognized campaign prefix")
    if result.collect(prefix, *result.inputs())["identity"] != sealed["decision_record"]:
        raise ValueError("different matched decision")
    history = book.history(prefix)
    matched = admission.context(history, admission.inputs())
    parent, _ = assessment.incoming(matched)
    validate_run(parent.config, parent.run)
    previous = book.ticket(TAIL)
    scripts = c.sources()
    amendment.verify_transition(matched.run["experiment"], scripts, history.chain)
    allowed = {
        "retention/amendment.py": "ce3a737b6e1aaa24dcb22f812d98b72905f0996efb6310138c21c30926a02bb7",
        "retention/manager.py": amendment.ARCHIVE,
    }
    if any(scripts.get(k) != allowed.get(k, v) for k, v in previous["scripts"].items()):
        raise ValueError("changed matched executable")
    for src, pin in (
        (parent, parent.pin),
        (matched.refs.control, elementary.folder() / "pins" / "overnight"),
    ):
        verify_rolls(src.directory, src.config, src.run, src.state)
        if inspect(pin, src.config, src.run, expected=src.state["identity"]) != src.state:
            raise ValueError("changed matched milestone")
    prepared = book.evidence(history.done["runway"])
    proof = admission.check_restore(TAIL, previous, book.evidence(TAIL)["data"])
    if (
        matched.trail.pending
        or parent.run["identity"] != sealed["lineage"]
        or parent.state["identity"] != sealed["endpoint"]
        or parent.state["next"] != sealed["next"]
        or parent.state["tensors"] != sealed["tensors"]
        or parent.state["chain"] != sealed["chain"]
        or parent.review["identity"] != sealed["review"]
        or proof["loaded"] != sealed["endpoint"]
        or prepared["identity"] != sealed["prepared"]["evidence"]
        or fingerprint(prepared["data"]["summary"]) != sealed["prepared"]["identity"]
    ):
        raise ValueError("unverified continuation source")
    return Context(folder(), matched, parent, prepared["data"], book.History({}, {}, {}, set()))


def ticket(i):
    ref = check(read_json(folder() / "tickets" / f"{i}.json"))
    digest = ref["decision"]
    p = check(read_json(item(folder() / "plans", digest)), digest)
    if i <= TAIL or ref["ledger"] != i or p["budget"]["tail"] != i - 1:
        raise ValueError("wrong extension ticket")
    return p


def evidence(i, p):
    rec = check(read_json(folder() / "receipts" / f"{i}.json"))
    obj = check(read_json(item(folder() / "evidence", rec["result"])), rec["result"])
    row = require_completed(i, p["phase"])
    data = obj["data"]
    proof = check(read_json(folder() / "restored" / f"{i}.json"), data["restore"])
    b = p["boundary"]
    if (
        any(a["ledger"] != i or a["decision"] != p["identity"] for a in (rec, obj, proof))
        or obj["job"] != p["job"]
        or rec["seconds"] != row["seconds"]
        or rec["seconds"] > p["seconds"]
        or rec["finished"] != row["finish_utc"]
        or proof["run"] != p["run"]
        or proof["checkpoint"] != b["checkpoint"]
        or proof["proof"] != b["next"]
        or proof["tensors"] != b["tensors"]
        or not p["start"] <= data["applied"] <= p["end"]
    ):
        raise ValueError("incorrect continuation evidence")
    return obj


def decision(x, window, job, seconds, boundary, prior, recover, balance, storage):
    spec = JOBS[job]
    if type(seconds) is not int or not 120 <= seconds <= spec.cap:
        raise ValueError("invalid bounded duration")
    start = boundary["applied"]
    end = horizon(job, boundary, x.prepared["summary"]["slices"])
    if (
        recover
        and recover["job"] != job
        and not (job == "review" and recover["job"] == "train" and start == END)
    ):
        raise PermissionError("changed abandoned job")
    return sign(
        c.wire(
            dict(
                window=window["identity"],
                deadline=window["deadline"],
                revision=window["revision"],
                job=job,
                phase=spec.phase,
                seconds=seconds,
                reserve=spec.reserve,
                prior=prior,
                recovery=recover,
                run=x.parent.run["identity"],
                origin=x.parent.state["identity"],
                boundary=boundary,
                budget=balance,
                storage=storage,
                material=fingerprint(x.prepared["summary"]),
                start=start,
                end=end,
                schedule=fingerprint(x.prepared["work"][start - START : end - START]),
                evaluation=x.matched.seal["data"]["evaluation"],
                control_rate=x.matched.seal["data"]["control_rate"],
            )
        )
    )


def validate_rows(x, attempts):
    s = x.prepared["summary"]
    event = 0
    for row in x.trail.rows:
        if row["stream"] == "event":
            if fingerprint(row["exposure"]) != x.prepared["events"][event]:
                raise ValueError("unmatched procedural labels")
            event += 1
        elif row["exposure"] != {"natural": 4096}:
            raise ValueError("changed natural exposure")
        if row["health"]:
            i, u = row["ledger"], row["update"] - 1
            a = check(read_json(x.folder / "periodic" / f"{i}-{u}.json"), row["health"])["review"]
            validate(a)
            verify_scope(a, attempts[i]["evaluation"]["health"])
            if a["binding"] != dict(
                ledger=i,
                update=u,
                decision=row["decision"],
                run=x.parent.run["identity"],
                chain=row["previous"],
            ):
                raise ValueError("misplaced health review")
    state = x.trail.state
    if (
        state["update"] < s["update"]
        and state["next"]["work"] != x.prepared["work"][state["update"] - START]
    ):
        raise ValueError("unmatched next application")
    p = x.trail.progress
    if p.update == s["update"]:
        delta = Counter(p.exposure)
        delta.subtract(x.parent.state["progress"]["exposure"])
        if (
            delta != Counter(s["counts"], natural=s["added_targets"])
            or p.period_exposure != x.prepared["remaining"]
            or vars(p.cursor) != s["end"]
            or event != len(x.prepared["events"])
            or not p.cursor.in_band(x.parent.config, s["targets"])
        ):
            raise ValueError("incomplete continuation")


def audit_jobs(x, rows, window, recover):
    h = x.history
    if recover != (rows[-1]["finish_utc"] is None):
        raise PermissionError("recovery requires exactly one abandoned tail")
    for row in rows:
        i = row["id"]
        if i <= TAIL:
            continue
        if "review" in h.done:
            raise PermissionError("extension already closed")
        p = ticket(i)
        prefix = interruption.before(rows, row, p["recovery"])
        expected = decision(
            x,
            window,
            p["job"],
            p["seconds"],
            p["boundary"],
            h.chain,
            p["recovery"],
            budget(prefix),
            p["storage"],
        )
        if p != expected or row["phase"] != p["phase"]:
            raise ValueError("unreconciled extension attempt")
        account(
            [r for r in prefix if r["id"] > TAIL],
            window,
            datetime.fromisoformat(row["start_utc"]).timestamp(),
            p["seconds"],
            p["reserve"],
        )
        if p["job"] == "train":
            h.attempts[i] = p
        if row["outcome"] == "completed":
            obj = evidence(i, p)
            if p["job"] == "review":
                h.done["review"] = i
        else:
            h.partial.add(i)
            if row["outcome"] == "failed":
                obj = check(read_json(x.folder / "failed" / f"{i}.json"))
                if obj["decision"] != p["identity"] or obj["ledger"] != i:
                    raise ValueError("missing failure evidence")
            elif not row["finish_utc"] and recover and row == rows[-1]:
                obj = interruption.witness(x.folder, row, p)
                h.recovery = obj
            elif row["outcome"] == "interrupted" and i < rows[-1]["id"]:
                obj = ticket(i + 1)["recovery"]
                if not obj or obj != interruption.witness(x.folder, obj["open_row"], p):
                    raise ValueError("changed interruption")
            else:
                raise ValueError("unresolved extension attempt")
        h.chain[str(i)] = obj["identity"]


def replay(x, rows, window, recover=False):
    if window:
        account([r for r in rows if r["id"] > TAIL], window, time())
        audit_jobs(x, rows, window, recover)
    elif rows[-1]["id"] != TAIL or recover:
        raise PermissionError("unregistered work")
    h = x.history
    cfg, run = x.parent.config, x.parent.run
    initial = verify_boundary(cfg, run, x.parent.state)
    x.trail = recovery.replay_window(
        x.folder,
        cfg,
        run,
        x.parent,
        x.prepared["work"],
        h.attempts,
        initial,
        START,
        END,
        allow_partial=h.partial,
    )
    validate_rows(x, h.attempts)
    if len(x.trail.rows) >= 64:
        x.validate_activity(x.trail.rows)
    rate = x.matched.seal["data"]["control_rate"]
    blocks = elementary.blocks([*x.matched.trail.rows, *x.trail.rows], rate)
    if any(elementary.too_slow(blocks[:j]) for j in range(2, len(blocks) + 1)):
        raise PermissionError("performance stop requires investigation")
    last = {r["ledger"]: r for r in x.trail.rows}
    saved = {}
    for a in sorted((x.folder / "publications").glob("*.json")):
        pub = check(read_json(a))
        saved[pub["ledger"]] = pub["state"]
    for i, p in h.attempts.items():
        if i in h.partial:
            continue
        d = evidence(i, p)["data"]
        r = last.get(i)
        b = p["boundary"]
        n = (len(x.matched.trail.rows) + d["applied"] - START) // elementary.BLOCK
        if (
            d["chain"] != (r["identity"] if r else b["continuity"])
            or d["applied"] != (r["update"] if r else p["start"])
            or d["checkpoint"] != saved.get(i, b["checkpoint"])
            or d["blocks"] != blocks[:n]
            or d["replayed"] != len(b["tail"])
            or d["reason"] == "throughput-stop"
        ):
            raise ValueError("inconsistent continuation closure")
    # Reviews may be retried only on the very same frozen state.
    for i in (int(k) for k in h.chain if int(k) not in h.attempts):
        p = ticket(i)
        if p["boundary"] != x.trail.describe():
            raise ValueError("review moved the endpoint")
    if "review" in h.done:
        review_receipt(x, h.done["review"])


def review_receipt(x, i):
    from scripts.confluence_analysis import crossed, standard
    from . import contrast

    p = ticket(i)
    d = evidence(i, p)["data"]
    ctx = dict(binding(x.parent.run, x.trail.state), decision=p["identity"], ledger=i)
    dev_record = check(
        read_json(item(x.folder / "reviews", d["development"]["review"])),
        d["development"]["review"],
    )
    held = check(read_json(item(x.folder / "transfer", d["transfer_review"])), d["transfer_review"])
    verify_scope(dev_record, x.matched.seal["data"]["development"])
    verify_scope(held, p["evaluation"]["transfer"])
    focus = check(read_json(x.folder / "focused" / f"{i}.json"))
    if (
        not (x.folder / "pins" / "endpoint").is_dir()
        or d["composition"] is not False
        or d["checkpoint"] != ctx["checkpoint"]
        or d["chain"] != x.trail.state["chain"]
        or any(r["binding"] != ctx for r in (dev_record, held, focus))
        or focus["measurement"] != d["development"]
        or standard.transfer(held) != d["transfer"]
        or crossed.summarize(d["observations"]) != d["arithmetic"]
        or contrast.summarize(d["contrasts"]["records"]) != d["contrasts"]["summary"]
    ):
        raise ValueError("different extension assessment")


def read_window():
    w = check(read_json(folder() / "window.json"))
    if w.get("version") != runway.VERSION or w != authority(
        w["start"], clean_revision(), c.sources()
    ):
        raise ValueError("changed extension registration or checkout")
    return w


def preflight(action, start=None, approve=None):
    rows = entries()
    path = folder() / "window.json"
    w = read_window() if path.exists() else None
    if not rows or any(not r["finish_utc"] for r in rows):
        raise PermissionError("idle ledger required")
    if action != "inspect" and (w or folder().exists()):
        raise PermissionError("one registration per release")
    revision = clean_revision()
    x = original(rows)
    replay(x, rows, w)
    storage = disk.allocation(folder(), disk.MAXIMUM)
    if rows != entries() or clean_revision() != revision:
        raise RuntimeError("changed during preflight")
    if action == "inspect":
        return dict(
            run=x.parent.run["identity"],
            control=x.matched.refs.control.state["identity"],
            previous_control=x.matched.refs.control.state["parent"],
            previous_candidate=x.parent.state["parent"],
            verified_schedule_steps=len(x.prepared["work"]),
            registered=bool(w),
            revision=revision,
            handoff=HANDOFF,
            window=w["identity"] if w else None,
            ledger=budget(rows),
            storage=storage,
            boundary=x.trail.describe(),
            review=x.history.done.get("review"),
            schedule=x.prepared["summary"]["work"],
            stage=1,
            composition=False,
        )
    if type(start) is not int or start < datetime.fromisoformat(rows[-1]["finish_utc"]).timestamp():
        raise ValueError("use the actual new release start")
    draft = authority(start, revision, c.sources())
    account([], draft, time(), handoff()["projected_training_seconds"], JOBS["train"].reserve)
    if action == "register":
        if approve != draft["identity"]:
            raise ValueError("operator approval required")
        write_json(path, draft)
        read_window()
    elif action != "draft":
        raise ValueError("unknown registration action")
    return draft


def proposal(job, seconds, recover):
    spec = JOBS[job]
    seconds = spec.cap if seconds is None else seconds
    with exclusive(artifact_home() / "compute.lock"):
        w = read_window()
        rows = entries()
        account([r for r in rows if r["id"] > TAIL], w, time(), seconds, spec.reserve)
        x = original(rows)
        replay(x, rows, w, recover)
        if x.history.done or job == "train" and (x.folder / "pins" / "endpoint").exists():
            raise PermissionError("closed extension")
        storage = disk.allocation(x.folder, w["maximum"])
    balance = admit_time(spec.phase.removeprefix("iii-"), seconds, recover=recover)
    if balance != budget(rows) or w != read_window():
        raise ValueError("changed campaign or source")
    account([r for r in rows if r["id"] > TAIL], w, time(), seconds, spec.reserve)
    return (
        decision(
            x,
            w,
            job,
            seconds,
            x.trail.describe(),
            x.history.chain,
            x.history.recovery,
            balance,
            storage,
        ),
        x,
    )


def execute(identity):
    from cahokia.iii.device import activate, check_memory

    proposed = check(read_json(item(folder() / "plans", identity)), identity)
    p, x = proposal(proposed["job"], proposed["seconds"], proposed["recovery"] is not None)
    if p != proposed:
        raise ValueError("stale continuation approval")
    start = monotonic()
    handle = {}
    with compute_session(p["phase"], receipt=handle) as available:
        i = handle["ledger_row_id"]
        if i != p["budget"]["tail"] + 1:
            raise RuntimeError("ledger changed before acquisition")
        write_json(x.folder / "tickets" / f"{i}.json", sign(dict(ledger=i, decision=identity)))
        limits = disk.ExtensionLimits(x.folder, p["storage"], start + p["seconds"])

        def show(phase, **details):
            progress = sign(
                dict(
                    ledger=i, decision=identity, phase=phase, elapsed=monotonic() - start, **details
                )
            )
            write_json(x.folder / "progress" / f"{i}.json", progress, replace=True)

        def guard(margin=20):
            if time() + margin >= p["deadline"]:
                raise TimeoutError("extension deadline")
            return check_memory(limits, margin)

        try:
            rows = entries()
            if (
                rows[-1]["id"] != i
                or budget(interruption.before(rows, rows[-1], p["recovery"])) != p["budget"]
                or available < p["seconds"]
                or time() + p["seconds"] + p["reserve"] >= p["deadline"]
            ):
                raise RuntimeError("extension admission changed")
            limits.check(margin=60)
            show("custody")
            book.ensure(x.folder / "lineage.json", x.parent.run)
            b = c.baseline()
            actual = c.wire(b.describe())
            if any(actual[k] != v for k, v in book.ticket(TAIL)["inputs"].items()):
                raise ValueError("wrong baseline or corpus")
            device = activate()
            guard()
            from . import extended_worker as worker

            practice = worker.Practice(x, b.corpus)
            stepper, progress, proof = worker.restore_head(p, i, x, b, practice, guard)
            show(
                "restored",
                checkpoint=proof["checkpoint"],
                durable=progress.update,
                applied=x.trail.progress.update,
            )
            if p["job"] == "train":
                data = worker.train(p, i, x, practice, stepper, progress, guard, limits, show)
            else:
                data = worker.review(p, i, x, b, practice, stepper, guard, show)
            if (
                read_window()["identity"] != p["window"]
                or release.production() != (b.refs["parent"].run, b.refs["parent"].state)
                or check(
                    read_json(head(elementary.folder() / "checkpoints") / "state.json"), c.CONTROL
                )
                != b.control.state
                or check(read_json(x.parent.pin / "state.json"), p["origin"]) != x.parent.state
            ):
                raise ValueError("changed scientific source or original state")
            show(
                "closure",
                applied=data["applied"],
                durable=data["applied"],
                checkpoint=data["checkpoint"],
            )
            data.update(restore=proof["identity"], device=device, memory=guard(15))
            measured = sign(
                dict(
                    ledger=i,
                    decision=identity,
                    job=p["job"],
                    data=data,
                    resources=limits.last_reading,
                )
            )
            write_json(item(x.folder / "evidence", measured["identity"]), measured)
            guard(5)
        except BaseException as exc:
            error = sign(
                dict(ledger=i, decision=identity, error=type(exc).__name__, detail=str(exc))
            )
            write_json(x.folder / "failed" / f"{i}.json", error)
            raise
    row = require_completed(i, p["phase"])
    rec = sign(
        dict(
            ledger=i,
            decision=identity,
            result=measured["identity"],
            seconds=row["seconds"],
            finished=row["finish_utc"],
        )
    )
    write_json(x.folder / "receipts" / f"{i}.json", rec)
    evidence(i, p)
    return rec


def status():
    rows = entries()
    path = folder() / "window.json"
    out = dict(
        registered=path.exists(),
        worker_lock_held=locked(run_path() / "run.lock"),
        compute_lock_held=locked(artifact_home() / "compute.lock"),
        budget=budget(rows),
    )
    if not path.exists():
        return out
    w = check(read_json(path))
    current = [r for r in rows if r["id"] > TAIL]
    out.update(clock=account(current, w, time()), window=w["identity"], revision=w["revision"])
    if current:
        row = current[-1]
        i = row["id"]
        out["latest"] = row
        progress = folder() / "progress" / f"{i}.json"
        if progress.exists():
            q = check(read_json(progress))
            if q["ledger"] != i or q["decision"] != ticket(i)["identity"]:
                raise ValueError("unmatched progress")
            out["worker"] = q
        out["closed"] = (
            row["outcome"] == "completed"
            and ticket(i)["job"] == "review"
            and (folder() / "receipts" / f"{i}.json").exists()
        )
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for action in ("inspect", "status"):
        sub.add_parser(action)
    for action in ("draft", "register"):
        cmd = sub.add_parser(action)
        cmd.add_argument(
            "--start", type=int, required=True, help="Unix timestamp of new authorization"
        )
        if action == "register":
            cmd.add_argument(
                "--approve", required=True, help="explicitly approved new release identity"
            )
    propose = sub.add_parser("propose")
    propose.add_argument("job", choices=JOBS)
    propose.add_argument("--seconds", type=int)
    propose.add_argument("--recover", action="store_true")
    sub.add_parser("run").add_argument("--approve", required=True)
    a = cli.parse_args()
    if a.action == "status":
        out = status()
    else:
        with exclusive(run_path() / "run.lock"):
            if a.action == "run":
                out = execute(a.approve)
            elif a.action == "propose":
                out, _ = proposal(a.job, a.seconds, a.recover)
                book.ensure(item(folder() / "plans", out["identity"]), out)
            else:
                with exclusive(artifact_home() / "compute.lock"):
                    out = preflight(
                        a.action, getattr(a, "start", None), getattr(a, "approve", None)
                    )
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
