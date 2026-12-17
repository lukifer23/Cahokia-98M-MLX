"""One supervised command, one exact approval, no automatic ticket reuse."""

import argparse
import json
from time import monotonic, time
from cahokia.campaign import artifact_home, compute_session
from cahokia.iii.accounting import entries, exclusive, budget, locked, require_completed
from cahokia.iii.admission import run_path, item
from cahokia.iii.artifacts import check, sign, read_json, write_json
from cahokia.iii.device import activate, check_memory
from scripts.confluence import release as original
from scripts.confluence_analysis import interruption
from scripts.retention import book
from . import release as r, custody as c, storage


def finish(i):
    d = c.folder()
    p = r.ticket(i)
    row = require_completed(i, p["phase"])
    ref = check(read_json(d / "measured" / f"{i}.json"))
    k = ref["result"]
    obj = check(read_json(item(d / "evidence", k)), k)
    if (
        any(a["ledger"] != i or a["decision"] != p["identity"] for a in (obj, ref))
        or obj["job"] != p["job"]
        or row["seconds"] > p["seconds"]
    ):
        raise ValueError("missing or changed measurements")
    result = sign(
        dict(
            ledger=i,
            decision=p["identity"],
            result=k,
            seconds=row["seconds"],
            finished=row["finish_utc"],
        )
    )
    book.ensure(d / "receipts" / f"{i}.json", result)
    r.evidence(i, p)
    return result


def execute(digest):
    proposed = check(read_json(item(c.folder() / "plans", digest)), digest)
    p, x = r.proposal(proposed["job"], proposed["seconds"], proposed["recovery"] is not None)
    if p != proposed:
        raise ValueError("stale approval")
    t0 = monotonic()
    handle = {}
    with compute_session(p["phase"], receipt=handle) as available:
        i = handle["ledger_row_id"]
        if i != p["budget"]["tail"] + 1:
            raise RuntimeError("ledger changed before acquisition")
        base = dict(ledger=i, decision=digest)
        write_json(x.folder / "tickets" / f"{i}.json", sign(base))
        limits = storage.Guard(x.folder, p, t0 + p["seconds"])

        def show(phase, **measured):
            message = sign(dict(**base, phase=phase, elapsed=monotonic() - t0, **measured))
            write_json(x.folder / "progress" / f"{i}.json", message, replace=True)

        def guard(margin=20):
            if time() + margin >= p["deadline"] - 10:
                raise TimeoutError("release deadline")
            return check_memory(limits, margin)

        try:
            rows = entries()
            if (
                rows[-1]["id"] != i
                or budget(interruption.before(rows, rows[-1], p["recovery"])) != p["budget"]
                or available < p["seconds"]
                or time() + p["seconds"] + p["reserve"] + 30 >= p["deadline"]
            ):
                raise RuntimeError("admission changed")
            limits.check(margin=60)
            show("custody")
            if p["job"] != "seal":
                book.ensure(x.folder / "lineage.json", x.parent.run)
            b = c.prior.baseline()
            inputs = c.prior.wire(b.describe())
            if any(inputs[k] != v for k, v in book.ticket(c.ext.TAIL)["inputs"].items()):
                raise ValueError("wrong baseline or corpus")
            device = activate()
            guard()
            from . import worker

            data = worker.execute(p, i, x, b, guard, limits, show)
            if (
                r.read_window()["identity"] != p["window"]
                or original.production() != (b.refs["parent"].run, b.refs["parent"].state)
                or any(
                    check(read_json(a.pin / "state.json"), a.state["identity"]) != a.state
                    for a in (x.parent, x.control.parent, c.control_source(x.control))
                )
            ):
                raise ValueError("changed source or scientific state")
            limits.space()
            show(
                "closure",
                applied=data["applied"],
                durable=data.get("durable", data["applied"]),
                checkpoint=data["checkpoint"],
            )
            data.update(device=device, memory=guard(15))
            obj = sign(
                c.prior.wire(dict(**base, job=p["job"], data=data, resources=limits.last_reading))
            )
            write_json(item(x.folder / "evidence", obj["identity"]), obj)
            write_json(
                x.folder / "measured" / f"{i}.json", sign(dict(**base, result=obj["identity"]))
            )
            guard(5)
        except BaseException as exc:
            error = sign(dict(**base, error=type(exc).__name__, detail=str(exc)))
            write_json(x.folder / "failed" / f"{i}.json", error)
            raise
    return finish(i)


def status():
    d = c.folder()
    rows = entries()
    path = d / "window.json"
    out = dict(
        registered=path.exists(),
        worker_lock_held=locked(run_path() / "run.lock"),
        compute_lock_held=locked(artifact_home() / "compute.lock"),
        budget=budget(rows),
        clock=r.account(rows, time()),
        open_rows=[a["id"] for a in rows if a["finish_utc"] is None],
    )
    if not path.exists():
        return out
    w = check(read_json(path))
    out.update(revision=w["revision"], window=w["identity"], deadline=w["deadline"], closed=False)
    i = rows[-1]["id"]
    if i > c.TAIL:
        out["latest"] = rows[-1]
        if (d / "tickets" / f"{i}.json").exists():
            p = r.ticket(i)
            out.update(job=p["job"], start=p["start"], end=p["end"], candidate=p["run"])
            path = d / "progress" / f"{i}.json"
            if path.exists():
                q = check(read_json(path))
                if q["ledger"] != i or q["decision"] != p["identity"]:
                    raise ValueError("incorrect progress")
                out["worker"] = q
            if (
                p["job"] == "verify"
                and rows[-1]["outcome"] == "completed"
                and (d / "receipts" / f"{i}.json").exists()
            ):
                out["closed"] = r.evidence(i, p)["data"]["complete"] is True
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for a in ("inspect", "status", "settle"):
        sub.add_parser(a)
    for a in ("draft", "register", "run"):
        sp = sub.add_parser(a)
        if a != "run":
            sp.add_argument("--start", type=int, required=True)
        if a != "draft":
            sp.add_argument("--approve", required=True)
    sp = sub.add_parser("propose")
    sp.add_argument("job", choices=r.JOBS)
    sp.add_argument("--seconds", type=int)
    sp.add_argument("--recover", action="store_true")
    args = cli.parse_args()
    if args.action == "status":
        return status()
    with exclusive(run_path() / "run.lock"):
        if args.action == "propose":
            p, _ = r.proposal(args.job, args.seconds, args.recover)
            return book.ensure(item(c.folder() / "plans", p["identity"]), p)
        if args.action == "run":
            return execute(args.approve)
        with exclusive(artifact_home() / "compute.lock"):
            if args.action == "settle":
                r.read_window()
                return finish(entries()[-1]["id"])
            return r.preflight(
                args.action, getattr(args, "start", None), getattr(args, "approve", None)
            )


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, indent=2, allow_nan=False))
