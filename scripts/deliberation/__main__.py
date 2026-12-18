"""Run one human-inspected decision through the existing III and campaign locks."""

import argparse
import json
from time import monotonic, time

from cahokia.campaign import artifact_home, compute_session
from cahokia.iii.accounting import entries, exclusive, locked, budget
from cahokia.iii.admission import item, run_path
from cahokia.iii.artifacts import check, read_json, sign, write_json
from cahokia.iii.device import activate, check_memory
from scripts.confluence import release as production
from scripts.confluence_analysis import interruption
from scripts.retention import book
from . import custody as c, release as r, runtime


def execute(digest):
    proposed = check(read_json(item(c.folder() / "plans", digest)), digest)
    p, x = r.propose(proposed["job"], proposed["seconds"], proposed["recovery"] is not None)
    if p != proposed:
        raise ValueError("stale approval")
    t0 = monotonic()
    receipt = {}
    with compute_session(p["phase"], receipt=receipt) as available:
        i = receipt["ledger_row_id"]
        if i != p["budget"]["tail"] + 1:
            raise PermissionError("ledger changed during acquisition")
        base = dict(ledger=i, decision=digest)
        write_json(x.folder / "tickets" / f"{i}.json", sign(base))
        limits = runtime.Guard(x.folder, p, t0 + p["seconds"])

        def show(phase, **measured):
            write_json(
                x.folder / "progress" / f"{i}.json",
                sign(dict(**base, phase=phase, elapsed=monotonic() - t0, **measured)),
                replace=True,
            )

        def guard(margin=20):
            if time() + margin >= p["deadline"] - 10:
                raise TimeoutError("successor deadline")
            return check_memory(limits, margin)

        try:
            rows = entries()
            if (
                rows[-1]["id"] != i
                or budget(interruption.before(rows, rows[-1], p["recovery"])) != p["budget"]
                or available < p["seconds"]
                or time() + p["seconds"] + p["reserve"] + 30 >= p["deadline"]
            ):
                raise RuntimeError("changed ledger, pool or clock")
            limits.check(margin=60)
            show("custody")
            baseline = c.binding.prior.baseline()
            inputs = c.wire(baseline.describe())
            if any(inputs[k] != v for k, v in book.ticket(c.binding.ext.TAIL)["inputs"].items()):
                raise ValueError("wrong historical source or corpus")
            device = activate()
            guard()
            from . import worker

            data = worker.execute(p, i, x, baseline, guard, limits, show)
            if (
                r.read_window()["identity"] != p["window"]
                or production.production()
                != (baseline.refs["parent"].run, baseline.refs["parent"].state)
                or any(
                    check(read_json(s.pin / "state.json"), s.state["identity"]) != s.state
                    for s in (
                        x.incoming,
                        x.control.parent,
                        c.binding.control_source(x.control),
                        x.parent,
                    )
                )
            ):
                raise ValueError("changed protocol or preserved checkpoint")
            limits.space()
            show(
                "closure",
                applied=data["applied"],
                durable=data.get("durable", data["applied"]),
                checkpoint=data["checkpoint"],
            )
            data.update(device=device, memory=guard(15))
            obj = sign(c.wire(dict(**base, job=p["job"], data=data, resources=limits.last_reading)))
            write_json(item(x.folder / "evidence", obj["identity"]), obj)
            write_json(
                x.folder / "measured" / f"{i}.json", sign(dict(**base, result=obj["identity"]))
            )
            guard(5)
        except BaseException as exc:
            write_json(
                x.folder / "failed" / f"{i}.json",
                sign(dict(**base, error=type(exc).__name__, detail=str(exc))),
            )
            raise
    return r.finish(i)


def status():
    d = c.folder()
    rows = entries()
    path = d / "window.json"
    out = dict(
        registered=path.exists(),
        worker_lock_held=locked(run_path() / "run.lock"),
        compute_lock_held=locked(artifact_home() / "compute.lock"),
        budget=budget(rows),
        clock=r.clock(rows, time()),
        open_rows=[a["id"] for a in rows if a["finish_utc"] is None],
    )
    if path.exists():
        w = check(read_json(path))
        out.update(
            revision=w["revision"], window=w["identity"], deadline=w["deadline"], closed=False
        )
        i = rows[-1]["id"]
        if i > c.TAIL:
            out["latest"] = rows[-1]
            if (d / "tickets" / f"{i}.json").exists():
                p = r.ticket(i)
                out.update(job=p["job"], start=p["start"], end=p["end"], candidate=p["run"])
                path = d / "progress" / f"{i}.json"
                if path.exists():
                    value = check(read_json(path))
                    if value["ledger"] != i or value["decision"] != p["identity"]:
                        raise ValueError("incorrect progress receipt")
                    out["worker"] = value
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
    for a in ("status", "inspect", "draft", "settle"):
        sub.add_parser(a)
    for a in ("register", "run"):
        sub.add_parser(a).add_argument("--approve", required=True)
    sp = sub.add_parser("propose")
    sp.add_argument("job", choices=r.JOBS)
    sp.add_argument("--seconds", type=int)
    sp.add_argument("--recover", action="store_true")
    args = cli.parse_args()
    if args.action == "status":
        return status()
    with exclusive(run_path() / "run.lock"):
        if args.action == "propose":
            p, _ = r.propose(args.job, args.seconds, args.recover)
            return book.ensure(item(c.folder() / "plans", p["identity"]), p)
        if args.action == "run":
            return execute(args.approve)
        with exclusive(artifact_home() / "compute.lock"):
            if args.action == "settle":
                r.read_window()
                return r.finish(entries()[-1]["id"])
            return r.preflight(args.action, getattr(args, "approve", None))


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True, allow_nan=False))
