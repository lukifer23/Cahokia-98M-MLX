"""Admit exactly one III.3 operation under the operator's delegated inspection authority."""

import argparse
import json
import os
from time import time, monotonic

from cahokia.campaign import artifact_home, compute_session
from cahokia.iii.accounting import entries, exclusive, locked, budget
from cahokia.iii.admission import item, run_path
from cahokia.iii.artifacts import check, read_json, sign, storage, write_json
from cahokia.iii.device import activate, check_memory
from scripts.confluence import release as production
from scripts.confluence_analysis import interruption
from scripts.deliberation import runtime
from scripts.retention import book
from . import custody as c, policy, release, portable


def status():
    """Small, read-only status. In particular no inference, hashing rolls or journal replay."""
    rows = entries()
    d = c.folder()
    path = d / "window.json"
    result = dict(
        registered=path.exists(),
        worker_lock_held=locked(run_path() / "run.lock"),
        compute_lock_held=locked(artifact_home() / "compute.lock"),
        budget=budget(rows),
        open_rows=[r["id"] for r in rows if not r["finish_utc"]],
        closed=False,
    )
    if rows and rows[-1]["id"] >= policy.TAIL:
        policy.history(rows)
        result["clock"] = policy.clock(rows, time())
    if path.exists():
        changed = d / release.AMENDMENT
        recovery = d / release.rebuild.REGISTRATION
        power = d / release.rebuild.POWER_REGISTRATION
        device = d / portable.DEVICE
        latest = d / portable.REGISTRATION
        w = check(
            read_json(
                next(p for p in (device, latest, power, recovery, changed, path) if p.exists())
            )
        )
        result.update(revision=w["revision"], window=w["identity"], deadline=w["deadline"])
        i = rows[-1]["id"]
        if i > policy.TAIL:
            result["latest"] = rows[-1]
            if (d / "tickets" / f"{i}.json").exists():
                p = release.ticket(i)
                result.update(
                    job=p["job"],
                    start=p["start"],
                    end=p["end"],
                    run=p["run"],
                    decision=p["identity"],
                )
                path = d / "progress" / f"{i}.json"
                if path.exists():
                    v = check(read_json(path))
                    if v["ledger"] != i or v["decision"] != p["identity"]:
                        raise ValueError("unbound progress")
                    result["worker"] = v
                receipt = d / "receipts" / f"{i}.json"
                if receipt.exists():
                    result["settled"] = check(read_json(receipt))["result"]
                    if p["job"] == "verify" and rows[-1]["outcome"] == "completed":
                        result["closed"] = release.evidence(i, p)["data"]["complete"] is True
    return result


class Monitor(runtime.Guard):
    """Retain observed power, pressure, thermal and allocation extrema for publication."""

    def __init__(self, folder, plan, deadline):
        self.portable = plan.get("supply") == portable.SUPPLY
        self.latest_sample = None
        self.readings = []
        self.allocations = []
        super().__init__(folder, plan, deadline)

    def check(self, memory=0, *, margin=0):
        # A failing sample is evidence too. Keep it distinct from successful samples
        # and propagate every guard exception without launching another batch.
        at = self.guard.last_at
        try:
            obs = (
                portable.monitor(self, memory, margin)
                if self.portable
                else super().check(memory, margin=margin)
            )
        finally:
            if self.guard.last_at != at:
                self.latest_sample = dict(
                    at=self.guard.last_at, memory=memory, **vars(self.guard.last)
                )
        if obs is not None:
            self.readings.append(dict(at=self.clock(), memory=memory, **obs))
        return obs

    def space(self):
        super().space()
        sample = storage()
        self.allocations.append(
            dict(
                at=self.clock(),
                allocated=sample["project_allocated_bytes"],
                free=sample["available_bytes"],
            )
        )


def preserved(x, b):
    sources = (
        x.incoming,
        x.comparator,
        x.control.parent,
        c.binding.control_source(x.control),
        x.parent,
    )
    if production.production() != (b.refs["parent"].run, b.refs["parent"].state) or any(
        check(read_json(s.pin / "state.json"), s.state["identity"]) != s.state for s in sources
    ):
        raise ValueError("changed original custody")


def execute(digest):
    planned = check(read_json(item(c.folder() / "plans", digest)), digest)
    p, x = release.propose(planned["job"], planned["seconds"], planned["recovery"] is not None)
    if planned != p:
        raise PermissionError("stale decision")
    t0 = monotonic()
    receipt = {}
    with compute_session(p["phase"], receipt=receipt) as available:
        i = receipt["ledger_row_id"]
        if i != p["budget"]["tail"] + 1:
            raise PermissionError("ledger changed during acquisition")
        base = dict(ledger=i, decision=digest)
        header = dict(**base, window=p["window"], approved_by=policy.DELEGATE, pid=os.getpid())
        write_json(x.folder / "tickets" / f"{i}.json", sign(header))
        limits = Monitor(x.folder, p, t0 + p["seconds"])
        progress = dict(
            applied=p["start"],
            durable=p["boundary"]["durable"],
            checkpoint=p["boundary"]["checkpoint"],
        )

        def show(phase, **values):
            for k in progress:
                if k in values:
                    progress[k] = values[k]
            body = dict(header, **progress)
            body.update(phase=phase, elapsed=monotonic() - t0, **values)
            write_json(x.folder / "progress" / f"{i}.json", sign(body), replace=True)

        def guard(margin=20):
            if time() + margin >= p["deadline"] - 10:
                raise TimeoutError("III.3 deadline")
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
                raise ValueError("different source, selector or corpus")
            device = activate()
            guard()
            from . import worker

            data = worker.execute(p, i, x, baseline, guard, limits, show)
            if release.read_window()["identity"] != p["window"]:
                raise ValueError("registered protocol changed")
            preserved(x, baseline)
            limits.space()
            show(
                "closure",
                applied=data["applied"],
                durable=data["durable"],
                checkpoint=data["checkpoint"],
            )
            data.update(device=device, memory=guard(15))
            obj = sign(
                c.wire(
                    dict(
                        **base,
                        job=p["job"],
                        data=data,
                        resources=limits.last_reading,
                        samples=limits.readings,
                        storage=limits.allocations,
                    )
                )
            )
            write_json(item(x.folder / "evidence", obj["identity"]), obj)
            write_json(
                x.folder / "measured" / f"{i}.json", sign(dict(**base, result=obj["identity"]))
            )
            guard(5)
        except BaseException as exc:
            write_json(
                x.folder / "failed" / f"{i}.json",
                sign(
                    dict(
                        **base,
                        error=type(exc).__name__,
                        detail=str(exc),
                        latest_sample=limits.latest_sample,
                        samples=limits.readings,
                        storage=limits.allocations,
                    )
                ),
            )
            raise
    return release.finish(i)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for a in (
        "status",
        "inspect",
        "correction",
        "settle",
        "power-scope",
        "portable-scope",
        "device-scope",
    ):
        sub.add_parser(a)
    for a in ("amend", "run", "authorize-power", "authorize-portable", "authorize-device"):
        sub.add_parser(a).add_argument("--approve", required=True)
    sp = sub.add_parser("propose")
    sp.add_argument("job", choices=policy.JOBS)
    sp.add_argument("--seconds", type=int)
    sp.add_argument("--recover", action="store_true")
    args = cli.parse_args()
    if args.action == "status":
        return status()
    with exclusive(run_path() / "run.lock"):
        if args.action == "propose":
            p, _ = release.propose(args.job, args.seconds, args.recover)
            return book.ensure(item(c.folder() / "plans", p["identity"]), p)
        if args.action == "run":
            return execute(args.approve)
        with exclusive(artifact_home() / "compute.lock"):
            if args.action == "settle":
                release.read_window()
                return release.finish(entries()[-1]["id"])
            return release.preflight(args.action, getattr(args, "approve", None))


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True, allow_nan=False))
