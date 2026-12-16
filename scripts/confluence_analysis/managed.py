"""Extend the same operator window after the original Confluence review closes."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import monotonic, time

from cahokia.campaign import compute_session
from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.accounting import (
    admit_time,
    budget,
    entries,
    exclusive,
    require_completed,
)
from cahokia.iii.admission import item, run_path
from cahokia.iii.artifacts import check, read_json, sha, sign, space, write_json
from cahokia.iii.config import Config
from cahokia.iii.limits import Limits
from cahokia.iii.provenance import clean_revision
from cahokia.iii.snapshots import rotation_growth
from scripts.confluence import release

from .endpoint import matched, original_history


@dataclass(frozen=True)
class Job:
    phase: str
    limit: int
    needs: tuple = ()


JOBS = {
    "audit": Job("iii-audit", 660),
    "inspect-parent": Job("iii-confluence-analysis", 1500, ("audit",)),
    "inspect-control": Job("iii-confluence-analysis", 2400, ("audit",)),
    "inspect-confluence": Job("iii-confluence-analysis", 1500, ("audit",)),
}
VERSION = "confluence-followup-v1"


def home():
    path = release.home() / "followup"
    if path.resolve() != path:
        raise ValueError("redirected followup directory")
    return path


def sources():
    base = Path(__file__).resolve().parents[1]
    files = [base / "iii_confluence_report.py", *Path(__file__).parent.glob("*.py")]
    return {
        **release.sources(),
        **{p.relative_to(base).as_posix(): sha(p) for p in sorted(files)},
    }


def ticket(i):
    t = check(read_json(home() / "tickets" / f"{i}.json"))
    p = check(read_json(item(home() / "plans", t["decision"])), t["decision"])
    if (
        t["ledger"] != i
        or p["version"] != VERSION
        or p["window"] != release.WINDOW
        or p["budget"]["tail"] + 1 != i
        or p["job"] not in JOBS
        or p["phase"] != JOBS[p["job"]].phase
    ):
        raise ValueError("unmatched followup ticket")
    return p


def evidence(i):
    p = ticket(i)
    rec = check(read_json(home() / "receipts" / f"{i}.json"))
    row = require_completed(i, p["phase"])
    value = check(read_json(item(home() / "evidence", rec["result"])), rec["result"])
    if (
        rec["ledger"] != value["ledger"]
        or value["ledger"] != i
        or rec["decision"] != p["identity"]
        or value["decision"] != p["identity"]
        or rec["seconds"] != row["seconds"]
        or rec["finished"] != row["finish_utc"]
        or rec["seconds"] > p["seconds"]
        or value["job"] != p["job"]
    ):
        raise ValueError("inconsistent followup receipt")
    return value


def history(rows):
    w, stop, original = original_history(rows)
    chain = dict(original=original)
    done = {}
    for r in rows:
        i = r["id"]
        if i <= stop:
            continue
        p = ticket(i)
        name = p["job"]
        if (
            p["prior"] != chain
            or p["budget"] != budget([x for x in rows if x["id"] < i])
            or p["phase"] != r["phase"]
            or p["deadline"] != w["deadline"]
            or not r["finish_utc"]
            or name in done
        ):
            raise ValueError("unreconciled followup history")
        if r["outcome"] == "failed":
            failed = check(read_json(home() / "failed" / f"{i}.json"))
            if failed["decision"] != p["identity"] or failed["ledger"] != i:
                raise ValueError("unmatched failed attempt")
            chain[str(i)] = failed["identity"]
        elif r["outcome"] == "completed":
            result = evidence(i)
            chain[str(i)] = result["identity"]
            done[name] = i
        else:
            raise PermissionError("interruption requires authenticated recovery")
    return w, chain, done


def require_job(name, done):
    job = JOBS[name]
    if name in done or not set(job.needs).issubset(done):
        raise PermissionError("spent or missing followup result")
    return job


def proposal(name):
    rows = entries()
    w, chain, done = history(rows)
    job = require_job(name, done)
    seconds = job.limit
    if admit_time(job.phase.removeprefix("iii-"), seconds) != budget(rows):
        raise RuntimeError("campaign changed")
    revision = clean_revision()
    refs, corpus, archive = matched()
    room = release.measure(w, rows, time(), seconds, 90)
    # No new checkpoints are written for a diagnostic. Keep the original III rotation reserve.
    reserve = rotation_growth(
        Config.load(), run_path() / "checkpoints", new_pin=True
    ) + (128 << 20)
    space(reserve)
    p = sign(
        dict(
            version=VERSION,
            window=release.WINDOW,
            deadline=w["deadline"],
            prior=chain,
            revision=revision,
            scripts=sources(),
            job=name,
            phase=job.phase,
            seconds=seconds,
            reserve=reserve,
            budget=room["campaign"],
            data=corpus.receipt["identity"],
            tokenizer=corpus.receipt["files"]["tokenizer.json"],
            selector=archive["identity"],
            references={k: v.describe() for k, v in refs.items()},
            challenge=(
                evidence(done["audit"])["data"]["crossed"]["material"]
                if name.startswith("inspect-")
                else None
            ),
        )
    )
    return p, refs, corpus, archive, done


def perform(plan, refs, corpus, archive, done, i, guard):
    from .audit import audit

    if plan["job"].startswith("inspect-"):
        from .probe import measure

        return measure(
            plan,
            refs,
            corpus,
            DecimalEngine(),
            archive,
            evidence(done["audit"])["data"],
            home(),
            i,
            guard,
        )
    if plan["job"] != "audit":
        raise ValueError("unregistered operation")
    return audit(refs, corpus, DecimalEngine(), guard)


def execute(identity):
    proposed = check(read_json(item(home() / "plans", identity)), identity)
    plan, refs, corpus, archive, done = proposal(proposed["job"])
    if plan != proposed:
        raise ValueError("stale followup decision")
    handle = {}
    with compute_session(plan["phase"], receipt=handle) as available:
        i = handle["ledger_row_id"]
        if i != plan["budget"]["tail"] + 1:
            raise RuntimeError("ledger race")
        write_json(
            home() / "tickets" / f"{i}.json", sign(dict(ledger=i, decision=identity))
        )
        limits = Limits(monotonic() + plan["seconds"])

        def guard(margin=20):
            if time() + margin >= plan["deadline"]:
                raise TimeoutError("elapsed deadline")
            if device:
                from cahokia.iii.device import check_memory

                return check_memory(limits, margin)
            return limits.check(margin=margin)

        try:
            if (
                available < plan["seconds"]
                or time() + plan["seconds"] >= plan["deadline"]
            ):
                raise TimeoutError("insufficient authorized time")
            device = None
            if plan["job"].startswith("inspect-"):
                from cahokia.iii.device import activate

                device = activate()
            guard()
            data = perform(plan, refs, corpus, archive, done, i, guard)
            if (
                clean_revision() != plan["revision"]
                or sources() != plan["scripts"]
                or release.production() != (refs["parent"].run, refs["parent"].state)
            ):
                raise ValueError("source or rollback changed")
            usage = guard(6)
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
            write_json(item(home() / "evidence", result["identity"]), result)
            guard(2)
        except BaseException as exc:
            write_json(
                home() / "failed" / f"{i}.json",
                sign(
                    dict(
                        decision=identity,
                        ledger=i,
                        error=type(exc).__name__,
                        detail=str(exc),
                    )
                ),
            )
            raise
    entry = require_completed(i, plan["phase"])
    rec = sign(
        dict(
            ledger=i,
            decision=identity,
            result=result["identity"],
            seconds=entry["seconds"],
            finished=entry["finish_utc"],
        )
    )
    write_json(home() / "receipts" / f"{i}.json", rec)
    evidence(i)
    return rec


def main():
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("propose").add_argument("job", choices=JOBS)
    sub.add_parser("run").add_argument("--approve", required=True)
    sub.add_parser("status")
    args = cli.parse_args()
    if args.action == "status":
        out = release.status(
            check(read_json(release.home() / "window.json"), release.WINDOW)
        )
        out["followup_rows"] = sorted(
            int(p.stem) for p in (home() / "receipts").glob("*.json")
        )
    else:
        with exclusive(run_path() / "run.lock"):
            if args.action == "propose":
                out = proposal(args.job)[0]
                path = item(home() / "plans", out["identity"])
                if not path.exists():
                    write_json(path, out)
                check(read_json(path), out["identity"])
            else:
                out = execute(args.approve)
    print(json.dumps(out, allow_nan=False, sort_keys=True))
