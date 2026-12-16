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
from cahokia.iii.artifacts import check, read_json, sha, sign, write_json
from cahokia.iii.limits import Limits
from cahokia.iii.provenance import clean_revision
from scripts.confluence import release

from .endpoint import matched, original_history
from . import interruption, reserves


@dataclass(frozen=True)
class Job:
    phase: str
    limit: int
    needs: tuple = ()


STUDIES = {
    "diagnose-corrected": Job("iii-confluence-analysis", 1500, ("verify-repair",)),
    "transfer-parent": Job("iii-confluence-analysis", 1200, ("verify-repair",)),
    "transfer-control": Job("iii-confluence-analysis", 1200, ("transfer-parent",)),
    "transfer-confluence": Job("iii-confluence-analysis", 1200, ("transfer-control",)),
    "transfer-corrected": Job(
        "iii-confluence-analysis", 1200, ("transfer-confluence",)
    ),
}
ELEMENTARY = {
    "promote-elementary": Job("iii-confluence-verify", 420, ("verify-repair",)),
    "train-elementary": Job("iii-train", 18000, ("promote-elementary",)),
    "review-elementary": Job("iii-confluence-review", 1020, ("promote-elementary",)),
}


def duration(name, requested=None):
    limit = JOBS[name].limit
    if requested is None:
        return limit
    if type(requested) is not int or (
        requested != limit
        and not (name == "train-elementary" and 180 <= requested <= limit)
    ):
        raise ValueError("invalid bounded duration")
    return requested


JOBS = {
    **ELEMENTARY,
    **STUDIES,
    "seal-repair": Job("iii-audit", 600, ("inspect-retention",)),
    "qualify-repair": Job("iii-qualify", 600, ("seal-repair",)),
    "train-repair": Job("iii-train", 5100, ("qualify-repair",)),
    "review-repair": Job("iii-confluence-review", 2100, ("train-repair",)),
    "verify-repair": Job("iii-confluence-verify", 660, ("review-repair",)),
    "inspect-retention": Job(
        "iii-confluence-analysis",
        1800,
        ("inspect-parent", "inspect-control", "inspect-confluence"),
    ),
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
    files = [
        base / "iii_confluence_report.py",
        *Path(__file__).parent.glob("*.py"),
        *(base / "confluence_next").glob("*.py"),
    ]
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
        or p["seconds"] != duration(p["job"], p["seconds"])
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


def history(rows, *, recover=False):
    return followups(rows, *original_history(rows), recover=recover)


def followups(rows, w, stop, original, *, recover=False):
    if recover != (rows[-1]["finish_utc"] is None):
        raise PermissionError("explicit recovery requires one abandoned followup")
    chain = dict(original=original)
    done = {}
    for r in rows:
        i = r["id"]
        if i <= stop:
            continue
        if not r["phase"].startswith("iii-"):
            from .custody import public_test

            chain[str(i)] = public_test(home(), rows, r, chain)
            continue
        p = ticket(i)
        name = p["job"]
        if (
            p["prior"] != chain
            or p["budget"] != budget(interruption.before(rows, r, p.get("recovery")))
            or p["phase"] != r["phase"]
            or p["deadline"] != w["deadline"]
            or (not r["finish_utc"] and not (recover and r == rows[-1]))
            or name in done
        ):
            raise ValueError("unreconciled followup history")
        if r["finish_utc"] is None:
            chain[str(i)] = interruption.witness(home(), r, p)["identity"]
        elif r["outcome"] == "interrupted" and i < rows[-1]["id"]:
            next_plan = ticket(i + 1)
            proof = next_plan.get("recovery")
            if (
                not proof
                or proof != interruption.witness(home(), proof["open_row"], p)
                or next_plan["job"] != name
            ):
                raise ValueError("unmatched interruption evidence")
            chain[str(i)] = proof["identity"]
        elif r["outcome"] == "failed":
            failed = check(read_json(home() / "failed" / f"{i}.json"))
            if failed["decision"] != p["identity"] or failed["ledger"] != i:
                raise ValueError("unmatched failed attempt")
            chain[str(i)] = failed["identity"]
        elif r["outcome"] == "completed":
            result = evidence(i)
            chain[str(i)] = result["identity"]
            if name in ("qualify-repair", "train-repair", "train-elementary"):
                fields = result["data"]
                if (
                    type(fields["paused"]) is not bool
                    or not p["start"] <= fields["applied"] <= p["end"]
                    or (not fields["paused"] and fields["applied"] != p["end"])
                ):
                    raise ValueError("invalid training closure")
                if fields["paused"]:
                    continue
            done[name] = i
        else:
            raise PermissionError("interruption requires authenticated recovery")
    return w, chain, done


def require_job(name, done):
    job = JOBS[name]
    if (
        name in done
        or not set(job.needs).issubset(done)
        or (name in ELEMENTARY and "review-elementary" in done)
    ):
        raise PermissionError("spent or missing followup result")
    return job


def proposal(name, *, recover=False, requested=None):
    rows = entries()
    w, chain, done = history(rows, recover=recover)
    job = require_job(name, done)
    seconds = duration(name, requested)
    actual = admit_time(job.phase.removeprefix("iii-"), seconds, recover=recover)
    if actual != budget(rows):
        raise RuntimeError("campaign changed")
    revision = clean_revision()
    refs, corpus, archive = matched()
    proof = None
    if recover:
        proof = interruption.witness(home(), rows[-1], ticket(rows[-1]["id"]))
        if proof["job"] != name:
            raise PermissionError("must reconcile the interrupted operation first")
    repair = name.endswith("-repair")
    extra = {}
    margin = 90
    if name in ELEMENTARY:
        from scripts.confluence_next import elementary

        margin = elementary.RESERVE[name]
        extra, allocation = elementary.parameters(name, refs, corpus, archive, done)
    elif repair:
        from scripts.confluence_next import admit

        margin = admit.RESERVE[name]
        extra, allocation = admit.parameters(
            name, refs["parent"], corpus, archive, done
        )
    elif name in STUDIES:
        from . import transfer

        extra, allocation = transfer.prepare(
            name, refs, corpus, DecimalEngine(), archive, done
        )
    else:
        allocation = reserves.reserve()
    room = release.measure(w, rows[:-1] if proof else rows, time(), seconds, margin)
    future = margin if repair or name in ELEMENTARY else 0
    if room["remaining"] < seconds + future + (proof["charge"] if proof else 0):
        raise TimeoutError("insufficient release balance for the operation and review")
    reserve = (
        allocation["production"]
        + allocation["evidence"]
        + allocation["active_growth"]
        + allocation.get("future_pin", 0)
    )
    if name == "inspect-retention":
        from .retention import inputs

        extra["retention"] = inputs(refs, corpus, DecimalEngine())[0]
    p = sign(
        dict(
            **extra,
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
            storage=allocation,
            budget=actual,
            recovery=proof,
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


def perform(plan, refs, corpus, archive, done, i, guard, limits):
    if plan["job"] in ELEMENTARY:
        from scripts.confluence_next import elementary

        return elementary.perform(plan, refs, corpus, archive, done, i, guard, limits)
    if plan["job"].endswith("-repair"):
        from scripts.confluence_next import admit

        return admit.perform(
            plan, refs, corpus, DecimalEngine(), archive, done, i, limits, guard
        )

    if plan["job"] in STUDIES:
        from . import transfer

        return transfer.run(
            plan, refs, corpus, DecimalEngine(), archive, done, i, guard
        )

    from .audit import audit

    if plan["job"] == "inspect-retention":
        from .retention import measure

        return measure(
            plan,
            refs,
            corpus,
            DecimalEngine(),
            archive,
            home(),
            i,
            guard,
            evidence(done["audit"])["data"],
            lambda name: evidence(done["inspect-" + name])["data"]["observations"],
        )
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
    plan, refs, corpus, archive, done = proposal(
        proposed["job"],
        recover=proposed.get("recovery") is not None,
        requested=proposed["seconds"],
    )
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
        deadline = monotonic() + plan["seconds"]
        if plan["job"] in ELEMENTARY:
            from scripts.confluence_next.stage_storage import StageLimits

            limits = StageLimits(deadline, plan["storage"])
        else:
            limits = Limits(deadline)

        def guard(margin=20):
            if time() + margin >= plan["deadline"]:
                raise TimeoutError("elapsed deadline")
            if device:
                from cahokia.iii.device import check_memory

                return check_memory(limits, margin)
            return limits.check(margin=margin)

        try:
            ledger = entries()
            if (
                ledger[-1]["id"] != i
                or budget(interruption.before(ledger, ledger[-1], plan["recovery"]))
                != plan["budget"]
            ):
                raise RuntimeError("admission ledger changed")
            if (
                available < plan["seconds"]
                or time() + plan["seconds"] >= plan["deadline"]
            ):
                raise TimeoutError("insufficient authorized time")
            device = None
            if (
                plan["job"] in STUDIES
                or plan["job"] in ELEMENTARY
                or plan["job"].startswith("inspect-")
                or (plan["job"].endswith("-repair") and plan["job"] != "seal-repair")
            ):
                from cahokia.iii.device import activate

                device = activate()
            guard()
            data = perform(plan, refs, corpus, archive, done, i, guard, limits)
            if (
                clean_revision() != plan["revision"]
                or sources() != plan["scripts"]
                or (
                    plan["job"].endswith("-repair")
                    and sha(Path(__file__).resolve().parents[2] / "docs/iii/REPAIR.md")
                    != plan["protocol"]
                )
                or (
                    plan["job"] in ELEMENTARY
                    and sha(
                        Path(__file__).resolve().parents[2] / "docs/iii/ELEMENTARY.md"
                    )
                    != plan["protocol"]
                )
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
    prepare = sub.add_parser("propose")
    prepare.add_argument("job", choices=JOBS)
    prepare.add_argument(
        "--seconds", type=int, help="bound an elementary training ticket"
    )
    prepare.add_argument(
        "--recover",
        action="store_true",
        help="bind and settle an abandoned followup heartbeat",
    )
    sub.add_parser("run").add_argument("--approve", required=True)
    sub.add_parser("status")
    sub.add_parser("storage")
    args = cli.parse_args()
    if args.action == "storage":
        from scripts.confluence_next import elementary, recipe, stage_storage
        from cahokia.iii.artifacts import storage

        out = dict(
            current=storage(),
            planned=stage_storage.allocation(
                recipe.config(), elementary.folder(), training=True
            ),
        )
    elif args.action == "status":
        out = release.status(
            check(read_json(release.home() / "window.json"), release.WINDOW)
        )
        from scripts.confluence_next import admit

        from scripts.confluence_next import elementary

        out["repair"] = admit.status()
        out["elementary"] = elementary.status()
        out["elementary"]["budget_only_seconds"] = elementary.available(out)
        out["followup_rows"] = sorted(
            int(p.stem) for p in (home() / "receipts").glob("*.json")
        )
    else:
        with exclusive(run_path() / "run.lock"):
            if args.action == "propose":
                out = proposal(args.job, recover=args.recover, requested=args.seconds)[
                    0
                ]
                path = item(home() / "plans", out["identity"])
                if not path.exists():
                    write_json(path, out)
                check(read_json(path), out["identity"])
            else:
                out = execute(args.approve)
    print(json.dumps(out, allow_nan=False, sort_keys=True))
