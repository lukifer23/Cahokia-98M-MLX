"""Foreground, one-decision matched jobs. Never update the production supervisor."""

import argparse
import json
from time import monotonic, time

from cahokia.campaign import compute_session
from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.accounting import exclusive, require_completed, entries, budget
from cahokia.iii.admission import item, run_path
from cahokia.iii.artifacts import read_json, sign, check, write_json
from cahokia.iii.config import fingerprint
from cahokia.iii.device import activate, check_memory
from cahokia.iii.limits import Limits
from cahokia.iii.manager import verify_chain
from cahokia.iii.provenance import binding, clean_revision
from cahokia.iii.snapshots import digests, head, restore
from cahokia.iii.state import verify_boundary

from .exposure import ARMS, BASE, freeze, reconcile
from .window import ALLOWED, WINDOW, directory, proposal, production, source


def execute(plan, cfg, corpus, prod, parent, run, state, exposure, row, limits, *, study=None):
    from .worker import train, next_probe, verify_rolls

    root = directory() if study is None else study.home()
    job = plan["job"]
    engine = DecimalEngine()
    limits.check(margin=15)
    if study is not None and job in ("prepare-routing", "report-routing", "prepare-fit", "prepare-triple", "report-triple", "prepare-probe"):
        return study.analyze(plan, cfg, corpus, prod, parent, run, state, exposure, row, limits)
    if job == "prepare":
        verify_chain(run_path(), parent, prod)
        result = freeze(cfg, corpus, engine, run_path(), parent, prod, limits.check)
        write_json(item(root / "evidence", result["identity"]), result)
        return dict(
            result=result["identity"],
            audit=result["audit"],
            cues=result["cues"],
            natural=result["natural"],
        )
    if job in ("audit", "compare"):
        from scripts.iii_analysis.study import analyze

        result = analyze(plan, cfg, corpus, prod, parent, engine, exposure, row, limits)
        write_json(item(root / "evidence", check(result)["identity"]), result)
        return dict(result=result["identity"], resources=limits.last_reading)
    device = activate()
    from cahokia.iii.training import Stepper, new_optimizer
    from cahokia.iii.model import CahokiaIII

    arm = run.get("experiment", {}).get("arm")
    base = root / arm if arm else root
    if study is not None and job.startswith("fit-"):
        base = study.endpoint_path(arm)
    if study is not None and job in ("choice-control", "display-control"):
        base = directory() / "control"
    initial = state["update"] == BASE
    lineage = prod if initial else run
    location = (
        run_path() / "pins" / "foundation-band" if initial else head(base / "checkpoints")
    )
    model = CahokiaIII(cfg)
    opt = new_optimizer(model)
    if restore(location, cfg, lineage, model, opt, state["identity"]) != state:
        raise ValueError("wrong restored checkpoint")
    p = verify_boundary(cfg, lineage, state)
    stepper = Stepper(model, opt)
    policy = exposure.get("policy") if arm in ("routing", "triple") else None
    proof = next_probe(stepper, corpus, engine, p, arm, run["targets"], policy)
    if proof != state["next"]:
        raise ArithmeticError("fresh process next-work mismatch")
    write_json(
        root / "restored" / f"{row}.json",
        sign(
            dict(
                ledger=row,
                decision=plan["identity"],
                state=state["identity"],
                tensors=state["tensors"],
                probe=proof,
            )
        ),
    )

    def guard():
        return check_memory(limits, 12)

    guard()
    if job in ARMS or (study is not None and job in ("routing", "triple")):
        final = train(base, plan, row, run, p, state, stepper, corpus, engine, exposure, limits)
        from .window import decision

        checked = decision if study is None else study.decision
        ids = {
            int(f.stem): checked(int(f.stem))["identity"]
            for f in (base / "steps").glob("*.jsonl")
        }
        reconcile(base, arm, exposure["order"], cfg, prod, parent, run, final, ids)
        result_id = final["identity"]
    else:
        from .reviews import evaluate_job

        if arm:
            verify_rolls(base, cfg, run, state)
        model.eval()
        context = dict(binding(run, state), decision=plan["identity"], ledger=row)
        if study is not None and job.startswith(("choice-", "fit-", "display-")):
            result = study.evaluate_choice(plan, model, corpus, engine, context, guard)
        else:
            result = evaluate_job(plan, model, corpus, engine, context, guard)
        if digests(model, opt) != state["tensors"]:
            raise ArithmeticError("evaluation mutated trained state")
        result_id = check(result)["identity"]
        write_json(item(root / "evidence", result_id), result)
    return dict(
        result=result_id,
        device=device,
        memory=guard(),
        restore=fingerprint(proof),
        resources=limits.last_reading,
    )


def run(approved, plan, *args, study=None):
    root = directory() if study is None else study.home()
    check(plan, approved)
    check(read_json(item(root / "plans", approved)), approved)
    w = check(read_json(directory() / "window.json"), WINDOW)
    deadline = plan["seconds"]
    if study is None:
        deadline = min(w["reserve_at"] - time(), deadline)
    if deadline < plan["seconds"]:
        raise TimeoutError("insufficient active time")
    limits = Limits(monotonic() + deadline)
    ticket = {}
    with compute_session(plan["phase"], receipt=ticket) as available:
        row = ticket["ledger_row_id"]
        if row != plan["budget"]["tail"] + 1 or available < plan["seconds"]:
            raise RuntimeError("campaign moved before admission")
        write_json(root / "tickets" / f"{row}.json", sign(dict(decision=approved, ledger=row)))
        try:
            result = execute(plan, *args, row, limits, study=study)
            current = source() if study is None else study.sources()
            if clean_revision() != plan["revision"] or current != plan["scripts"]:
                raise ValueError("executable source changed")
            production(args[0], w)
            limits.check(margin=2)
        except BaseException as exc:
            write_json(
                root / "failed" / f"{row}.json",
                sign(dict(decision=approved, error=type(exc).__name__, detail=str(exc))),
            )
            raise
    ledger = require_completed(row, plan["phase"])
    if ledger["seconds"] > plan["seconds"]:
        raise RuntimeError("attempt exceeded approved ceiling")
    outcome = sign(
        dict(
            ledger=row,
            seconds=ledger["seconds"],
            finished=ledger["finish_utc"],
            decision=approved,
            **result,
        )
    )
    write_json(root / "completed" / (plan["job"] + ".json"), outcome)
    return outcome


def status():
    root = directory()
    rows = entries()
    w = check(read_json(root / "window.json"), WINDOW)
    return dict(
        left=w["deadline"] - time(),
        budget=budget(rows),
        charges=[r for r in rows if r["id"] > w["boundary"]["tail"]],
        finished=sorted(p.stem for p in (root / "completed").glob("*.json")),
        arms={
            arm: check(read_json(root / arm / "status.json"))
            for arm in ARMS
            if (root / arm / "status.json").exists()
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("propose").add_argument("job", choices=ALLOWED)
    commands.add_parser("run").add_argument("--approve", required=True)
    args = cli.parse_args()
    root = directory()
    if args.command == "status":
        result = status()
    else:
        with exclusive(run_path() / "run.lock"):
            if args.command == "propose":
                result, *_ = proposal(args.job)
                file = item(root / "plans", result["identity"])
                if not file.exists():
                    write_json(file, result)
                check(read_json(file), result["identity"])
            else:
                plan = check(read_json(item(root / "plans", args.approve)), args.approve)
                result = run(args.approve, *proposal(plan["job"]))
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
