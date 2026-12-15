"""Read-only paired fit diagnostic on the two already preserved routing-study endpoints."""

import argparse
import json
import sys

from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.accounting import admit_time, budget, entries, exclusive, require_completed
from cahokia.iii.admission import item, run_path
from cahokia.iii.artifacts import check, read_json, root, sign, space, write_json
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.corpus import Corpus
from cahokia.iii.protocol import TOKENS
from cahokia.iii.provenance import binding, clean_revision, lineage
from cahokia.iii.snapshots import rotation_growth
from scripts.iii_pair.__main__ import run as execute
from scripts.iii_pair import window
from . import study
from .fit_scores import compare, measure
from .transfer import assemble, SIZES, VERSION

PREFIX = "b1e9adba51c1dbbccf1680752616dcb972e647ae9b17b99f2a20282ae758ca6e"
REPORT = "2c0542ab7a5c70fe905d874f6c6eb73f6d563f0e58ebe511a0b498ab3ad16bfc"
JOBS = {"prepare-fit": 60, "fit-control": 260, "fit-routing": 260}
sources = study.sources


def home():
    return root("reports", VERSION)


def endpoint_path(arm):
    return {"control": window.directory() / "control", "routing": study.home() / "routing"}[arm]


def phase(job):
    if job not in JOBS:
        raise ValueError("unknown fit operation")
    return window.CPU if job == "prepare-fit" else window.REVIEW


def receipt(job):
    i = 379 + list(JOBS).index(job)
    record = check(read_json(home() / "completed" / (job + ".json")))
    ticket = check(read_json(home() / "tickets" / f"{i}.json"))
    plan = check(read_json(item(home() / "plans", ticket["decision"])), ticket["decision"])
    row = require_completed(i, phase(job))
    if (
        record["ledger"] != i
        or ticket["ledger"] != i
        or plan["job"] != job
        or plan["budget"]["tail"] != i - 1
        or record["decision"] != plan["identity"]
        or plan["study"] != VERSION
        or plan["report"] != REPORT
        or plan["updates"] != 0
        or plan["phase"] != phase(job)
        or plan["seconds"] != JOBS[job]
        or record["seconds"] != row["seconds"]
        or record["seconds"] > JOBS[job]
        or record["finished"] != row["finish_utc"]
    ):
        raise ValueError("incorrect fit receipt")
    payload = check(read_json(item(home() / "evidence", record["result"])), record["result"])
    if job == "prepare-fit":
        if (
            payload["decision"] != plan["identity"]
            or payload["ledger"] != i
            or fingerprint(payload["panel"]) != payload["digest"]
        ):
            raise ValueError("wrong fit manifest")
    else:
        witness = check(read_json(home() / "restored" / f"{i}.json"))
        if (
            payload["scope"] != plan["scope"]
            or payload["binding"] != dict(plan["binding"], ledger=i, decision=plan["identity"])
            or witness["state"] != plan["state"]
            or witness["tensors"] != plan["tensors"]
            or witness["ledger"] != i
            or witness["decision"] != plan["identity"]
            or fingerprint(witness["probe"]) != plan["probe"]
            or record["restore"] != plan["probe"]
        ):
            raise ValueError("unmatched fit evaluation")
    return record, plan, payload


def check_prefix(rows, done):
    if budget([r for r in rows if r["id"] <= 378])["digest"] != PREFIX:
        raise ValueError("changed campaign ancestry")
    if [r["id"] for r in rows if r["id"] > 378] != list(range(379, 379 + done)):
        raise PermissionError("single-use fit sequence only")


def proposal(job):
    cfg = Config.load()
    revision = clean_revision()
    current = admit_time(phase(job).removeprefix("iii-"), JOBS[job])
    n = list(JOBS).index(job)
    check_prefix(entries(), n)
    prior = [receipt(j) for j in list(JOBS)[:n]]
    scripts = sources()
    if (
        any(p["revision"] != revision or p["scripts"] != scripts for _, p, _ in prior)
        or (home() / "completed" / (job + ".json")).exists()
        or sum(JOBS.values()) > 600
        or min(current["remaining_seconds"], current["other_remaining_seconds"])
        < sum(list(JOBS.values())[n:])
    ):
        raise PermissionError("changed fit release, spent decision or insufficient allowance")
    archive = check(study.evidence("report-routing"), REPORT)
    prod, parent, (control, baseline, _, _) = study.parent_and_control(cfg)
    corpus = Corpus(root("data", prod["data_name"]), prod["data"])
    if lineage(cfg, prod["data_name"], corpus, prod["targets"]) != prod:
        raise ValueError("corpus mismatch")
    frozen = study.evidence("prepare-routing")
    successor = study.successor(prod, frozen, study.decision(373)["scripts"])
    candidate = study.endpoint(cfg, prod, parent, successor, frozen)
    before = check(read_json(endpoint_path("control") / "lineage.json"), control["run"])
    if (
        baseline["identity"] != archive["baseline"]
        or candidate["identity"] != archive["checkpoint"]
        or baseline["update"] != candidate["update"]
        or candidate["update"] != 28247
    ):
        raise ValueError("failed endpoint authentication")
    reserve = rotation_growth(cfg, run_path() / "checkpoints", new_pin=True) + (128 << 20)
    space(reserve)
    run, state = {
        "prepare-fit": (prod, parent),
        "fit-control": (before, baseline),
        "fit-routing": (successor, candidate),
    }[job]
    scope = dict(
        sizes=SIZES,
        depth=2,
        limit=TOKENS,
        presentations=2304,
        panel=prior[0][2]["digest"] if prior else None,
    )
    if n == 2 and scope != prior[1][1]["scope"]:
        raise ValueError("different control panel")
    plan = sign(
        dict(
            job=job,
            study=VERSION,
            report=REPORT,
            revision=revision,
            scripts=scripts,
            parent=parent["identity"],
            control=baseline["identity"],
            routing=candidate["identity"],
            state=state["identity"],
            tensors=state["tensors"],
            binding=binding(run, state),
            probe=fingerprint(state["next"]),
            exposure=frozen["identity"],
            scope=scope,
            budget=current,
            phase=phase(job),
            updates=0,
            seconds=JOBS[job],
            destination=VERSION + "/" + job,
            reserve=reserve,
            prior=[r["identity"] for r, _, _ in prior],
        )
    )
    return plan, cfg, corpus, prod, parent, run, state, frozen


def analyze(plan, cfg, corpus, prod, parent, run, state, exposure, row, limits):
    if plan["job"] != "prepare-fit":
        raise ValueError("preparation only")
    panel = assemble(
        cfg,
        corpus.tokenizer,
        DecimalEngine(),
        parent,
        prod,
        exposure,
        lambda: limits.check(margin=8),
    )
    result = sign(
        dict(panel=panel, ledger=row, decision=plan["identity"], digest=fingerprint(panel))
    )
    write_json(item(home() / "evidence", result["identity"]), result)
    return dict(result=result["identity"], panel=result["digest"], sizes=SIZES)


def evaluate_choice(plan, model, corpus, engine, context, guard):
    panel = receipt("prepare-fit")[2]["panel"]
    if fingerprint(panel) != plan["scope"]["panel"]:
        raise ValueError("wrong frozen panel")
    result = measure(plan, panel, model, corpus.tokenizer, engine, context, guard)
    if plan["job"] == "fit-routing":
        comparison = compare(receipt("fit-control")[2], result, panel)
        guard()
        body = dict(check(result))
        body.pop("identity")
        return sign(dict(body, comparison=comparison))
    return result


def results():
    rows = [r for r in entries() if r["id"] <= 381]
    check_prefix(rows, 3)
    chain = [receipt(j) for j in JOBS]
    ids = [r["identity"] for r, _, _ in chain]
    for i, (_, p, _) in enumerate(chain):
        if (
            p["prior"] != ids[:i]
            or p["scripts"] != chain[0][1]["scripts"]
            or p["revision"] != chain[0][1]["revision"]
            or p["budget"] != budget([r for r in rows if r["id"] < 379 + i])
        ):
            raise ValueError("wrong predecessor")
    data, a, b = [v for _, _, v in chain]
    if (
        a["binding"]["checkpoint"] != study.CONTROL
        or b["binding"]["checkpoint"] != study.outcome("routing")["result"]
        or b["comparison"] != compare(a, b, data["panel"])
    ):
        raise ValueError("comparison mismatch")
    return dict(
        summary=b["comparison"],
        panel=data["digest"],
        outcomes=[r for r, _, _ in chain],
        budget=budget(rows),
        revision=chain[0][1]["revision"],
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("propose").add_argument("job", choices=JOBS)
    sub.add_parser("run").add_argument("--approve", required=True)
    sub.add_parser("results")
    args = cli.parse_args()
    with exclusive(run_path() / "run.lock"):
        if args.action == "propose":
            result, *_ = proposal(args.job)
            path = item(home() / "plans", result["identity"])
            if not path.exists():
                write_json(path, result)
            check(read_json(path), result["identity"])
        elif args.action == "run":
            plan = check(read_json(item(home() / "plans", args.approve)), args.approve)
            result = execute(args.approve, *proposal(plan["job"]), study=sys.modules[__name__])
        else:
            result = results()
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
