"""Use the matched-study lock, immutable parent revalidation, restore and ledger receipts."""

import argparse
import json
from pathlib import Path
from time import time

from cahokia.campaign import artifact_home
from cahokia.compute.decimal import DecimalEngine
from cahokia.iii.accounting import admit_time, budget, entries, exclusive, require_completed
from cahokia.iii.admission import item, run_path
from cahokia.iii.artifacts import check, read_json, root, sha, sign, space, write_json
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.corpus import Corpus
from cahokia.iii.provenance import binding, clean_revision, lineage
from cahokia.iii.snapshots import rotation_growth
from scripts.iii_pair import window
from scripts.iii_pair.__main__ import run
from scripts.iii_route import study
from scripts.iii_route.study import triple
from .data import VERSION
from .replay import REPORT, prepare

WINDOW = "563037d1302eb96e47d24725841fdd265c2d485f4e9bae9995037392ffe134f0"
PREFIX = "991701f6e27441a15ccb1f5b10cb3370f1896ce314cad6b689f74e54324f6e09"
DIAG = "iii-operand-probe"
TRAIN = "iii-aux-train"
FINAL = "iii-operand-review"
CAPS = {DIAG: 7200, TRAIN: 10800, FINAL: 3600}
JOBS = {
    "prepare-probe": (window.CPU, 300),
    "fit-parent": (DIAG, 1400),
    "fit-control": (DIAG, 1400),
    "fit-triple": (DIAG, 1400),
}


def home():
    path = artifact_home() / "iii" / VERSION
    if path.resolve() != path:
        raise ValueError("redirected experimental directory")
    return path


def sources():
    return {
        **study.sources(),
        **{"iii_probe/" + p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
    }


def endpoint_path(arm):
    return {
        None: run_path(),
        "control": window.directory() / "control",
        "triple": triple.home() / "triple",
    }[arm]


def used():
    paths = list(home().rglob("*"))
    if any(p.is_symlink() for p in paths):
        raise ValueError("redirected experiment")
    return sum(p.stat().st_blocks * 512 for p in paths)


def limits(rows, phase, seconds, deadline, now, allocated):
    spent = {p: 0.0 for p in CAPS}

    def category(key):
        return DIAG if key == window.CPU else key

    for r in rows:
        if r["id"] > 388:
            if r["finish_utc"] is None or r["seconds"] < 0:
                raise ValueError("unsettled charge")
            spent[category(r["phase"])] += r["seconds"]
    if phase:
        if not 0 < seconds or now + seconds + 30 >= deadline:
            raise TimeoutError("insufficient original wall window")
        spent[category(phase)] += seconds
    if (
        allocated > (512 << 20)
        or any(not 0 <= spent[p] <= CAPS[p] for p in CAPS)
        or sum(spent.values()) > 21600
    ):
        raise PermissionError("investigation ceiling")
    return spent


def receipt(job, registered=JOBS):
    obj = check(read_json(home() / "completed" / (job + ".json")))
    i = obj["ledger"]
    ticket = check(read_json(home() / "tickets" / f"{i}.json"))
    p = check(read_json(item(home() / "plans", ticket["decision"])), ticket["decision"])
    row = require_completed(i, p["phase"])
    body = check(read_json(item(home() / "evidence", obj["result"])), obj["result"])
    if (
        p["study"] != VERSION
        or p["job"] != job
        or p["window"] != WINDOW
        or p["report"] != REPORT
        or p["updates"] != 0
        or p["parent"] != study.PARENT
        or p["control"] != study.CONTROL
        or (p["phase"], p["seconds"]) != registered[job]
        or ticket["ledger"] != i
        or p["budget"]["tail"] != i - 1
        or p["identity"] != obj["decision"]
        or obj["finished"] != row["finish_utc"]
        or obj["seconds"] != row["seconds"]
        or row["seconds"] > p["seconds"]
        or body["scope"] != p["scope"]
        or body["binding"] != dict(p["binding"], ledger=i, decision=p["identity"])
    ):
        raise ValueError("unbound experiment")
    if job != "prepare-probe":
        w = check(read_json(home() / "restored" / f"{i}.json"))
        if (
            w["state"] != p["state"]
            or w["tensors"] != p["tensors"]
            or w["ledger"] != i
            or w["decision"] != p["identity"]
            or fingerprint(w["probe"]) != obj["restore"]
            or obj["restore"] != p["probe"]
        ):
            raise ValueError("missing exact restore evidence")
    return obj, p, body


def history(rows, registered=JOBS):
    if budget([r for r in rows if r["id"] <= 388])["digest"] != PREFIX:
        raise ValueError("wrong campaign ancestry")
    current = [r for r in rows if r["id"] > 388]
    if len(current) > len(registered):
        raise ValueError("unexpected later charge")
    chain = []
    for j, r in zip(registered, current):
        obj, p, body = receipt(j, registered)
        if (
            obj["ledger"] != r["id"]
            or p["prior"] != [x[0]["identity"] for x in chain]
            or p["budget"] != budget([a for a in rows if a["id"] < r["id"]])
        ):
            raise ValueError("changed decision order")
        chain.append((obj, p, body))
    return chain


def proposal(job, *, registered=JOBS, release=None):
    phase, seconds = registered[job]
    w = check(read_json(home() / "window.json"), WINDOW)
    current = admit_time(phase.removeprefix("iii-"), seconds)
    rows = entries()
    chain = history(rows, registered)
    revision = clean_revision()
    scripts = sources()
    if (
        list(registered).index(job) != len(chain)
        or (home() / "completed" / (job + ".json")).exists()
        or (
            release is None
            and any(p["revision"] != revision or p["scripts"] != scripts for _, p, _ in chain)
        )
        or current != budget(rows)
    ):
        raise PermissionError("unexpected job or source revision")
    cfg = Config.load()
    prod, parent, (control, baseline, _, _) = study.parent_and_control(cfg)
    corpus = Corpus(root("data", prod["data_name"]), prod["data"])
    if lineage(cfg, prod["data_name"], corpus, prod["targets"]) != prod:
        raise ValueError("registered corpus changed")
    before = check(read_json(endpoint_path("control") / "lineage.json"), control["run"])
    frozen = triple.evidence("prepare-triple")
    run_t = triple.successor(prod, frozen, triple.decision(383)["scripts"])
    inserted = triple.endpoint(cfg, prod, parent, run_t, frozen)
    archive = check(triple.evidence("report-triple"), REPORT)
    if inserted["identity"] != archive["checkpoint"] or baseline["identity"] != archive["baseline"]:
        raise ValueError("changed insertion or control")
    run_id, state = {
        "prepare-probe": (run_t, inserted),
        "fit-triple": (run_t, inserted),
        "fit-control": (before, baseline),
    }.get(job, (prod, parent))
    scope = dict(
        protocol=VERSION,
        primary=64,
        fit=96,
        depth=2,
        rank=32,
        seeds=[731, 967],
        steps=256,
        panel=chain[0][2]["digest"] if chain else None,
        deadline=w["deadline"],
        ceilings=CAPS,
    )
    if release is not None:
        scripts, scope = release(chain, scripts, scope, revision, job)
    reserve = rotation_growth(cfg, run_path() / "checkpoints", new_pin=True) + (512 << 20)
    space(reserve)
    limits(rows, phase, seconds, w["deadline"], time(), used() + (32 << 20))
    plan = sign(
        dict(
            job=job,
            study=VERSION,
            report=REPORT,
            window=WINDOW,
            revision=revision,
            scripts=scripts,
            parent=parent["identity"],
            control=baseline["identity"],
            insertion=inserted["identity"],
            state=state["identity"],
            tensors=state["tensors"],
            binding=binding(run_id, state),
            probe=fingerprint(state["next"]),
            exposure=frozen["identity"],
            scope=scope,
            budget=current,
            phase=phase,
            updates=0,
            seconds=seconds,
            destination=VERSION + "/" + job,
            reserve=reserve,
            prior=[x[0]["identity"] for x in chain],
        )
    )
    return plan, cfg, corpus, prod, parent, run_id, state, frozen


def analyze(plan, cfg, corpus, prod, parent, run, state, exposure, row, limits):
    if plan["job"] != "prepare-probe":
        raise ValueError("unexpected CPU job")
    body = prepare(
        cfg, corpus, DecimalEngine(), prod, parent, run, state, lambda: limits.check(margin=12)
    )
    evidence = sign(
        dict(
            body,
            scope=plan["scope"],
            binding=dict(plan["binding"], ledger=row, decision=plan["identity"]),
        )
    )
    write_json(item(home() / "evidence", evidence["identity"]), evidence)
    return dict(
        result=evidence["identity"],
        panel=body["digest"],
        inventory=body["inventory"],
        replay=body["replayed"],
        fixed=body["fixed"],
        changed=body["same_pair_changed_opcode"],
    )


def evaluate_choice(plan, model, corpus, engine, context, guard):
    from .probe import run

    panel = receipt("prepare-probe")[2]
    if panel["digest"] != plan["scope"]["panel"]:
        raise ValueError("unmatched frozen material")
    return run(plan, model, corpus.tokenizer, panel["specs"], context, guard)


def main(module):
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    actions.add_parser("propose").add_argument("job", choices=module.JOBS)
    actions.add_parser("run").add_argument("--approve", required=True)
    actions.add_parser("results")
    args = cli.parse_args()
    with exclusive(run_path() / "run.lock"):
        if args.action == "results":
            records = history(entries(), module.JOBS)
            result = dict(
                records=[r for r, _, _ in records], bytes=used(), budget=budget(entries())
            )
        elif args.action == "propose":
            result, *_ = module.proposal(args.job)
            file = item(home() / "plans", result["identity"])
            if not file.exists():
                write_json(file, result)
            check(read_json(file), result["identity"])
        else:
            plan = check(read_json(item(home() / "plans", args.approve)), args.approve)
            result = run(args.approve, *module.proposal(plan["job"]), study=module)
            receipt(plan["job"], module.JOBS)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
