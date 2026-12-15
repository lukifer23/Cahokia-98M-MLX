"""One sequential routing successor, anchored to the closed foundation trial."""

from pathlib import Path

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import admit_time, budget, entries, require_completed
from cahokia.iii.admission import item, run_path
from cahokia.iii.artifacts import check, read_json, root, sha, sign, space, write_json
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.corpus import Corpus
from cahokia.iii.provenance import clean_revision, lineage, validate_run
from cahokia.iii.snapshots import inspect, rotation_growth
from scripts.iii_analysis.paired import credentials
from scripts.iii_pair import window
from scripts.iii_pair.exposure import BASE, END, STEPS, reconcile
from scripts.iii_pair.reviews import scope_for
from scripts.iii_pair.worker import verify_rolls
from .practice import VERSION, freeze

BOUNDARY = "33df48f41e06e600b95664bb931986aec9687a64f5cc7a20cba73868bc96d906"
ARCHIVE = "598a0b2c6a36587de19f9644119d7a12dc14adb0cbe4fdd74dfd50302349e3e2"
PARENT = "f64a5434620e11fea73cc9c23779ea96e1134477c3d400f37c635c12ff06e9ec"
CONTROL = "7dbdc8530b77738baae81a748cebe9563a58784edbc91347199b8c77b90ac371"
JOBS = {
    "prepare-routing": 140,
    "routing": 5400,
    "science-routing": 510,
    "binding-routing": 420,
    "choice-control": 210,
    "choice-routing": 210,
    "report-routing": 120,
}


def home():
    base = artifact_home() / "iii" / VERSION
    if base.resolve() != base:
        raise ValueError("redirected study")
    return base


def sources():
    return {**window.source(), **{
        "iii_route/" + f.name: sha(f) for f in Path(__file__).parent.glob("*.py")
    }}


def phase(job):
    if job not in JOBS:
        raise ValueError("unknown operation")
    return {"prepare-routing": window.CPU, "routing": window.TRAIN}.get(job, window.REVIEW)


def decision(row):
    spent = check(read_json(home() / "tickets" / f"{row}.json"))
    p = check(read_json(item(home() / "plans", spent["decision"])), spent["decision"])
    if (spent["ledger"] != row or p["budget"]["tail"] + 1 != row
            or p["parent"] != PARENT or p["control"] != CONTROL or p["study"] != VERSION
            or p["seconds"] != JOBS[p["job"]] or p["phase"] != phase(p["job"])):
        raise ValueError("wrong routing decision")
    return p


def outcome(job):
    record = check(read_json(home() / "completed" / f"{job}.json"))
    i = record["ledger"]
    plan = decision(i)
    row = require_completed(i, phase(job))
    if (plan["identity"] != record["decision"] or plan["job"] != job
            or record["finished"] != row["finish_utc"]
            or record["seconds"] != row["seconds"] or row["seconds"] > plan["seconds"]):
        raise ValueError("unbound operation")
    return record


def evidence(job):
    result = outcome(job)["result"]
    return check(read_json(item(home() / "evidence", result)), result)


def history(rows):
    prefix = budget([r for r in rows if r["id"] <= 371])
    if prefix["digest"] != BOUNDARY:
        raise ValueError("unexpected ledger ancestry")
    done = {}
    review = 0.0
    for row in rows:
        if row["id"] <= 371:
            continue
        job = decision(row["id"])["job"]
        if job != list(JOBS)[len(done)] or outcome(job)["ledger"] != row["id"]:
            raise ValueError("out of sequence")
        done[job] = outcome(job)["identity"]
        if job == "routing":
            review += sum(check(read_json(p))["seconds"] for p in
                          (home() / job / "periodic").glob("*.json"))
        else:
            review += row["seconds"]
    if review > 1800:
        raise ValueError("review allowance exceeded")
    return done, review


def parent_and_control(cfg):
    old = {j: window.outcome(j)["identity"] for j in window.ALLOWED}
    if fingerprint(old) != ARCHIVE:
        raise ValueError("historical receipts differ")
    w = check(read_json(window.directory() / "window.json"), window.WINDOW)
    prod, parent = window.production(cfg, w)
    control = credentials("control", cfg, prod, parent, window.trial())
    plan, state = control[:2]
    if (parent["identity"] != PARENT or plan["start"] != BASE or plan["updates"] != STEPS
            or plan["tensors"] != parent["tensors"] or state["identity"] != CONTROL
            or plan["scripts"]["iii_foundation/scoring.py"] != sources()["iii_foundation/scoring.py"]):
        raise ValueError("unmatched control")
    return prod, parent, control


def successor(prod, frozen, scripts):
    body = dict(check(prod))
    origin = body.pop("identity")
    return sign(dict(body, experiment=dict(
        study=VERSION, arm="routing", origin=origin, parent=PARENT, control=CONTROL,
        sources=scripts, exposure=check(frozen)["identity"],
    )))


def endpoint(cfg, prod, parent, run, frozen):
    base = home() / "routing"
    plan = decision(outcome("routing")["ledger"])
    check(read_json(base / "lineage.json"), run["identity"])
    validate_run(cfg, run)
    if plan["run"] != run["identity"] or plan["exposure"] != frozen["identity"]:
        raise ValueError("wrong successor")
    state = inspect(base / "pins" / "endpoint", cfg, run, expected=outcome("routing")["result"])
    verify_rolls(base, cfg, run, state)
    p = reconcile(base, "routing", frozen["order"], cfg, prod, parent, run, state,
                  {state["ledger"]: plan["identity"]})
    if p.update != END:
        raise ValueError("incomplete exposure")
    return state


def proposal(job):
    revision = clean_revision()
    current = admit_time(phase(job).removeprefix("iii-"), JOBS[job])
    done, review = history(entries())
    remaining = list(JOBS)[len(done):]
    if not remaining or remaining[0] != job or (home() / "completed" / f"{job}.json").exists():
        raise PermissionError("outside single-use order")
    need = sum(JOBS[j] for j in remaining if j != "routing")
    if (review + need > 1800 or current["other_remaining_seconds"] < need
            or ("routing" in remaining and current["broad_remaining_seconds"] < JOBS["routing"])):
        raise PermissionError("insufficient room for complete review")
    cfg = Config.load()
    prod, parent, control = parent_and_control(cfg)
    scripts = sources()
    if done and decision(372)["scripts"] != scripts:
        raise ValueError("frozen executable changed")
    corpus = Corpus(root("data", prod["data_name"]), prod["data"])
    if lineage(cfg, prod["data_name"], corpus, prod["targets"]) != prod:
        raise ValueError("production data identity changed")
    growth = rotation_growth(cfg, run_path() / "checkpoints", new_pin=True) + (512 << 20)
    if "routing" in remaining:
        growth += rotation_growth(cfg, home() / "routing" / "checkpoints", new_pin=True)
        if (home() / "routing").exists():
            raise ValueError("existing trajectory")
    space(growth)
    run, state, frozen = prod, parent, None
    scope = dict(version=VERSION, archive=ARCHIVE)
    if job != "prepare-routing":
        frozen = evidence("prepare-routing")
        if frozen["control"] != window.trial()["identity"] or frozen["parent"] != PARENT:
            raise ValueError("wrong work source")
        run = successor(prod, frozen, scripts)
        if job != "routing":
            state = endpoint(cfg, prod, parent, run, frozen)
        if job == "choice-control":
            run = check(read_json(window.directory() / "control" / "lineage.json"),
                        control[0]["run"])
            state = control[1]
        if job.startswith("choice-"):
            scope = dict(panel=frozen["summary"]["panel"], depth=2, roots=120, presentations=960)
        elif job.startswith(("binding-", "science-")):
            scope = scope_for(job, cfg, corpus)
            old = window.outcome(job.split("-")[0] + "-control")
            if scope != window.decision(old["ledger"])["scope"]:
                raise ValueError("evaluator scope changed")
        elif job == "routing":
            scope = frozen["summary"]
    first = check(read_json(window.directory() / "control" / "first-movement.json"))
    if first["parent"] != PARENT:
        raise ValueError("invalid control cover")
    previous = window.outcome("compare")["result"]
    contrast = check(read_json(item(window.directory() / "evidence", previous)), previous)
    plan = sign(dict(
        study=VERSION, job=job, destination=f"{VERSION}/{job}", revision=revision,
        scripts=scripts, phase=phase(job), seconds=JOBS[job], parent=PARENT, control=CONTROL,
        run=run["identity"], state=state["identity"], tensors=state["tensors"],
        start=state["update"], updates=STEPS if job == "routing" else 0,
        first_tensors=first["tensors"], control_rate=contrast["comparison"]["training"]["control"]["synchronized_rate"],
        exposure=frozen["identity"] if frozen else None, scope=scope, spent=done,
        budget=current, review_used=review, storage_growth=growth,
    ))
    return plan, cfg, corpus, prod, parent, run, state, frozen


def analyze(plan, cfg, corpus, prod, parent, run, state, exposure, row, limits):
    from cahokia.compute.decimal import DecimalEngine
    from .report import compare

    engine = DecimalEngine()
    def guard():
        limits.check(margin=8)
    guard()
    if plan["job"] == "prepare-routing":
        result = freeze(cfg, corpus, engine, parent, prod, guard)
        detail = result["summary"]
    else:
        result = compare(cfg, prod, parent, run, state, corpus.tokenizer, engine, plan, row, guard)
        detail = result["gates"]
    write_json(item(home() / "evidence", result["identity"]), result)
    return dict(result=result["identity"], detail=detail)


def evaluate_choice(plan, model, corpus, engine, context, guard):
    from .report import measure

    return measure(plan, model, corpus.tokenizer, engine, context, guard)
