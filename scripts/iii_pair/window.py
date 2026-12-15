"""Time, source and custody checks specific to the two authorized successors."""

from collections import Counter
from pathlib import Path
from time import time

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import admit_time, budget, entries, require_completed
from cahokia.iii.admission import item, qualification_receipt, run_path, stored_review
from cahokia.iii.artifacts import read_json, sign, check, sha, space, root
from cahokia.iii.config import Config
from cahokia.iii.corpus import Corpus, preparation
from cahokia.iii.custody import USE
from cahokia.iii.protocol import gates
from cahokia.iii.provenance import validate_run, clean_revision, lineage
from cahokia.iii.snapshots import head, inspect, rotation_growth
from scripts.iii_foundation.diagnostic import results
from .exposure import ARMS, BASE, END, reconcile, validate

WINDOW = "76f0381a509c3c8ff0166269bda16b21cefd32afc93f6d86adb091ace8f37358"
SCIENCE = "8bd371873594ec870e25f752f208141303b05fa114036cd5d2f7956e5fddc717"
BINDING = "f39f587d4dae2629da6e8aca941ba6031480bcd649bd53577104cb98aa95f60d"
TRAIN = "iii-train"
CPU = "iii-audit"
REVIEW = "iii-pair-evaluation"
ALLOWED = {
    "prepare": 300,
    "echo": 180,
    "confidence": 180,
    "context": 300,
    "pointer": 120,
    "geometry": 180,
    "practice": 300,
    "compare": 300,
    "audit": 480,
    "depth": 600,
    **{f"{kind}-{arm}": 600 for arm in ARMS for kind in ("science", "binding")},
    **{arm: 5400 for arm in ARMS},
}


def directory():
    folder = artifact_home() / "iii" / "matched-foundation"
    if folder.resolve() != folder:
        raise ValueError("redirected experiment")
    return folder


def phase(job):
    if job not in ALLOWED:
        raise ValueError("unknown experiment")
    return TRAIN if job in ARMS else CPU if job in ("prepare", "audit") else REVIEW


def source():
    base = Path(__file__).resolve().parent.parent
    return {
        p.relative_to(base).as_posix(): sha(p)
        for group in ("iii_foundation", "iii_pair", "iii_analysis")
        for p in sorted((base / group).glob("*.py"))
    }


def decision(row):
    path = directory()
    spent = check(read_json(path / "tickets" / f"{row}.json"))
    plan = check(read_json(item(path / "plans", spent["decision"])), spent["decision"])
    if plan["window"] != WINDOW or plan["budget"]["tail"] + 1 != row or spent["ledger"] != row:
        raise ValueError("incorrect decision custody")
    return plan


def outcome(job):
    path = directory()
    obj = check(read_json(path / "completed" / f"{job}.json"))
    plan = decision(obj["ledger"])
    row = require_completed(obj["ledger"], phase(job))
    if (
        plan["job"] != job
        or obj["decision"] != plan["identity"]
        or row["seconds"] > plan["seconds"]
        or row["seconds"] != obj["seconds"]
        or row["finish_utc"] != obj["finished"]
    ):
        raise ValueError("wrong or incomplete outcome")
    return obj


def balances(w, rows):
    n = w["boundary"]["tail"]
    if budget([r for r in rows if r["id"] <= n]) != w["boundary"]:
        raise ValueError("campaign prefix changed")
    used = Counter()
    attempts = Counter()
    ids = {a: {} for a in ARMS}
    for row in rows:
        if row["id"] <= n:
            continue
        plan = decision(row["id"])
        job = plan["job"]
        if row["phase"] != phase(job) or row["finish_utc"] is None:
            raise ValueError("unmatched or open ledger row")
        cost = row["seconds"]
        used["all"] += cost
        attempts[job] += 1
        if row["phase"] == TRAIN:
            ids[job][row["id"]] = plan["identity"]
            used[job] += cost
            for f in (directory() / job / "periodic").glob(f'{row["id"]}-*.json'):
                used["eval"] += check(read_json(f))["seconds"]
        elif row["phase"] == REVIEW:
            used["eval"] += cost
    return used, attempts, ids


def allowance(w, job, used, now):
    left = min(w["compute"] - used["all"], w["reserve_at"] - now)
    cap = ALLOWED[job]
    if job in ARMS:
        cap = min(cap, w["arm_seconds"] - used[job])
    if phase(job) == REVIEW:
        cap = min(cap, w["evaluation"] - used["eval"])
    if left < cap or cap < 30:
        raise PermissionError("insufficient time for operation and protected reserve")
    if job == "control" and (left < cap + 5400 + 2400 or w["evaluation"] - used["eval"] < 2400):
        raise PermissionError("cannot budget both arms and reviews")
    return int(cap)


def production(cfg, w):
    home = run_path()
    status = read_json(home / "status.json")
    if status["state"] != "complete" or status["result"] != SCIENCE or (home / USE).exists():
        raise ValueError("changed production status or custody")
    run = validate_run(cfg, read_json(home / "lineage.json"))
    qualification_receipt(run)
    pin = home / "pins" / "foundation-band"
    parent = inspect(pin, cfg, run, expected=w["checkpoint"])
    if (
        inspect(head(home / "checkpoints"), cfg, run, expected=w["checkpoint"]) != parent
        or parent["update"] != BASE
        or parent["progress"]["cursor"]["stage"] != 0
    ):
        raise ValueError("changed production head")
    return run, parent


def branch(production, arm, experiment, inputs):
    if arm not in ARMS or "experiment" in production:
        raise ValueError("unexpected treatment")
    fields = dict(check(production))
    ancestor = fields.pop("identity")
    return sign(
        dict(
            fields,
            experiment=dict(
                window=WINDOW,
                origin=ancestor,
                arm=arm,
                exposure=check(experiment)["identity"],
                parent=experiment["parent"],
                sources=inputs,
            ),
        )
    )


def trial():
    receipt = outcome("prepare")
    return validate(
        check(read_json(item(directory() / "evidence", receipt["result"])), receipt["result"])
    )


def room(cfg):
    # Both complete arm inventories, two future production rolls and 512 MiB evidence.
    # At later admissions the actual existing bytes already count in space().
    growth = rotation_growth(cfg, run_path() / "checkpoints", new_pin=True) + 512 * 2**20
    for arm in ARMS:
        rolls = directory() / arm / "checkpoints"
        growth += rotation_growth(
            cfg, rolls, new_pin=not (directory() / arm / "pins" / "endpoint").exists()
        )
    space(growth)
    return growth


def proposal(job):
    from .reviews import scope_for

    path = directory()
    w = check(read_json(path / "window.json"), WINDOW)
    if (path / "completed" / f"{job}.json").exists():
        raise PermissionError("completed operation cannot be repeated")
    revision = clean_revision()
    used, attempts, ids = balances(w, entries())
    seconds = allowance(w, job, used, time())
    current = admit_time(phase(job).removeprefix("iii-"), seconds)
    if (
        job == "control"
        and current["broad_remaining_seconds"] < seconds + 5400
        or current["other_remaining_seconds"] < 2400
        and job in ARMS
    ):
        raise PermissionError("insufficient campaign allowance")
    cfg = Config.load()
    production_run, parent = production(cfg, w)
    growth = room(cfg)
    dataset = production_run["data_name"]
    corpus = Corpus(root("data", dataset), production_run["data"])
    if lineage(cfg, dataset, corpus, production_run["targets"]) != production_run:
        raise ValueError("changed training lineage")
    inputs = source()
    arm = job if job in ARMS else job.partition("-")[2]
    run = production_run
    state = parent
    exposure = None
    if job == "prepare":
        science = stored_review(production_run, SCIENCE)
        binding = results(run_path() / "supplements" / "iii-binding-v1" / "foundation-band")
        stats = binding["conditions"]["familiar"]["marker"]
        if (
            science["binding"]["checkpoint"] != parent["identity"]
            or not gates(science, 0)["passed"]
            or binding["outcome"]["result"] != BINDING
            or binding["outcome"]["tensors"] != parent["tensors"]
            or stats["binary"] != 256
            or 10 * stats["duplicate"] < stats["binary"]
        ):
            raise PermissionError("unverified triage or review")
    else:
        exposure = trial()
        if exposure["parent"] != parent["identity"]:
            raise ValueError("changed foundation parent")
    if arm:
        base = path / arm
        if arm == "paired":
            other = outcome("control")
            if decision(other["ledger"])["scripts"] != inputs:
                raise ValueError("different executable definitions")
        run = branch(production_run, arm, exposure, inputs)
        if (base / "lineage.json").exists():
            check(read_json(base / "lineage.json"), run["identity"])
        current_roll = head(base / "checkpoints")
        if current_roll is not None:
            state = inspect(current_roll, cfg, run)
        progress = reconcile(
            base, arm, exposure["order"], cfg, production_run, parent, run, state, ids[arm]
        )
        if job in ARMS:
            if progress.update >= END:
                raise PermissionError("no remaining applications")
            prior = [decision(i) for i in ids[arm]]
            if sum(p["start"] < progress.update for p in prior) > 1:
                raise PermissionError("recovery already spent")
            if progress.update > BASE and any(p["start"] > BASE for p in prior):
                raise PermissionError("recovery already spent")
        else:
            if (
                progress.update != END
                or outcome(arm)["result"] != state["identity"]
                or inspect(base / "pins" / "endpoint", cfg, run, expected=state["identity"])
                != state
            ):
                raise ValueError("missing verified endpoint")
    scope = scope_for(job, cfg, corpus)
    plan = sign(
        dict(
            window=WINDOW,
            job=job,
            phase=phase(job),
            seconds=seconds,
            revision=revision,
            scripts=inputs,
            destination=f"matched-foundation/{job}",
            parent=parent["identity"],
            start=state["update"],
            state=state["identity"],
            tensors=state["tensors"],
            updates=END - state["update"] if job in ARMS else 0,
            run=run["identity"],
            exposure=exposure["identity"] if exposure else None,
            scope=scope,
            budget=current,
            used=dict(used),
            attempt=attempts[job] + 1,
            storage_growth=growth,
            science=SCIENCE,
            binding=BINDING,
            preparation=preparation(dataset, corpus),
        )
    )
    return plan, cfg, corpus, production_run, parent, run, state, exposure
