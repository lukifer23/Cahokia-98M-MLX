"""Single-use II.3 screen. Historical pins are immutable dependencies, never restore targets."""

import fcntl
import os
import signal
import sqlite3
import subprocess
import hashlib
import time
from contextlib import closing, contextmanager
from statistics import mean

from cahokia.campaign import (BROAD_BUDGET_SECONDS, STORAGE_CAP_GIB, artifact_home,
                               compute_session, previous_phase_seconds)
from cahokia.runtime import ii22
from cahokia.runtime.resources import GIB, ResourceGuard
from cahokia.runtime.supervisor import read_json, run_path, status

HOME = artifact_home()
ROOT = HOME/"runs/ii23-screen"
ROLL = ROOT/"rolling"
TRAIN = "managed-ii-broad"
REVIEW = "ii23-screen-evaluation"
BEFORE = 103810.65264920899
LIMIT = 600
COUNT = 512
AUDIT = ii22.ROOT/"docs/figures/ii23-audit.json"
PLAN = ii22.ROOT/"docs/training-plan.md"
PREFIX = "831c13e1f7ba84f118e5c961da6371b1eb1a9453be74554315c32ff1de2c9712"
SCOPE = "ii-2h frozen + II.3 late adapter only, superseding ii22-screen for weights only"


def immutable(path, data):
    """Publish a receipt without importing the MLX training package."""
    with path.open("xb") as f:
        f.write(ii22.canonical(data)+b"\n")
        f.flush()
        os.fsync(f.fileno())
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def history():
    with closing(sqlite3.connect(f"file:{HOME}/campaign.sqlite3?mode=ro",uri=True)) as db:
        return db.execute("select id,phase,start_utc,seconds,outcome from compute "
                          "where id>309 and phase in (?,?) and finish_utc is not null order by id",
                          (TRAIN,REVIEW)).fetchall()


def authenticate(row, phase):
    records = {r[0]:r[1:] for r in history()}
    entry = records.get(row["ledger_row_id"])
    if not entry or entry[:2]!=(phase,row["ledger_start_utc"]) or entry[-1]!="completed":
        raise ValueError("unclosed or substituted ledger row")


def policy(revision):
    audit = read_json(AUDIT)
    if audit["pairs"]["512"]["sha256"]!=PREFIX:
        raise ValueError("different II.3 pair prefix")
    evaluator = "src/cahokia/eval/ii22_review.py"
    calibrated = subprocess.check_output(["git","show","4b27881:"+evaluator],cwd=ii22.ROOT)
    if not (ii22.ROOT/evaluator).read_bytes().startswith(calibrated):
        raise ValueError("calibrated evaluation changed")
    return dict(scope=SCOPE, revision=revision, plan=ii22.sha(PLAN), evidence=ii22.sha(AUDIT),
                evaluator=hashlib.sha256(calibrated).hexdigest(),
                base=audit["ii-2h"]["identity"], predecessor=audit["ii22-screen"]["identity"],
                historical_text=301416448, historical_events=63984,
                model_text=298795008, model_events=61424, adapter_parameters=102912,
                pair_digest=PREFIX, training_seconds=LIMIT, evaluation_seconds=LIMIT,
                steps=COUNT, solver=16, optimizer="Adam .9/.95 bias corrected eps 1e-8 lr .001 warm 32 clip 1",
                recipe="ii23-first-divergence-v1", baseline_review=270, broad_origin=BEFORE)


def receipt(name, phase, spec):
    record = read_json(ROOT/f"{name}.json")
    authenticate(record,phase)
    if record["policy"]!=spec or record["task"]!=name or not record["verified"]:
        raise ValueError("incompatible screen evidence")
    return record


def authorization(spec):
    q = receipt("qualify",REVIEW,spec)
    if q["support"]!=read_json(AUDIT)["pairs"]["512"] or q["leakage"]!=0:
        raise ValueError("candidate qualification failed")
    return dict(policy=spec, qualification=ii22.sha(ROOT/"qualify.json"),
                decision="II.2 no-go, operator authorized one II.3 selective screen",
                approval="one proof update, then fresh-process continuation to the first cap")


def admission(task,spec,token):
    expected = authorization(spec)
    approval = ROOT/"operator.json"
    if (read_json(approval)!=expected or ii22.sha(approval)!=token or
            task not in ("proof","continue","review")):
        raise ValueError("missing or altered approval")
    prior = [r[0] for r in history() if r[1]==TRAIN]
    required = {"proof":[], "continue":["proof"], "review":["proof","continue"]}[task]
    sessions = [receipt(name,TRAIN,spec) for name in required]
    if prior!=[s["ledger_row_id"] for s in sessions] or any(s["approval"]!=token for s in sessions):
        raise ValueError("unplanned or repeated training admission")
    if task=="proof" and ROLL.exists():
        raise ValueError("a screen already exists")
    if sessions and (sessions[0]["steps"]!=1 or sessions[0]["stop"]!="restore-proof"):
        raise ValueError("not the first-update boundary")
    if task=="review" and (sessions[-1]["restored"]!=sessions[0]["generation"]
                           or sessions[-1]["stop"]!="step-limit" or sessions[-1]["steps"]!=COUNT):
        raise ValueError("incomplete qualification")
    return sessions


def storage():
    from cahokia.cli import storage_plan
    plan = storage_plan(HOME,ii22.ROOT,STORAGE_CAP_GIB*GIB,15*GIB,2*GIB)
    if not plan["fits"]:
        raise RuntimeError("checkpoint or physical reserve exhausted")
    return plan["project_allocated_bytes"]


def allowance(training):
    old = previous_phase_seconds(TRAIN)
    if abs(old-BEFORE-sum(r[3] for r in history() if r[1]==TRAIN))>1e-5:
        raise ValueError("unexpected broad accounting origin")
    if training:
        return min(LIMIT-(old-BEFORE),BROAD_BUDGET_SECONDS-old-previous_phase_seconds("managed-broad-pretraining"))
    return LIMIT-previous_phase_seconds(REVIEW)


@contextmanager
def session(task):
    training = task in ("proof","continue")
    phase = TRAIN if training else REVIEW
    with guarded_session(task, phase, training, ROOT, lambda: allowance(training), policy) as context:
        yield context


@contextmanager
def guarded_session(task, phase, training, root, available, registration):
    """Share the existing lock, guards, charging and durable publication across screens."""
    if status("cahokia-ii")["state"]!="paused" or available()<35:
        raise RuntimeError("closed or busy")
    revision = ii22.revision()
    record = dict(task=task, policy=registration(revision), resources=[])
    root.mkdir(exist_ok=True, parents=True)
    if (root/f"{task}.json").exists():
        raise FileExistsError(task)
    with (run_path("cahokia-ii")/"run.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with compute_session(phase,receipt=record) as remaining:
            started = time.monotonic()
            budget = min(remaining,available())
            record["available"] = budget
            guard = ResourceGuard(HOME,interval=5,power_telemetry_only=True)
            import mlx.core as mx
            if budget<35 or not mx.metal.is_available():
                raise RuntimeError("insufficient allowance or missing Metal")
            mx.set_default_device(mx.gpu)
            mx.set_cache_limit(2*GIB)
            record["allocated"] = storage()
            stop = []
            def request(signum, frame):
                stop.append(signum)
            if training:
                for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
                    signal.signal(sig,request)

            def check(*, boundary=False):
                sample,reason = guard.sample(mx.get_active_memory())
                if sample:
                    record["resources"].append(sample)
                if reason or mx.get_peak_memory()>11*GIB:
                    raise RuntimeError(reason or "memory guard")
                if time.monotonic()-started>=budget-25 or stop:
                    if boundary:
                        return "signal" if stop else "time-limit"
                    raise RuntimeError("stop requested or time reserve reached")
                return None

            check()
            yield record,check
            if ii22.revision()!=revision or time.monotonic()-started>=budget-3:
                raise RuntimeError("changed source or time exhausted")
            record.update(verified=True,peak=mx.get_peak_memory(),elapsed=time.monotonic()-started)
            immutable(root/f"{task}.json",record)
            print(task,record["ledger_row_id"],round(record["elapsed"],2),flush=True)


def latency(rows):
    """Warm up all three shapes. Compare complete equal-depth blocks including periodic saves."""
    if len(rows)<96 or len(rows)%32:
        return None
    def duration(block):
        if sorted(x["depth"] for x in block)!=[1]*8+[2]*16+[3]*8:
            raise ValueError("unmatched timing block")
        return mean(x["seconds"] for x in block)
    return duration(rows[-32:])/duration(rows[32:64])
