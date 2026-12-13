import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import traceback
import time
import uuid
from pathlib import Path
from threading import Event, Thread

from cahokia.campaign import STORAGE_CAP_GIB, BROAD_BUDGET_SECONDS, artifact_home, compute_session, previous_phase_seconds, utc_now


def run_path(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("invalid local run name")
    return artifact_home() / "runs" / "managed" / name


def atomic_json(path, value):
    scratch = path.with_name(f".{path.name}-{uuid.uuid4().hex}")
    try:
        scratch.write_text(json.dumps(value, indent=2) + "\n")
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text())


def status(name):
    path = run_path(name)
    record = read_json(path / "status.json")
    with (path / "run.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            record["worker_lock_held"] = True
        else:
            record["worker_lock_held"] = False
            if record["state"] in {"launching", "running"}:
                record["state"] = "interrupted"
    try:
        heartbeat = read_json(path / "heartbeat.json")
        if heartbeat["attempt"] == record["attempt"]:
            record["heartbeat"] = max(record["heartbeat"], heartbeat["utc"])
    except FileNotFoundError:
        pass
    return record


def request(name, action):
    path = run_path(name)
    current = status(name)
    if not current["worker_lock_held"]:
        raise RuntimeError("no active worker for this run")
    atomic_json(path / "request.json", {"attempt": current["attempt"], "action": action})
    return {"run": name, "requested": action, "attempt": current["attempt"]}


def stop_evidence(path, previous):
    if previous["state"] != "stopped" or previous.get("reason"):
        raise ValueError("reclassification applies only to legacy stops without a recorded reason")
    pending = read_json(path / "request.json") if (path / "request.json").exists() else None
    if pending and pending["attempt"] == previous["attempt"]:
        raise ValueError("an operator request exists for this attempt")
    return {"status": previous, "request": pending}


def admit_os_stop(name, attempt, evidence):
    """Bind the operator's independently corroborated shutdown finding to one legacy attempt."""
    path = run_path(name)
    with (path / "run.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = read_json(path / "status.json")
        if previous["attempt"] != attempt or not evidence.strip():
            raise ValueError("provide the exact stopped attempt and corroborating system evidence")
        receipt = {**stop_evidence(path, previous), "evidence": evidence, "utc": utc_now()}
        destination = path / f"{attempt}-os-stop.json"
        with destination.open("x") as out:
            print(json.dumps(receipt, indent=2), file=out)
    return receipt


def transition_context(path, config, transition):
    """Called with the managed run lock held. Preserve an immutable broad boundary."""
    from cahokia.training.checkpoint import verify_generation
    from cahokia.training.ii import RUN, validate_cursor
    from cahokia.training.milestones import pin_checkpoint

    if path.name != RUN or config["phase"] != "ii-broad":
        raise ValueError("only the current Cahokia II broad run can advance")
    previous = read_json(path / "status.json")
    if previous["state"] not in ("paused", "awaiting-corpus"):
        raise ValueError("context transition requires a released, paused broad worker")
    home = artifact_home()
    root = home / "checkpoints" / ("managed-" + RUN)
    generation = (root / "latest").read_text().strip()
    if not re.fullmatch(r"u[0-9]{12}-[0-9a-f]{32}", generation):
        raise ValueError("invalid latest generation")
    state = verify_generation(root / generation)
    validate_cursor(state)
    if (state["phase"] != config["phase"] or state["update"] != previous.get("update")
            or state["next_source_cursor"] <= 0 or not state["mastered"]):
        raise ValueError("last applied broad update is not a durable transition boundary")
    # Fail before publishing a stage change on shortage or incompatible data.
    from cahokia.data.context import context_plan, ii_windows
    from cahokia.data.stream import read_parts
    from cahokia.cli import GIB, storage_plan

    maximum = transition["maximum"]
    parts = read_parts(home / "data" / config["dataset_name"])
    if [part.digest for part in parts] != state["dataset_prefix_sha256"]:
        raise ValueError("transition corpus differs from last broad save")
    windows = ii_windows(parts, maximum)
    plan, used = context_plan(windows, transition["updates"], maximum, successor=True)
    if not plan or not used[maximum]:
        raise ValueError("schedule misses requested context")
    if not storage_plan(home, Path(__file__).resolve().parents[3], STORAGE_CAP_GIB * GIB,
                        15 * GIB, 2 * GIB + sum(p.stat().st_size for p in (root / generation).iterdir()))["fits"]:
        raise RuntimeError("insufficient headroom for retained broad pin and context rotation")
    archive = home / "milestones" / RUN
    base = archive / "broad-end"
    if not base.exists():
        pin_checkpoint(root, archive, "broad-end")
    if verify_generation(base) != state:
        raise ValueError("existing broad-end pin differs")
    atomic_json(path / "broad-config.json", config)
    updated = {**transition, "phase": "ii-context", "dataset_name": "broad-v1",
               "base_generation": str(base), "base_update": state["update"],
               "checkpoint_interval": config["checkpoint_interval"]}
    atomic_json(path / "config.json", updated)
    return updated


def refinement_limit(checkpoints, key):
    from cahokia.runtime.ii_window import allowance, spent_seconds
    latest = (checkpoints/"latest").read_text().strip()
    if not re.fullmatch(r"u[0-9]{12}-[0-9a-f]{32}", latest):
        raise ValueError("invalid II.1 checkpoint pointer")
    return allowance(key, read_json(checkpoints/latest/"state.json"), spent_seconds())


def launch(name, config=None, *, batch_size=None, transition=None, refinement=None, approval=None):
    path = run_path(name)
    if config is not None:
        path.mkdir(parents=True, exist_ok=False)
        atomic_json(path / "config.json", config)
    else:
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"managed run does not exist: {name}")
    with (path / "run.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"worker is already running: {name}") from exc
        if (path / "frozen.json").exists():
            raise RuntimeError("operator-frozen run, see frozen.json")
        config = read_json(path / "config.json")
        if config.get("phase") == "ii-broad" and transition is None:
            from cahokia.runtime import ii22
            checkpoints = artifact_home()/"checkpoints"/("managed-"+name)
            if refinement == ii22.WINDOW:
                ii22.authorize(approval, checkpoints)
            else:
                if approval or refinement=="d" or (checkpoints/"latest").read_text().startswith("u000000076804-"):
                    raise ValueError("II.1 is closed. Only the authorized II.2 screen is eligible")
                refinement_limit(checkpoints, refinement)
        elif refinement is not None or approval is not None:
            raise ValueError("refinement applies only to II broad training")
        if batch_size is not None:
            if config.get("phase") != "broad-pretraining" or not batch_size in (1, 2, 4):
                raise ValueError("batch regrouping is supported only for broad pretraining")
            sequences = config.get("batch_size", 1) * config["accumulation"]
            new_accumulation, remainder = divmod(sequences, batch_size)
            if remainder or not 1 <= new_accumulation <= 8 or batch_size * config["context"] > 8192:
                raise ValueError("candidate shape changes the number of independent sequences per update")
            config = {**config, "batch_size": batch_size, "accumulation": new_accumulation}
        if (path / "status.json").is_file():
            previous = read_json(path / "status.json")
            if previous["state"] == "stopped":
                receipt_path = path / (previous["attempt"] + "-os-stop.json")
                if not receipt_path.is_file():
                    raise RuntimeError("terminal stop; legacy records require independently confirmed OS shutdown")
                expected = stop_evidence(path, previous)
                receipt = read_json(receipt_path)
                if any(receipt[key] != value for key, value in expected.items()) or not receipt["evidence"]:
                    raise RuntimeError("OS shutdown admission differs from the stopped attempt")
            if previous["state"] in {"completed", "insufficient-reward"}:
                raise RuntimeError("run already reached a terminal state")
            if previous["state"] == "awaiting-corpus":
                from cahokia.data.stream import part_path

                with Path(previous["report"]).open() as report:
                    consumed_parts = len(json.loads(report.readline())["dataset_prefix_sha256"])
                base = artifact_home() / "data" / config["dataset_name"]
                if not part_path(base, consumed_parts).is_dir():
                    raise RuntimeError("publish the next corpus tranche before resuming")
            failure_streak = previous.get("failure_streak", 0)
            if previous["state"] in {"launching", "running"}:
                failure_streak += 1
            if failure_streak >= 3:
                raise RuntimeError("managed run reached three consecutive failed attempts; inspect its logs")
        else:
            failure_streak = 0
        if transition is not None:
            with compute_session("ii-context-admission"):
                config = transition_context(path, config, transition)
        if batch_size is not None:
            atomic_json(path / "config.json", config)
        attempt = uuid.uuid4().hex
        if refinement is not None:
            atomic_json(path / "refinement.json", dict(attempt=attempt, window=refinement, approval=approval))
        atomic_json(path / "status.json", {"attempt": attempt, "state": "launching", "heartbeat": utc_now(),
                                           "failure_streak": failure_streak})
        with (path / f"{attempt}.log").open("xb") as output:
            process = subprocess.Popen(
                [sys.executable, "-m", "cahokia.runtime.supervisor", name, attempt, str(lock.fileno())],
                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=(lock.fileno(),),
                cwd=Path(__file__).resolve().parents[3],
            )
    return {"run": name, "pid": process.pid, "attempt": attempt}


def review_window(elapsed, *, successor=False):
    # Cahokia II completed its early review at the first 2M text boundary.
    milestones = (86400, 172800, 259200, BROAD_BUDGET_SECONDS)
    if not successor:
        milestones = (3600, 21600, *milestones)
    # Charge startup and checkpoint latency in the ledger. Avoid sub-minute restart windows.
    for milestone in milestones[:-1]:
        if milestone - elapsed >= 60:
            return milestone - elapsed
    return milestones[-1] - elapsed


def worker(name, attempt, inherited_lock):
    os.fstat(inherited_lock)
    root = run_path(name)
    home = artifact_home()
    config = read_json(root / "config.json")
    phase = config.get("phase", "qualification")
    checkpoint_interval = config.pop("checkpoint_interval", 1200)
    dataset_name = config.pop("dataset_name", "fineweb-qualification-v1")
    if dataset_name not in {"fineweb-qualification-v1", "broad-v1"}:
        raise ValueError("invalid managed corpus")
    checkpoints = home / "checkpoints" / ("managed-" + name)
    failures = read_json(root / "status.json").get("failure_streak", 0)
    record = {"attempt": attempt, "pid": os.getpid(), "state": "running", "heartbeat": utc_now(),
              "failure_streak": failures}
    finish = Event()
    received_signal = None

    def on_signal(signum, frame):
        nonlocal received_signal
        received_signal = signal.Signals(signum).name

    def heartbeat():
        while not finish.wait(3):
            atomic_json(root / "heartbeat.json", {"attempt": attempt, "utc": utc_now()})

    def update(**values):
        record.update(values, heartbeat=utc_now())
        atomic_json(root / "status.json", record)

    def control(row):
        if row is not None:
            update(update=row["update"], loss=row["loss"], depth=row["depth"])
        try:
            pending = read_json(root / "request.json")
        except FileNotFoundError:
            pending = None
        if pending and pending["attempt"] == attempt:
            update(reason="operator-" + pending["action"])
            return pending["action"]
        if received_signal:
            reason = "external-signal-" + received_signal
            update(reason=reason)
            return reason
        return None

    def admit_checkpoint():
        plan = storage_plan(home, Path(__file__).resolve().parents[3], STORAGE_CAP_GIB * GIB, 15 * GIB, 2 * GIB)
        if not plan["fits"]:
            raise RuntimeError("checkpoint generation would exceed disk cap or reserve")

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, on_signal)
    ticker = Thread(target=heartbeat, daemon=True)
    ticker.start()
    update()
    try:
        from cahokia.cli import storage_plan
        from cahokia.runtime.resources import GIB, ResourceGuard
        from cahokia.training import qualify

        if phase not in {"ii-broad", "ii-context", "qualification", "broad-pretraining", "common-sft", "context-continuation", "supervised-control", "verifiable-reward"}:
            raise ValueError("invalid supervised phase")
        session = {"run": name, "attempt": attempt}
        with compute_session(f"managed-{phase}", receipt=session) as remaining:
            charged_start = time.monotonic()
            admit_checkpoint()
            if phase in ("broad-pretraining", "ii-broad") and not checkpoints.exists():
                from cahokia.data.audit import audit_dataset

                print(json.dumps({"corpus_audit": audit_dataset(home / "data" / dataset_name)}), flush=True)
            max_seconds = 900
            if phase in ("broad-pretraining", "ii-broad"):
                first = previous_phase_seconds("managed-broad-pretraining")
                second = previous_phase_seconds("managed-ii-broad")
                elapsed = second if phase == "ii-broad" else first
                max_seconds = min(review_window(elapsed, successor=phase == "ii-broad"),
                                  BROAD_BUDGET_SECONDS - first - second)
                if phase == "ii-broad":
                    from cahokia.runtime.ii_window import LIMITS, BASE
                    window = read_json(root / "refinement.json")
                    if window["attempt"] != attempt:
                        raise ValueError("unmatched refinement request")
                    key = window["window"]
                    from cahokia.runtime import ii22
                    if key==ii22.WINDOW:
                        digest, left = ii22.authorize(window["approval"],checkpoints)
                        max_seconds = min(max_seconds-60, remaining-60, left)
                        session.update(refinement_window=key, scheduled_broad_seconds=ii22.BROAD+ii22.SECONDS,
                                       approval=window["approval"],decision=digest)
                    else:
                        if key=="d":
                            raise ValueError("II.1 window D is closed")
                        max_seconds = min(max_seconds, refinement_limit(checkpoints, key))
                        session.update(refinement_window=key, scheduled_broad_seconds=BASE+LIMITS[key])
                    update(**{k: session[k] for k in ("refinement_window", "scheduled_broad_seconds")})
                if max_seconds < 60:
                    raise RuntimeError("broad pretraining has reached its active budget allocation")
            controls = {
                "checkpoint_root": checkpoints, "resume": checkpoints.exists(), "control": control,
                "guard": ResourceGuard(home, power_telemetry_only=phase in ("ii-broad", "ii-context")), "checkpoint_interval": checkpoint_interval,
                "admit_checkpoint": admit_checkpoint, "session": session,
            }
            if phase == "ii-broad":
                from cahokia.training.ii import fit, validate_plan

                validate_plan({**config, "dataset_name": dataset_name, "checkpoint_interval": checkpoint_interval})
                if key==ii22.WINDOW:
                    max_seconds -= time.monotonic()-charged_start
                report, outcome = fit(home / "data" / dataset_name, root, config=config,
                                      time_budget=min(max_seconds, remaining), **controls)
            elif phase in ("context-continuation", "ii-context"):
                from cahokia.training.context import continue_context

                elapsed = previous_phase_seconds("managed-context-continuation")
                allowance = 16 * 3600 - elapsed - previous_phase_seconds("managed-ii-context")
                if phase == "ii-context":
                    from cahokia.training.checkpoint import generations
                    controls["resume"] = any(int(p.name[1:13]) > config["base_update"]
                                             for p in generations(checkpoints))
                if allowance < 60:
                    raise RuntimeError("context continuation has reached its active budget allocation")
                report, outcome = continue_context(
                    home / "data" / dataset_name, Path(config["base_generation"]), root, run=name,
                    epochs_updates=config["updates"], maximum=config["maximum"],
                    cooldown_updates=config["cooldown_updates"], time_budget=min(allowance, remaining),
                    successor=phase == "ii-context", **controls,
                )
            elif phase == "verifiable-reward":
                from cahokia.training.policy import fit
                from cahokia.training.reward import RL_ACTIVE_SECONDS

                elapsed = previous_phase_seconds("managed-verifiable-reward")
                allowance = RL_ACTIVE_SECONDS - elapsed
                if allowance < 60:
                    raise RuntimeError("verifiable reward has reached its active budget allocation")
                report, outcome = fit(
                    Path(config["base_generation"]), Path(config["probe"]),
                    home / "data" / dataset_name / "tokenizer.json", root,
                    accepted_updates=config["updates"], prompt_budget=config["prompt_budget"],
                    time_budget=min(allowance, remaining), **controls,
                )
            elif phase in {"common-sft", "supervised-control"}:
                from cahokia.training.instructions import supervised_fit

                elapsed = previous_phase_seconds(f"managed-{phase}")
                allowance = (10 if phase == "common-sft" else 6) * 3600 - elapsed
                if allowance < 60:
                    raise RuntimeError("supervised training has reached its active budget allocation")
                if phase == "common-sft":
                    instruction_directory = config.get("instruction_directory", "instructions-v1")
                    if instruction_directory not in ("instructions-v1", "instructions-v2", "instructions-v3"):
                        raise ValueError("unknown common instruction corpus")
                else:
                    instruction_directory = "reward-control-v1"
                report, outcome = supervised_fit(
                    home / "data" / instruction_directory, home / "data" / dataset_name / "tokenizer.json",
                    Path(config["base_generation"]), root, epochs=config["epochs"], accumulation=config["accumulation"],
                    time_budget=min(allowance, remaining), phase=phase, **controls,
                )
            else:
                report, outcome = qualify(
                    home / "data" / dataset_name, root, **config, target=True,
                    time_budget=min(max_seconds, remaining), **controls,
                )
            update(state=outcome, report=str(report), failure_streak=0)
    except BaseException as exc:
        update(state="failed", error=str(exc), failure_streak=failures + 1)
        traceback.print_exc()
        raise
    finally:
        finish.set()
        ticker.join()


if __name__ == "__main__":
    worker(sys.argv[1], sys.argv[2], int(sys.argv[3]))
