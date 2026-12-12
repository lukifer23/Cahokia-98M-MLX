import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import traceback
import uuid
from pathlib import Path
from threading import Event, Thread

from cahokia.campaign import BROAD_BUDGET_SECONDS, artifact_home, compute_session, previous_phase_seconds, utc_now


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


def launch(name, config=None, *, batch_size=None):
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
        if batch_size is not None:
            atomic_json(path / "config.json", config)
        attempt = uuid.uuid4().hex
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


def review_window(elapsed):
    milestones = (3600, 21600, 86400, 172800, 259200, BROAD_BUDGET_SECONDS)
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
        plan = storage_plan(home, Path(__file__).resolve().parents[3], 20 * GIB, 15 * GIB, 2 * GIB)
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

        if phase not in {"ii-broad", "qualification", "broad-pretraining", "common-sft", "context-continuation", "supervised-control", "verifiable-reward"}:
            raise ValueError("invalid supervised phase")
        session = {"run": name, "attempt": attempt}
        with compute_session(f"managed-{phase}", receipt=session) as remaining:
            admit_checkpoint()
            if phase in ("broad-pretraining", "ii-broad") and not checkpoints.exists():
                from cahokia.data.audit import audit_dataset

                print(json.dumps({"corpus_audit": audit_dataset(home / "data" / dataset_name)}), flush=True)
            max_seconds = 900
            if phase in ("broad-pretraining", "ii-broad"):
                first = previous_phase_seconds("managed-broad-pretraining")
                second = previous_phase_seconds("managed-ii-broad")
                elapsed = second if phase == "ii-broad" else first
                max_seconds = min(review_window(elapsed), BROAD_BUDGET_SECONDS - first - second)
                if max_seconds < 60:
                    raise RuntimeError("broad pretraining has reached its active budget allocation")
            controls = {
                "checkpoint_root": checkpoints, "resume": checkpoints.exists(), "control": control,
                "guard": ResourceGuard(home, power_telemetry_only=phase == "ii-broad"), "checkpoint_interval": checkpoint_interval,
                "admit_checkpoint": admit_checkpoint, "session": session,
            }
            if phase == "ii-broad":
                from cahokia.training.ii import fit, validate_plan

                validate_plan({**config, "dataset_name": dataset_name, "checkpoint_interval": checkpoint_interval})
                report, outcome = fit(home / "data" / dataset_name, root, config=config,
                                      time_budget=min(max_seconds, remaining), **controls)
            elif phase == "context-continuation":
                from cahokia.training.context import continue_context

                elapsed = previous_phase_seconds("managed-context-continuation")
                allowance = 16 * 3600 - elapsed
                if allowance < 60:
                    raise RuntimeError("context continuation has reached its active budget allocation")
                report, outcome = continue_context(
                    home / "data" / dataset_name, Path(config["base_generation"]), root, run=name,
                    epochs_updates=config["updates"], maximum=config["maximum"],
                    cooldown_updates=config["cooldown_updates"], time_budget=min(allowance, remaining), **controls,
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
