"""One inherited run lock, one ticket per window, no restart service."""

from contextlib import contextmanager
import fcntl
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, UTC, timedelta

from cahokia.campaign import utc_now, artifact_home

from .accounting import locked, exclusive, budget, entries
from .admission import run_path, item, read_plan, revalidate
from .artifacts import read_json, write_json, sign, check, space
from .config import canonical, fingerprint
from .snapshots import head


def show():
    path = run_path()
    current = (
        read_json(path / "status.json")
        if (path / "status.json").exists()
        else dict(state="uninitialized")
    )
    held = locked(path / "run.lock")
    current["worker_lock_held"] = held
    current["compute_lock_held"] = locked(artifact_home() / "compute.lock")
    rows = entries()
    current["budget"] = budget(rows)
    if current["state"] in ("starting", "active", "proof", "saving", "validating", "reviewing"):
        if not held:
            current["state"] = "interrupted"
        else:
            now = datetime.now(UTC)
            last = datetime.fromisoformat(current["utc"])
            current["progress_age_seconds"] = max(0.0, (now - last).total_seconds())
            if rows and rows[-1]["id"] == current.get("ledger"):
                heartbeat = datetime.fromisoformat(rows[-1]["start_utc"]) + timedelta(
                    seconds=rows[-1]["seconds"] or 0.0
                )
                current["heartbeat_age_seconds"] = max(0.0, (now - heartbeat).total_seconds())
            current["stale"] = (
                current["progress_age_seconds"] > 180
                or current.get("heartbeat_age_seconds", 0) > 60
            )
    try:
        roll = head(path / "checkpoints")
        if roll:
            state = check(read_json(roll / "state.json"))
            criterion = state["progress"]["qualified"]
            complete = False
            if (path / "qualified.json").exists():
                from .admission import qualification_receipt

                receipt = qualification_receipt(check(read_json(path / "lineage.json")))
                if not criterion or receipt["opening"] != state["progress"]["opening"]:
                    raise ValueError("qualification receipt and live opening count disagree")
                complete = True
            current.update(
                published=state["identity"],
                durable_update=state["update"],
                cursor=state["progress"]["cursor"],
                qualified=complete,
                opening_passed=criterion,
                confirmation_pending=criterion and not complete,
            )
    except (OSError, ValueError, KeyError):
        current["integrity_warning"] = "invalid generation pointer or state"
    return current


def pause():
    current = show()
    if not current["worker_lock_held"] or current["state"] not in (
        "starting",
        "active",
        "saving",
        "validating",
        "proof",
        "reviewing",
    ):
        raise RuntimeError("no active III worker")
    decision = current["decision"]
    path = item(run_path() / "requests", decision)
    if not path.exists():
        write_json(path, dict(decision=decision, utc=utc_now()))
    return dict(request="pause", decision=decision, at="optimizer boundary")


@contextmanager
def admitted(digest):
    """Spend a single-use ticket and hold its lock until the child inherits it."""
    plan = read_plan(digest)
    path = run_path()
    with exclusive(path / "run.lock") as lock:
        revalidate(plan)
        space(plan["growth"])
        started = time.monotonic()
        ticket = sign(
            dict(
                decision=digest,
                utc=utc_now(),
                started=started,
                deadline=started + plan["request"]["seconds"],
            )
        )
        approval = item(path / "authorizations", digest)
        write_json(approval, ticket)
        if plan["request"]["action"] == "final":
            from .custody import spend

            spend(path, plan, ticket)
        if not (path / "lineage.json").exists():
            write_json(path / "lineage.json", plan["run"])
        status = dict(
            utc=utc_now(),
            decision=digest,
            action=plan["request"]["action"],
            state="starting",
            applied=plan["start_update"],
            revision=plan["revision"],
        )
        write_json(path / "status.json", status, replace=True)
        yield lock


def launch(digest, *, foreground=False):
    with admitted(digest) as lock:
        command = [sys.executable, "-m", "cahokia.iii.worker", digest, str(lock.fileno()), "0"]
        log = item(run_path() / "diagnostics", digest).with_suffix(".log")
        log.parent.mkdir(exist_ok=True)
        with log.open("xb") as handle:
            worker = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                pass_fds=(lock.fileno(),),
                start_new_session=True,
            )
    if foreground:
        code = worker.wait()
        if code:
            raise RuntimeError(f"III worker exit {code}, inspect the private diagnostics")
        return show()
    return dict(decision=digest, pid=worker.pid, state="launched")


class Supervisor:
    def __init__(self, digest, fd, leg):
        self.root = run_path()
        if leg not in (0, 1) or not os.path.samestat(os.fstat(fd), os.stat(self.root / "run.lock")):
            raise RuntimeError("invalid managed worker owner")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.fd = fd
        self.leg = leg
        self.plan = read_plan(digest)
        self.request = self.plan["request"]
        self.kind = self.request["action"]
        self.digest = digest
        self.ticket = check(read_json(item(self.root / "authorizations", digest)))
        self.request_path = item(self.root / "requests", digest)
        self.status = read_json(self.root / "status.json")
        if (
            self.ticket["decision"] != digest
            or self.status["decision"] != digest
            or self.status["state"] != ("proof" if leg else "starting")
            or self.ticket["deadline"] != self.ticket["started"] + self.request["seconds"]
            or time.monotonic() < self.ticket["started"]
        ):
            raise ValueError("invalid or spent admission")
        self.stop = False

        def stop(*args):
            self.stop = True

        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, stop)
        # Irrevocable consumption also covers failed startups.
        write_json(
            item(self.root / f"leg-{leg}", digest),
            dict(utc=utc_now(), pid=os.getpid(), approval=self.ticket["identity"]),
        )

    def update(self, state, **fields):
        self.status.update(state=state, pid=os.getpid(), utc=utc_now(), leg=self.leg, **fields)
        write_json(self.root / "status.json", self.status, replace=True)

    @property
    def paused(self):
        return self.stop or self.request_path.exists()

    def restart(self):
        if self.leg != 0 or self.kind != "qualify":
            raise RuntimeError("only qualification has a fresh-process restore leg")
        self.update("proof")
        os.set_inheritable(self.fd, True)
        os.execv(
            sys.executable,
            [sys.executable, "-m", "cahokia.iii.worker", self.digest, str(self.fd), "1"],
        )


class Journal:
    """The checkpoint anchors the applied prefix. Preserve even an uncheckpointed tail."""

    def __init__(self, path, ledger, previous, decision):
        self.path = path / "steps" / f"{ledger}.jsonl"
        self.path.parent.mkdir(exist_ok=True)
        self.handle = self.path.open("xb")
        self.digest = previous
        self.decision = decision
        self.ledger = ledger

    def append(self, receipt):
        row = sign(
            dict(previous=self.digest, decision=self.decision, ledger=self.ledger, **receipt)
        )
        self.handle.write(canonical(row) + b"\n")
        self.handle.flush()
        self.digest = row["identity"]

    def sync(self):
        self.handle.flush()
        os.fsync(self.handle.fileno())
        return self.digest

    def close(self):
        self.handle.close()


def receipts(path, *, incomplete=False):
    import json

    with path.open("rb") as f:
        previous = None
        for line in f:
            if incomplete and not line.endswith(b"\n"):
                return
            row = check(json.loads(line))
            if previous is not None and (
                row["previous"] != previous["identity"] or row["update"] != previous["update"] + 1
            ):
                raise ValueError("broken applied update chain")
            yield row
            previous = row


def history(path, state, run):
    """Resolve the durable branch across all attempts, retaining abandoned tails for the report."""
    from collections import Counter

    records = {}
    attempted = Counter()
    steps = sorted((path / "steps").glob("*.jsonl"), key=lambda p: int(p.stem))
    for p in steps:
        for row in receipts(p, incomplete=True):
            if row["identity"] in records or row["ledger"] != int(p.stem):
                raise ValueError("duplicated or misplaced applied receipt")
            records[row["identity"]] = (
                row["previous"],
                row["update"],
                row["ledger"],
                row["decision"],
            )
            attempted.update(row["exposure"])
    start = fingerprint([run["identity"], 0])
    chain = state["chain"] if state else start
    step = state["update"] if state else 0
    committed = set()
    last = state["ledger"] if state else 0
    while step:
        if chain not in records:
            raise ValueError("missing applied prefix")
        prior, update, ledger, decision = records[chain]
        if (
            update != step
            or ledger > last
            or (
                step == state["update"]
                and (ledger, decision) != (state["ledger"], state["decision"])
            )
        ):
            raise ValueError("generation and update receipt disagree")
        committed.add(chain)
        chain, last, step = prior, ledger, step - 1
    if chain != start:
        raise ValueError("applied chain does not terminate at initialization")
    return steps, committed, attempted, len(records)


def verify_chain(path, state, run):
    from collections import Counter

    steps, committed, _, _ = history(path, state, run)
    counts = Counter()
    for path in steps:
        for row in receipts(path, incomplete=True):
            if row["identity"] not in committed:
                continue
            prefix = "opening/" if row["update"] <= state["progress"]["opening"] else ""
            counts.update({prefix + k: v for k, v in row["exposure"].items()})
    if counts != Counter(state["progress"]["exposure"]):
        raise ValueError("durable exposure disagrees with receipts")
