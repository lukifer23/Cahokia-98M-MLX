"""Foreground supervisor. Each child obtains both compute locks and its own ledger entry."""

import json
import os
import signal
import subprocess
import sys

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import exclusive, locked

from .campaign import home, read, put, report


def route():
    """Only an authenticated worker may advance the cursor. These are dispatch hints."""
    root = home()
    head = root / "head.json"
    if not head.exists():
        return ["cahokia.iv.worker"]
    key = read(head)["current"]
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("invalid current identity")
    path = root / "rolls" / key / "state.json"
    if not path.is_file():
        # The actual worker independently verifies and, if needed, rolls back the tip.
        return ["cahokia.iv.worker"]
    try:
        state = read(path)
    except json.JSONDecodeError:
        print(
            "Damaged generation descriptor. Passing the head to the recovery verifier.", flush=True
        )
        return ["cahokia.iv.worker"]
    run = state["run"]
    if "pretrained" in run["reviews"]:
        terminal = root / "reviews" / "final.json"
        if terminal.exists():
            return ["cahokia.iv.export"] if not (root / "delivered.json").exists() else []
        if run["stage"] == "supervised" and state["next"] is None:
            return ["cahokia.iv.evaluate", "final"]
        return ["cahokia.iv.worker", "--supervised"]
    return ["cahokia.iv.worker"]


def supervise():
    root = home()
    os.umask(0o077)
    proc = None
    stopping = False

    def pause(sig, _):
        nonlocal stopping
        stopping = True
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGTERM)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, pause)
    with exclusive(root / "supervisor.lock"):
        if locked(artifact_home() / "compute.lock") or locked(root / "owner.lock"):
            raise RuntimeError("compute is already in use")
        task = route()
        transitions = 0
        try:
            while task and not stopping:
                budget = report()
                if min(budget["wall_remaining"], budget["remaining"]) < 120:
                    raise TimeoutError("campaign exhausted")
                transitions += 1
                if transitions > 32:
                    raise RuntimeError("unexpected transition loop")
                proc = subprocess.Popen([sys.executable, "-u", "-m", *task])
                put(
                    root / "supervisor.json",
                    dict(pid=os.getpid(), child=proc.pid, module=task, state="running"),
                )
                if stopping:
                    proc.send_signal(signal.SIGTERM)
                code = proc.wait()
                proc = None
                if stopping or code == 44:
                    return 0
                if code == 43 and task == ["cahokia.iv.worker"]:
                    progress = read(root / "status.json")
                    if progress["state"] != "review due":
                        raise ValueError("missing review boundary")
                    task = ["cahokia.iv.evaluate", progress["review"]]
                elif code == 42 and task[0] == "cahokia.iv.worker":
                    task = route()
                elif code == 0:
                    following = route()
                    if following == task:
                        raise RuntimeError("no durable transition")
                    task = following
                else:
                    raise SystemExit(
                        f"child exited {code}. Inspect the ledger and committed cursor."
                    )
            return 0
        finally:
            if proc is not None and proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                proc.wait()
            put(root / "supervisor.json", dict(pid=os.getpid(), child=None, state="stopped"))


if __name__ == "__main__":
    sys.exit(supervise())
