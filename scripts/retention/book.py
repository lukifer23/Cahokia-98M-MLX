"""One release, one-use decisions. Never settle an abandoned row outside compute_session."""

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from time import time

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import entries, budget, locked, require_completed
from cahokia.iii.admission import item, run_path
from cahokia.iii.artifacts import check, read_json, write_json, storage
from cahokia.iii.config import Config
from cahokia.iii.snapshots import head, rotation_growth
from scripts.confluence_analysis import interruption
from scripts.confluence_analysis.reserves import OVERHEAD
from scripts.confluence_next import recipe, stage_storage
from .custody import WINDOW, TAIL, START, DEADLINE, LIMIT, PREFIX, home, folder, original


@dataclass(frozen=True)
class Job:
    phase: str
    cap: int
    reserve: int
    needs: tuple = ()


TRAIN = ("qualify", "train")
JOBS = {
    "seal": Job("iii-audit", 480, 19000),
    "fork": Job("iii-confluence-review", 660, 18500, ("seal",)),
    "diagnose-cover": Job("iii-confluence-analysis", 240, 17800, ("fork",)),
    "qualify": Job("iii-qualify", 420, 17800, ("fork",)),
    "train": Job("iii-train", 17400, 3370, ("qualify",)),
    "review": Job("iii-confluence-review", 1260, 1990, ("train",)),
    "probe-candidate": Job("iii-confluence-analysis", 1080, 1050, ("review",)),
    "transfer-candidate": Job("iii-confluence-analysis", 900, 360, ("review",)),
    "probe-control": Job(
        "iii-confluence-analysis", 1080, 360, ("probe-candidate", "transfer-candidate")
    ),
    "transfer-control": Job(
        "iii-confluence-analysis", 900, 360, ("probe-candidate", "transfer-candidate")
    ),
    "contrast-candidate": Job(
        "iii-confluence-analysis", 600, 1350, ("probe-control", "transfer-control")
    ),
    "contrast-control": Job("iii-confluence-analysis", 600, 720, ("contrast-candidate",)),
    "runway": Job("iii-confluence-analysis", 600, 750, ("probe-control", "transfer-control")),
    "verify": Job("iii-confluence-verify", 660, 30, ("probe-candidate", "transfer-candidate")),
}


def duration(name, amount):
    cap = JOBS[name].cap
    if amount is None:
        return cap
    if type(amount) is not int or not 120 <= amount <= cap:
        raise ValueError("invalid ticket duration")
    return amount


def require(name, done):
    spec = JOBS[name]
    if "verify" in done or name in done or not set(spec.needs) <= set(done):
        raise PermissionError("operation spent or out of order")
    return spec


def measure(rows, now, seconds=0, reserve=0):
    before = [r for r in rows if r["id"] <= TAIL]
    if budget(before)["digest"] != PREFIX or not START <= now:
        raise PermissionError("wrong campaign or earlier clock")
    return dict(**charge(rows[len(before) :], now, seconds, reserve), campaign=budget(rows))


def charge(current, now, seconds=0, reserve=0):
    if (
        not isfinite(now)
        or now < START
        or any(type(v) is not int or v < 0 for v in (seconds, reserve))
    ):
        raise ValueError("invalid release clock")
    spent = 0.0
    for k, r in enumerate(current, 1):
        started = datetime.fromisoformat(r["start_utc"]).timestamp()
        end = datetime.fromisoformat(r["finish_utc"]).timestamp() if r["finish_utc"] else None
        cost = r["seconds"] if r["seconds"] is not None else 0.0
        if (
            r["id"] != TAIL + k
            or not START <= started < DEADLINE
            or end is not None
            and not started <= end <= DEADLINE
            or not isfinite(cost)
            or cost < 0
            or end is None
            and k != len(current)
        ):
            raise ValueError("invalid charged interval")
        spent += cost
    padding = 15 if current and current[-1]["finish_utc"] is None else 0
    if seconds and (
        spent + padding + seconds + reserve > LIMIT or now + seconds + reserve + 60 >= DEADLINE
    ):
        raise TimeoutError("insufficient release balance including closing reserve")
    return dict(
        active=spent,
        remaining=LIMIT - spent,
        elapsed_left=DEADLINE - now,
        open_rows=[r["id"] for r in current if not r["finish_utc"]],
        recovery_charge=padding,
    )


def allocation(training):
    """Count the existing control in place and reserve both new rolls plus a future pinned rotation."""
    rolls = folder() / "checkpoints"
    cfg = recipe.config()
    growth = rotation_growth(cfg, rolls) if training else 0
    future = (
        rotation_growth(cfg, rolls, new_pin=not (folder() / "pins" / "endpoint").exists()) - growth
    )
    production = rotation_growth(Config.load(), run_path() / "checkpoints", new_pin=True)
    return stage_storage.ceiling(storage(growth + OVERHEAD), production, future)


def ensure(path, data):
    if path.resolve() != path:
        raise ValueError("redirected evidence")
    if not path.exists():
        write_json(path, data)
    if check(read_json(path), data["identity"]) != data:
        raise ValueError("different immutable object")
    return data


def ticket(i):
    header = check(read_json(home() / "tickets" / f"{i}.json"))
    h = header["decision"]
    p = check(read_json(item(home() / "plans", h)), h)
    spec = JOBS[p["job"]]
    if (
        i <= TAIL
        or header["ledger"] != i
        or p["window"] != WINDOW["identity"]
        or p["deadline"] != DEADLINE
        or p["budget"]["tail"] != i - 1
        or p["phase"] != spec.phase
        or duration(p["job"], p["seconds"]) != p["seconds"]
        or p["reserve"] != spec.reserve
    ):
        raise ValueError("unauthenticated retention ticket")
    return p


def evidence(i):
    p = ticket(i)
    rec = check(read_json(home() / "receipts" / f"{i}.json"))
    result = check(read_json(item(home() / "evidence", rec["result"])), rec["result"])
    row = require_completed(i, p["phase"])
    if (
        rec["ledger"] != i
        or result["ledger"] != i
        or rec["decision"] != p["identity"]
        or result["decision"] != p["identity"]
        or result["job"] != p["job"]
        or rec["seconds"] != row["seconds"]
        or rec["seconds"] > p["seconds"]
        or rec["finished"] != row["finish_utc"]
    ):
        raise ValueError("unmatched retention receipt")
    return result


@dataclass
class History:
    chain: dict
    done: dict
    attempts: dict
    partial: set
    recovery: dict | None = None


def history(rows, recover=False):
    original(rows)
    if recover != (rows[-1]["finish_utc"] is None):
        raise PermissionError("recovery must bind one abandoned attempt")
    h = History({}, {}, {}, set())
    for row in rows:
        i = row["id"]
        if i <= TAIL:
            continue
        check(read_json(home() / "window.json"), WINDOW["identity"])
        p = ticket(i)
        name = p["job"]
        require(name, h.done)
        prefix = interruption.before(rows, row, p["recovery"])
        if p["prior"] != h.chain or p["budget"] != budget(prefix) or p["phase"] != row["phase"]:
            raise ValueError("unreconciled attempt")
        measure(prefix, datetime.fromisoformat(row["start_utc"]).timestamp(), p["seconds"], 0)
        if name in TRAIN:
            h.attempts[i] = p
        if row["outcome"] == "completed":
            record = evidence(i)
            data = record["data"]
            if name in TRAIN:
                if not p["start"] <= data["applied"] <= p["end"] or data["paused"] != (
                    data["applied"] < p["end"]
                ):
                    raise ValueError("inconsistent bounded closure")
                if not data["paused"]:
                    h.done[name] = i
            else:
                h.done[name] = i
        elif row["outcome"] == "failed":
            record = check(read_json(home() / "failed" / f"{i}.json"))
            if record["decision"] != p["identity"] or record["ledger"] != i:
                raise ValueError("missing failure evidence")
            h.partial.add(i)
        elif row["finish_utc"] is None and recover and row == rows[-1]:
            record = interruption.witness(home(), row, p)
            h.recovery = record
            h.partial.add(i)
        elif row["outcome"] == "interrupted" and i < rows[-1]["id"]:
            next_plan = ticket(i + 1)
            record = next_plan["recovery"]
            if (
                not record
                or next_plan["job"] != name
                or record != interruption.witness(home(), record["open_row"], p)
            ):
                raise ValueError("unmatched interruption")
            h.partial.add(i)
        else:
            raise PermissionError("incomplete retention charge")
        h.chain[str(i)] = record["identity"]
    return h


def status():
    rows = entries()
    result = measure(rows, time())
    result.update(
        window=WINDOW,
        worker_lock_held=locked(run_path() / "run.lock"),
        compute_lock_held=locked(artifact_home() / "compute.lock"),
    )
    pointer = head(folder() / "checkpoints")
    if pointer:
        state = check(read_json(pointer / "state.json"))
        result["published"] = {
            k: state[k] for k in ("identity", "update", "chain", "reason", "ledger", "next")
        }
    if rows[-1]["id"] > TAIL:
        i = rows[-1]["id"]
        p = ticket(i)
        result.update(
            ledger=i,
            job=p["job"],
            decision=p["identity"],
            revision=p["revision"],
            outcome=rows[-1]["outcome"],
            seconds=rows[-1]["seconds"],
            run=p.get("run"),
        )
        path = home() / "progress" / f"{i}.json"
        if path.exists():
            current = check(read_json(path))
            if current["ledger"] != i or current["decision"] != p["identity"]:
                raise ValueError("wrong progress receipt")
            result["worker"] = current
    return result
