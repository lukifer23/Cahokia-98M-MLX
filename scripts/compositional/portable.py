"""One prospective III.3 power amendment and a reusable rule for lost training suffixes."""

from dataclasses import asdict
from itertools import islice

from cahokia.iii.accounting import budget
from cahokia.iii.artifacts import check, read_json, sign
from cahokia.iii.config import fingerprint
from cahokia.iii.limits import LimitExceeded
from cahokia.iii.manager import receipts
from scripts.deliberation import spec
from . import custody, policy, reconstitution as rebuild

REGISTRATION = "portable.json"
PREVIOUS = "b44803e7d38fb2769d12c7480433e0f44e82de0ad8158538e5b725befced03ef"
SUPPLY = "ac-or-battery-with-resource-guard-v1"
STOPS = ("AC disconnected", "low battery", "sustained memory, swap, or thermal distress")


def previous():
    return check(read_json(custody.folder() / rebuild.POWER_REGISTRATION), PREVIOUS)


def amendment(candidate, rows, last):
    prior = previous()
    prefix = [row for row in rows if row["id"] <= last]
    original = sign(
        dict(
            {k: v for k, v in check(candidate).items() if k != "identity"},
            revision=prior["revision"],
            source=prior["source"],
        )
    )
    old, new = prior["source"], candidate["source"]
    changed = sorted(k for k, v in new["files"].items() if old["files"].get(k) != v)
    if (
        last <= rebuild.POWER.replay
        or prefix[-1]["id"] != last
        or not prefix[-1]["finish_utc"]
        or rebuild.power_maintenance(original, prefix) != prior
        or prior["revision"] == candidate["revision"]
        or old["inherited"] != new["inherited"]
        or not old["files"].keys() <= new["files"].keys()
        or changed
        != [
            f"scripts/compositional/{k}.py"
            for k in ("__main__", "portable", "reconstitution", "reexecute", "release", "worker")
        ]
    ):
        raise PermissionError("portable authority cannot change science, timing or predecessors")
    detail = dict(
        previous=PREVIOUS,
        ledger=last,
        prefix=budget(prefix)["digest"],
        changes=changed,
        approved_by=policy.DELEGATE,
        supply=SUPPLY,
        purpose="Operator permits battery operation. Preserve original power observations, low battery and all thermal guards.",
        recovery="Strict replay first. Separately bind a numerical journal only after a verified guard stop and numerical mismatch.",
        seconds=rebuild.SECONDS,
    )
    return sign(
        dict(
            {k: v for k, v in prior.items() if k != "identity"},
            revision=candidate["revision"],
            source=new,
            portable=detail,
        )
    )


def monitor(limits, memory, margin):
    """Binding's full sampling and space policy with the unconditional AC veto removed."""
    if limits.guard.power_telemetry_only:
        raise PermissionError("battery and thermal safeguards required")
    if limits.left <= margin or memory > 11 * 2**30:
        raise LimitExceeded("allocation or time limit")
    obs, stop = limits.guard.sample(memory)
    if stop:
        raise LimitExceeded(stop)
    if obs:
        limits.last_reading = obs
    if limits.clock() - limits.last_storage >= 60:
        limits.space()
    if limits.left <= margin:
        raise LimitExceeded("time reserve")
    return obs


def supply_ok(plan, obj):
    if "supply" not in plan:
        return obj["resources"]["on_ac"] is True
    samples = obj["samples"]
    return (
        plan["supply"] == SUPPLY
        and bool(samples)
        and all(
            type(s["on_ac"]) is bool
            and 0 <= s["battery_percent"] <= 100
            and (s["on_ac"] or s["battery_percent"] > 25)
            for s in samples
        )
        and obj["resources"] == {k: v for k, v in samples[-1].items() if k not in ("at", "memory")}
    )


def failure(x, i):
    record = check(read_json(x.folder / "failed" / f"{i}.json"), x.history.chain[str(i)])
    plan = x.history.attempts[i]
    if (
        i not in x.history.partial
        or plan["job"] != "train"
        or record["ledger"] != i
        or record["decision"] != plan["identity"]
    ):
        raise PermissionError("unbound failure")
    return record


def guard_stop(record):
    return record["error"] == "LimitExceeded" and record["detail"] in STOPS


def replacement(x, boundary, last):
    """Repropose from the preceding verified chain only. No update numbers in this rule."""
    if not boundary["tail"]:
        return None
    h = x.history
    trial = h.attempts.get(last)
    if not trial or trial["boundary"] != boundary or last not in h.partial:
        return None  # Ordinary exact replay from the latest durable checkpoint.
    failed = failure(x, last)
    if guard_stop(failed):
        if "reconstitution" not in trial:
            return None
        section = rebuild.interval_for(trial)
        path = x.folder / "reexecution" / "steps" / f"{last}.jsonl"
        if path.exists():
            if path.resolve() != path:
                raise PermissionError("redirected replacement journal")
            before = x.folder / "steps" / f"{section.stop}.jsonl"
            first = section.saved - h.attempts[section.stop]["start"]
            originals = islice(receipts(before), first, None)
            clip = spec.config().training.clip_norm
            for row in receipts(path):
                old = next(originals, None)
                if (
                    not old
                    or row["original"] != old["identity"]
                    or row["ledger"] != last
                    or row["decision"] != trial["identity"]
                    or (row["update"] == section.saved + 1 and row["previous"] != old["previous"])
                ):
                    raise PermissionError("unmatched abandoned physical record")
                rebuild.compare(old, row, clip)
        return section
    if (
        "reconstitution" in trial
        or failed["error"] != "ArithmeticError"
        or failed["detail"]
        not in {"interrupted replay mismatch in " + k for k in rebuild.NUMERICAL}
    ):
        raise PermissionError("failure outside numerical replay")
    saved, applied = boundary["durable"], boundary["applied"]
    if not rebuild.POWER.applied <= saved < applied < spec.END or boundary["incomplete"]:
        raise PermissionError("uncovered or ambiguous numerical suffix")
    restored = check(read_json(x.folder / "restored" / f"{last}.json"))
    if (
        restored["decision"] != trial["identity"]
        or restored["ledger"] != last
        or restored["run"] != trial["run"]
        or restored["checkpoint"] != boundary["checkpoint"]
        or restored["tensors"] != boundary["tensors"]
        or restored["proof"] != boundary["next"]
    ):
        raise PermissionError("strict replay did not restore the registered tensors")
    stop = max(i for i, t in h.attempts.items() if i < last and t["start"] < applied)
    if not guard_stop(failure(x, stop)):
        raise PermissionError("original interruption lacks guard evidence")
    p = h.attempts[stop]
    path = x.folder / "steps" / f"{stop}.jsonl"
    rows = [r for r in receipts(path) if r["update"] > saved]
    work = x.prepared["work"][saved - spec.BASE : applied - spec.BASE]
    if (
        p["start"] > saved
        or applied > p["end"]
        or path.resolve() != path
        or [r["identity"] for r in rows] != boundary["tail"]
        or [r["work"] for r in rows] != work
        or any(
            (r["ledger"], r["decision"], r["update"]) != (stop, p["identity"], j)
            for j, r in enumerate(rows, saved + 1)
        )
    ):
        raise PermissionError("different source journal, owner or order")
    return rebuild.Interval(
        saved,
        applied,
        stop,
        last,
        trial["window"],
        fingerprint(boundary),
        fingerprint(work),
        sum(r["stream"] == "event" for r in rows),
        (),
    )


def packet(interval):
    # Keep this separate from the unchanged scope in the two historical tickets.
    return {k: v for k, v in asdict(interval).items() if k != "probes"}


def additional(x):
    return sorted(
        {rebuild.interval_for(p) for p in x.history.attempts.values() if "interval" in p},
        key=lambda a: a.saved,
    )
