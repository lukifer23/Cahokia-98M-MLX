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

DEVICE = "device-restart.json"
REGISTERED = "825cd5e038d4e099343f3ee736e33baad0141bd9f9ae9e694a277baeb07c9c29"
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


def registered():
    return check(read_json(custody.folder() / REGISTRATION), REGISTERED)


def device_reset(record):
    """Accept only identified Metal command-buffer resets. Never catch model errors."""
    return record["error"] == "RuntimeError" and record["detail"] in {
        "[METAL] Command buffer execution failed: Discarded (victim of GPU error/recovery) (00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim).",
        "[METAL] Command buffer execution failed: Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang).",
    }


def device_amendment(candidate, rows, last):
    """Bind the earlier portable source, the hardware failure and unchanged scientific authority."""
    from . import release

    old = registered()
    prefix = [r for r in rows if r["id"] <= last]
    previous_source, new = old["source"], check(candidate)["source"]
    changed = sorted(k for k, v in new["files"].items() if previous_source["files"].get(k) != v)
    baseline = sign(
        dict(
            {k: v for k, v in candidate.items() if k != "identity"},
            revision=old["revision"],
            source=previous_source,
        )
    )
    failed = check(read_json(custody.folder() / "failed" / f"{last}.json"))
    ticket = release.ticket(last)
    if (
        prefix[-1]["id"] != last
        or prefix[-1]["outcome"] != "failed"
        or not prefix[-1]["finish_utc"]
        or failed["ledger"] != last
        or failed["decision"] != ticket["identity"]
        or ticket["window"] != REGISTERED
        or not device_reset(failed)
        or amendment(baseline, prefix, old["portable"]["ledger"]) != old
        or candidate["revision"] == old["revision"]
        or previous_source["inherited"] != new["inherited"]
        or previous_source["files"].keys() != new["files"].keys()
        or changed != [f"scripts/compositional/{k}.py" for k in ("__main__", "portable", "release")]
    ):
        raise PermissionError("device restart cannot amend treatment or resource limits")
    restart = dict(
        previous=REGISTERED,
        ledger=last,
        prefix=budget(prefix)["digest"],
        failure=failed["identity"],
        changes=changed,
        approved_by=policy.DELEGATE,
        purpose="Recognize Metal command-buffer resets as interruptions. Recheck the same full interval in a fresh process.",
    )
    return sign(
        dict(
            {k: v for k, v in old.items() if k != "identity"},
            revision=candidate["revision"],
            source=new,
            restart=restart,
        )
    )


def replacement(x, boundary, last, *, device=False):
    """Repropose from the preceding verified chain only. No update numbers in this rule."""
    if not boundary["tail"]:
        return None
    h = x.history
    trial = h.attempts.get(last)
    if not trial or trial["boundary"] != boundary or last not in h.partial:
        return None  # Ordinary exact replay from the latest durable checkpoint.
    failed = failure(x, last)
    if guard_stop(failed) or (device and device_reset(failed)):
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
    cause = failure(x, stop)
    if not (guard_stop(cause) or (device and device_reset(cause))):
        raise PermissionError("original interruption lacks resource or device evidence")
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
