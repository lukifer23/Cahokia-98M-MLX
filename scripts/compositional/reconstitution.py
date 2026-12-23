"""Closed intervals of volatile III.3 state. Never edit an applied receipt."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite
from statistics import fmean

from cahokia.iii.accounting import budget
from cahokia.iii.artifacts import check, read_json, sign
from cahokia.iii.config import fingerprint
from cahokia.iii.manager import receipts
from cahokia.iii.state import verify_boundary
from scripts.confluence_next import recovery
from scripts.deliberation import spec
from . import custody, policy

REGISTRATION = "reconstitution.json"
PRIOR = "541b65e6e0b75252bf73eceadef397fefd7c664df7dddbcdf4a5e5e2c6df9bdc"
PREFIX = "19164a4061e0c7ae23631255aaf89618280769b46cb837195624a45aaaddff5b"
BOUNDARY = "a43f6bac0497b20ceacb207bdbc78292665ab00cd298fd54305bc880fa9c7bb3"
WORK = "37ba19911e72de81286e2ed1632372fedfcb3063c9721ee0ec0030f6ce74cca5"
FAILURES = (
    "2eb95bf8815d5ff42da69e275704be06bfd2c16a60d05e3dcf0fd015a2d68629",
    "9e9af1db42d037293b2031f6219eb416cafe3a612b15ca63fd731e664163f8f0",
    "2035a38ff0000e3a514a7d2105db6577e3a5a87fae2c4f6094543999a17b5884",
    "1ef0e11532e2e22adbb3c0bdee84c6bb6f59229643a5fa519a5c097da1e060df",
)
LAST = 474
SAVED, APPLIED = 52307, 52688
PROBES = (52308, 52317, 52327, 52337, 52347)
SECONDS = 1800
FIXED = ("update", "work", "stream", "depth", "exposure", "lr_fraction")
NUMERICAL = ("loss", "losses", "gradient_norm", "gradient_groups", "clip_multiplier")


@dataclass(frozen=True)
class Interval:
    saved: int
    applied: int
    stop: int
    replay: int
    previous: str
    boundary: str
    work: str
    events: int
    probes: tuple[int, ...]


PRESSURE = Interval(SAVED, APPLIED, 471, LAST, PRIOR, BOUNDARY, WORK, 38, PROBES)
POWER = Interval(
    53722,
    54315,
    476,
    477,
    "bcb00c416cd8577a5d04db801a79b12ae174946273f7eed9188c39f3dd63c3c2",
    "f5aafd12b4f4e83e0924b6d8b7df66bb044a16158a4baf62f6c7f94cc5e2281e",
    "3744e2192079a303830e3e66f138be13018a176057c24c221d0c8faa59d3a64e",
    59,
    (),
)
POWER_REGISTRATION = "power-recovery.json"
POWER_PREFIX = "0caae6d114d9af609758f1cb6975e27d858a0e517e98d138388ad5f05c7b0767"
POWER_FAILURES = (
    "c4cb8a4073e03cd2cdd3c8a37f260b46416a5bdb9b0eb8fe70a8116f04bc4b7f",
    "c8e2ef714b7bf1ad052489409b81407b7ad3689a531be0d9fcda275f0a440c6a",
)


def portable_interval(a):
    return (
        POWER.applied <= a.saved < a.applied < spec.END
        and POWER.replay < a.stop < a.replay
        and 0 <= a.events <= a.applied - a.saved
        and a.probes == ()
    )


def scope(boundary, schedule, interval=PRESSURE):
    a = interval
    if (
        (a not in (PRESSURE, POWER) and not portable_interval(a))
        or fingerprint(boundary) != a.boundary
        or boundary["incomplete"]
        or (boundary["durable"], boundary["applied"]) != (a.saved, a.applied)
        or len(boundary["tail"]) != a.applied - a.saved
        or fingerprint(schedule[a.saved - spec.BASE : a.applied - spec.BASE]) != a.work
    ):
        raise PermissionError("reconstruction requires the exact sealed suffix")
    return dict(
        first=a.saved + 1,
        last=a.applied,
        boundary=a.boundary,
        work=a.work,
        probes=list(a.probes),
        prior=a.previous,
        new_positions=0,
        seconds=SECONDS,
    )


def interval_for(plan):
    if "interval" in plan:
        from .portable import SUPPLY

        section = Interval(**plan["interval"], probes=())
        if plan.get("supply") != SUPPLY or not portable_interval(section):
            raise ValueError("ineligible portable recovery")
        sections = (section,)
    else:
        sections = (PRESSURE, POWER)
    for section in sections:
        if (
            plan["start"] == plan["end"] == section.applied
            and plan["reconstitution"]["boundary"] == section.boundary
            and plan["job"] == "train"
            and plan["seconds"] == SECONDS
            and plan["schedule"] == fingerprint([])
        ):
            return section
    raise ValueError("unknown reconstruction interval")


def restricted(previous, candidate):
    """The material, forward, loss, optimizer, safety, clocks and criteria stay sealed."""

    def stable(w):
        return {
            k: v for k, v in w.items() if k not in ("identity", "revision", "source", "amendment")
        }

    a, b = check(previous, PRIOR)["source"], check(candidate)["source"]
    changed = sorted(k for k, v in b["files"].items() if a["files"].get(k) != v)
    if (
        previous["revision"] == candidate["revision"]
        or stable(previous) != stable(candidate)
        or a["inherited"] != b["inherited"]
        or not a["files"].keys() <= b["files"].keys()
        or changed
        != [
            f"scripts/compositional/{name}.py"
            for name in ("__main__", "reconstitution", "reexecute", "release", "worker")
        ]
    ):
        raise PermissionError("unrelated change during numerical recovery")
    return changed


def maintenance(candidate, rows):
    from . import release

    prior = check(read_json(custody.folder() / release.AMENDMENT), PRIOR)
    sealed = sign({k: v for k, v in prior.items() if k not in ("amendment", "identity")})
    prefix = [r for r in rows if r["id"] <= LAST]
    if (
        release.correction(sealed, rows) != prior
        or budget(prefix)["digest"] != PREFIX
        or [r["outcome"] for r in prefix[-4:]] != ["failed"] * 4
    ):
        raise PermissionError("different interruption or preparation amendment")
    for i, identity in enumerate(FAILURES, 471):
        failed = check(read_json(custody.folder() / "failed" / f"{i}.json"), identity)
        t = release.ticket(i)
        if (
            t["window"] != PRIOR
            or t["job"] != "train"
            or failed["decision"] != t["identity"]
            or i > 471
            and fingerprint(t["boundary"]) != BOUNDARY
        ):
            raise PermissionError("changed failure or uncovered suffix")
    change = dict(
        previous=PRIOR,
        ledger=LAST,
        prefix=PREFIX,
        failures=list(FAILURES),
        changes=restricted(prior, candidate),
        approved_by=policy.DELEGATE,
        boundary=BOUNDARY,
        work=WORK,
        first=SAVED + 1,
        last=APPLIED,
        seconds=SECONDS,
        purpose="Re-execute lost state once under sealed work, retain both numerical records",
    )
    return sign(
        dict(
            {k: v for k, v in candidate.items() if k != "identity"},
            amendment=prior["amendment"],
            reconstitution=change,
        )
    )


def previous_registration():
    return check(read_json(custody.folder() / REGISTRATION), POWER.previous)


def power_maintenance(candidate, rows):
    """Preserve the spent recovery and permit only the failure pair at 476–477."""
    from . import release

    previous = previous_registration()
    base = sign(
        {k: v for k, v in previous.items() if k not in ("identity", "amendment", "reconstitution")}
    )
    prefix = [r for r in rows if r["id"] <= POWER.replay]
    a, b = base["source"], check(candidate)["source"]
    changed = sorted(k for k in b["files"] if a["files"].get(k) != b["files"][k])
    if (
        maintenance(base, rows) != previous
        or budget(prefix)["digest"] != POWER_PREFIX
        or [r["outcome"] for r in prefix[-3:]] != ["completed", "failed", "failed"]
        or check(base)
        != sign(
            dict(
                {k: v for k, v in candidate.items() if k != "identity"},
                revision=previous["revision"],
                source=a,
            )
        )
        or previous["revision"] == candidate["revision"]
        or a["inherited"] != b["inherited"]
        or a["files"].keys() != b["files"].keys()
        or changed
        != [
            f"scripts/compositional/{name}.py"
            for name in ("__main__", "reconstitution", "reexecute", "release")
        ]
    ):
        raise PermissionError("unrelated change after the power stop")
    reasons = (
        ("LimitExceeded", "AC disconnected"),
        ("ArithmeticError", "interrupted replay mismatch in gradient_norm"),
    )
    for i, (expected, reason) in enumerate(zip(POWER_FAILURES, reasons, strict=True), POWER.stop):
        failed = check(read_json(custody.folder() / "failed" / f"{i}.json"), expected)
        p = release.ticket(i)
        if (
            failed["ledger"] != i
            or (failed["error"], failed["detail"]) != reason
            or failed["decision"] != p["identity"]
            or p["window"] != POWER.previous
            or p["job"] != "train"
            or p["end"] != policy.SLICES[0]
            or p["start"] != (PRESSURE.applied if i == POWER.stop else POWER.applied)
            or i == POWER.replay
            and fingerprint(p["boundary"]) != POWER.boundary
        ):
            raise PermissionError("power or exact-replay failure changed")
    change = dict(
        previous=POWER.previous,
        ledger=POWER.replay,
        prefix=POWER_PREFIX,
        failures=list(POWER_FAILURES),
        changes=changed,
        approved_by=policy.DELEGATE,
        boundary=POWER.boundary,
        work=POWER.work,
        first=POWER.saved + 1,
        last=POWER.applied,
        seconds=SECONDS,
        purpose="Reconstruct the AC interruption once and retain both records",
    )
    return sign(
        dict(
            {k: v for k, v in candidate.items() if k != "identity"},
            amendment=previous["amendment"],
            reconstitution=previous["reconstitution"],
            power_recovery=change,
        )
    )


def original(x, interval=PRESSURE):
    a = interval
    rows = x.trail.rows[a.saved - spec.BASE : a.applied - spec.BASE]
    t = x.history.attempts[a.replay]
    scope(t["boundary"], x.prepared["work"], a)
    if (
        [r["identity"] for r in rows] != t["boundary"]["tail"]
        or any((r["health"] and not portable_interval(a)) or r["ledger"] != a.stop for r in rows)
        or fingerprint([r["work"] for r in rows]) != a.work
        or Counter(r["stream"] for r in rows)
        != dict(text=a.applied - a.saved - a.events, event=a.events)
    ):
        raise ValueError("different original work, health duty or stream")
    return rows


def compare(old, new, clip):
    """Classify every numerical difference. An inexact replay can never count as exact."""
    if (
        any(old[k] != new[k] for k in FIXED)
        or old["health"] != new.get("prior_health")
        or new["health"] is not None
        or new["gradient_groups"].keys() != old["gradient_groups"].keys()
        or {k: v["count"] for k, v in new["losses"].items()}
        != {k: v["count"] for k, v in old["losses"].items()}
        or any(
            not isfinite(v["nll"]) or v["mean"] != (v["nll"] / v["count"] if v["count"] else None)
            for v in new["losses"].values()
        )
        or not isfinite(new["loss"])
        or not 0 < new["gradient_norm"] < float("inf")
        or new["clip_multiplier"] != min(1.0, clip / new["gradient_norm"])
        or any(not isfinite(v) or v < 0 for v in new["gradient_groups"].values())
        or not 0 < new["synchronized_seconds"] <= new["active_seconds"] < float("inf")
    ):
        raise ArithmeticError("different work, denominators, clipping or unusable native result")
    changed = [k for k in NUMERICAL if old[k] != new[k]]
    if not changed:
        recovery.verify_rebuilt(old, new)
    return changed


def compare_all(original_rows, rebuilt, cfg):
    mismatch = {}
    for old, new in zip(original_rows, rebuilt, strict=True):
        changes = compare(old, new, cfg.training.clip_norm)
        if changes:
            mismatch[old["update"]] = changes
    streams = {}
    for stream in ("text", "event"):
        pairs = [
            (a, b) for a, b in zip(original_rows, rebuilt, strict=True) if a["stream"] == stream
        ]

        if not pairs:
            continue

        def difference(k):
            diff = [abs(b[k] - a[k]) for a, b in pairs]
            return dict(
                before=fmean(a[k] for a, b in pairs),
                after=fmean(b[k] for a, b in pairs),
                mean_absolute=fmean(diff),
                maximum=max(diff),
                changed=sum(v > 0 for v in diff),
            )

        streams[stream] = dict(
            n=len(pairs),
            loss=difference("loss"),
            gradient=difference("gradient_norm"),
            multiplier=difference("clip_multiplier"),
            clip_switches=sum(
                (a["clip_multiplier"] < 1) != (b["clip_multiplier"] < 1) for a, b in pairs
            ),
        )
    return dict(
        first_difference=min(mismatch, default=None),
        exact=len(rebuilt) - len(mismatch),
        changed=dict(Counter(k for changed in mismatch.values() for k in changed)),
        synchronized=sum(r["synchronized_seconds"] for r in rebuilt),
        streams=streams,
    )


def logs(x, i, plan):
    saved = x.folder / "reexecution"
    path = saved / "steps" / f"{i}.jsonl"
    if path.resolve() != path:
        raise ValueError("redirected reconstruction")
    rows = list(receipts(path))
    interval = interval_for(plan)
    before = original(x, interval)
    if plan["reconstitution"] != scope(plan["boundary"], x.prepared["work"], interval):
        raise ValueError("changed recovery plan")
    if (
        len(rows) != len(before)
        or rows[0]["previous"] != before[0]["previous"]
        or any(
            r["ledger"] != i or r["decision"] != plan["identity"] or r["original"] != a["identity"]
            for a, r in zip(before, rows, strict=True)
        )
    ):
        raise ValueError("unbound replacement receipt")
    return rows, compare_all(before, rows, x.parent.config)


def audit(x, interval=PRESSURE):
    """Retain the actual numerical path even after both checkpoint files rotate away."""
    from . import release

    old = original(x, interval)
    rebuilt = None
    for i, p in x.history.attempts.items():
        if "reconstitution" not in p or interval_for(p) != interval:
            continue
        path = x.folder / "reexecution" / f"{i}.json"
        if not path.exists():
            if i not in x.history.partial:
                raise ValueError("missing reconstruction proof")
            continue
        proof = check(read_json(path))
        rows, summary = logs(x, i, p)
        if (
            proof["ledger"] != i
            or proof["decision"] != p["identity"]
            or proof["journal"] != rows[-1]["identity"]
            or proof["summary"] != summary
            or [v["update"] for v in proof["probes"]] != list(interval.probes)
            or any(
                v["work"] != old[v["update"] - interval.saved - 1]["work"] for v in proof["probes"]
            )
        ):
            raise ValueError("different reconstruction evidence")
        for pair in proof["probes"]:
            observed = check(read_json(path.parent / f"{i}-{pair['update']}.json"))
            if observed != sign(dict(ledger=i, decision=p["identity"], **pair)):
                raise ValueError("changed fixed-state probe")
        publications = [
            r
            for file in (x.folder / "intents").glob("*.json")
            if (r := check(read_json(file)))["ledger"] == i
        ]
        if i in x.history.partial and not publications:
            continue
        (publication,) = publications
        state = check(read_json(path.parent / f"{i}-state.json"), publication["state"])
        if i not in x.history.partial:
            data = release.evidence(i, p)["data"]
            if (
                check(data["saved"], data["checkpoint"]) != state
                or data["reconstitution"] != proof["identity"]
            ):
                raise ValueError("different reconstruction measurement")
        progress = verify_boundary(x.parent.config, x.parent.run, state)
        if (
            rebuilt is not None
            or state["ledger"] != i
            or progress.update != interval.applied
            or state["decision"] != p["identity"]
            or state["parent"] != p["boundary"]["checkpoint"]
            or state["chain"] != old[-1]["identity"]
            or state["tensors"] != proof["tensors"]
            or state["reason"] != "reconstitution-" + proof["identity"]
            or state["next"] != proof["next"]
            or state["next"]["work"] != x.prepared["work"][interval.applied - spec.BASE]
        ):
            raise ValueError("reconstruction is not the physical successor")
        rebuilt = rows
    if (x.trail.state["update"] >= interval.applied) != (rebuilt is not None):
        raise ValueError("unverified re-execution of the interrupted range")
    return rebuilt
