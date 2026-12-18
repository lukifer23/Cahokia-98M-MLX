"""One shared-ledger release. Each approval binds its full input, expense and predecessor."""

from datetime import datetime
from math import isfinite
from time import time

from cahokia.campaign import artifact_home, iii_available
from cahokia.iii.accounting import entries, exclusive, admit_time, budget, require_completed
from cahokia.iii.admission import item
from cahokia.iii.artifacts import check, read_json, sign, write_json
from cahokia.iii.config import fingerprint
from cahokia.iii.provenance import clean_revision
from scripts.binding import custody as old, storage as disk
from scripts.confluence_analysis import interruption
from scripts.retention import book
from . import custody as c, material, runtime, spec

COVER = spec.BASE + 128
PRE = ("prepare", "baseline", "migrate")
POST = (
    "review",
    "probe-control",
    "probe-candidate",
    "research-control",
    "research-candidate",
    "verify",
)
JOBS = {
    "prepare": book.Job("iii-audit", 2400, 49000),
    "baseline": book.Job("iii-confluence-review", 3600, 47000),
    "migrate": book.Job("iii-confluence-verify", 1200, 46000),
    "qualify": book.Job("iii-qualify", 1200, 45000),
    "train": book.Job("iii-train", 18200, 17500),
    "repair": book.Job("iii-confluence-verify", 900, 16500),
    "review": book.Job("iii-confluence-review", 4200, 12500),
    "probe-control": book.Job("iii-confluence-analysis", 3600, 9800),
    "probe-candidate": book.Job("iii-confluence-analysis", 3600, 7400),
    "research-control": book.Job("iii-confluence-analysis", 2700, 5600),
    "research-candidate": book.Job("iii-confluence-analysis", 4200, 2200),
    "verify": book.Job("iii-confluence-verify", 2400, 60),
}


def clock(rows, now, seconds=0, reserve=0):
    if (
        not isfinite(now)
        or now < spec.RECEIVED
        or any(type(v) is not int or v < 0 for v in (seconds, reserve))
    ):
        raise ValueError("invalid assignment clock")
    spent, padding, last = 0.0, 0, spec.RECEIVED
    for i, r in enumerate((a for a in rows if a["id"] > c.TAIL), c.TAIL + 1):
        at = datetime.fromisoformat(r["start_utc"]).timestamp()
        cost = r["seconds"]
        if (
            r["id"] != i
            or not last <= at < spec.DEADLINE
            or padding
            or cost is not None
            and (not isfinite(cost) or cost < 0)
        ):
            raise ValueError("invalid ledger or charge")
        if r["finish_utc"] is None:
            padding = 15
        else:
            last = datetime.fromisoformat(r["finish_utc"]).timestamp()
            if cost is None or not at <= last <= spec.DEADLINE:
                raise ValueError("unaccounted time or late closure")
        spent += cost or 0
    if seconds and (
        spent + padding + seconds + reserve > spec.ACTIVE
        or now + seconds + reserve + 90 >= spec.DEADLINE
    ):
        raise TimeoutError("insufficient successor authority including assessment reserve")
    return dict(
        spent=spent,
        interrupted_reserve=padding,
        left=spec.ACTIVE - spent - padding,
        elapsed_left=spec.DEADLINE - now,
    )


def window(x, revision):
    if len(revision) != 40 or int(revision, 16) <= 0:
        raise ValueError("missing executable revision")
    return sign(
        c.wire(
            dict(
                version=spec.VERSION,
                receipt=c.receipt(),
                revision=revision,
                source=c.source_hashes(),
                start=spec.RECEIVED,
                deadline=spec.DEADLINE,
                active=spec.ACTIVE,
                tail=c.TAIL,
                origin=x.origin,
                architecture=spec.architecture(),
                targets=spec.TARGETS,
                parent=old.PARENT,
                control=old.CONTROL,
                source_order=old.NATURAL,
                result=old.RESULT,
                stage=1,
                cadence=10,
                qualification=COVER,
                slices=[spec.BASE + 13600, spec.END],
                final=vars(spec.FINAL),
                research=material.panel.SPACE,
                evaluation=x.matched.seal["data"]["evaluation"],
                development=fingerprint(x.matched.seal["data"]["development"]),
                maximum=disk.MAXIMUM,
                jobs={k: vars(v) for k, v in JOBS.items()},
            )
        )
    )


def read_window(*, pinned=True):
    w = check(read_json(c.folder() / "window.json"))
    if (
        (pinned and clean_revision() != w["revision"])
        or w["source"] != c.source_hashes()
        or w["receipt"] != c.receipt()
    ):
        raise ValueError("registered Deliberation code or clock changed")
    return w


def ticket(i):
    d = c.folder()
    header = check(read_json(d / "tickets" / f"{i}.json"))
    key = header["decision"]
    p = check(read_json(item(d / "plans", key)), key)
    if header["ledger"] != i or i <= c.TAIL or p["budget"]["tail"] != i - 1:
        raise ValueError("decision does not bind this attempt")
    return p


def evidence(i, p=None):
    p = p or ticket(i)
    d = c.folder()
    rec = check(read_json(d / "receipts" / f"{i}.json"))
    key = rec["result"]
    obj = check(read_json(item(d / "evidence", key)), key)
    data = obj["data"]
    proof = check(read_json(d / "restored" / f"{i}.json"), data["restore"])
    row = require_completed(i, p["phase"])
    b = p["boundary"]
    if (
        any(t["ledger"] != i or t["decision"] != p["identity"] for t in (rec, obj, proof))
        or rec["seconds"] != row["seconds"]
        or rec["seconds"] > p["seconds"]
        or rec["finished"] != row["finish_utc"]
        or obj["job"] != p["job"]
        or proof["run"] != p["run"]
        or proof["checkpoint"] != b["checkpoint"]
        or proof["proof"] != b["next"]
        or proof["tensors"] != b["tensors"]
        or not p["start"] <= data["applied"] <= p["end"]
        or (
            p["job"] not in book.TRAIN
            and (data["checkpoint"] != b["checkpoint"] or data["chain"] != b["continuity"])
        )
    ):
        raise ValueError("unbound expense, proof or result")
    return obj


def finish(i):
    d = c.folder()
    p = ticket(i)
    row = require_completed(i, p["phase"])
    ref = check(read_json(d / "measured" / f"{i}.json"))
    key = ref["result"]
    obj = check(read_json(item(d / "evidence", key)), key)
    if (
        any(t["decision"] != p["identity"] or t["ledger"] != i for t in (obj, ref))
        or p["job"] != obj["job"]
        or row["seconds"] > p["seconds"]
    ):
        raise ValueError("missing or mismatched measurement")
    rec = sign(
        dict(
            ledger=i,
            decision=p["identity"],
            result=key,
            seconds=row["seconds"],
            finished=row["finish_utc"],
        )
    )
    book.ensure(d / "receipts" / f"{i}.json", rec)
    evidence(i, p)
    return rec


def next_job(done, b, intent=None):
    if "verify" in done:
        return None
    if intent:
        return "repair"
    for j in PRE:
        if j not in done:
            return j
    if "qualify" not in done:
        return "qualify"
    if b["durable"] < spec.END:
        return "train"
    return next(j for j in POST if j not in done)


def decision(x, w, job, duration, b, prefix, space, recover, pending):
    j = JOBS[job]
    start = b["applied"]
    end = (
        COVER
        if job == "qualify"
        else next((v for v in w["slices"] if start < v), spec.END)
        if job == "train"
        else start
    )
    if (
        job != next_job(x.history.done, b, pending)
        or type(duration) is not int
        or not 120 <= duration <= j.cap
        or not spec.BASE <= b["durable"] <= start <= end <= spec.END
        or len(b["tail"]) != start - b["durable"]
        or job in PRE
        and b != x.trail.describe()
        or job in POST
        and b["durable"] != spec.END
        or duration > iii_available(j.phase, prefix)
        or prefix["remaining_seconds"] < duration + j.reserve
        or job == "repair"
        and (pending["ledger"] not in x.history.partial or pending["state"] != b["checkpoint"])
    ):
        raise PermissionError("ineligible job, release reserve, cursor or repair")
    data = x.prepared
    return sign(
        c.wire(
            dict(
                window=w["identity"],
                revision=w["revision"],
                deadline=w["deadline"],
                source=fingerprint(w["source"]),
                job=job,
                phase=j.phase,
                seconds=duration,
                reserve=j.reserve,
                prior=x.history.chain,
                run=x.parent.run["identity"],
                origin=x.parent.state["identity"],
                incoming=x.origin["checkpoint"],
                control=w["control"],
                parent=w["parent"],
                boundary=b,
                recovery=recover,
                repair=pending,
                budget=prefix,
                storage=space,
                start=start,
                end=end,
                material=fingerprint(data) if data else None,
                research=data["summary"]["research"] if data else None,
                schedule=fingerprint(data["work"][start - spec.BASE : end - spec.BASE])
                if data
                else None,
                evaluation=w["evaluation"],
                control_rate=x.origin["rate"]["rate"],
            )
        )
    )


def interrupted(row, rows, p, x, recover):
    h = x.history
    i = row["id"]
    h.partial.add(i)
    if row["outcome"] == "failed":
        result = check(read_json(x.folder / "failed" / f"{i}.json"))
        if result["ledger"] != i or result["decision"] != p["identity"]:
            raise ValueError("unbound failed attempt")
        return result
    if not row["finish_utc"] and recover and row == rows[-1]:
        h.recovery = interruption.witness(x.folder, row, p)
        return h.recovery
    if row["outcome"] == "interrupted" and i < rows[-1]["id"]:
        result = ticket(i + 1)["recovery"]
        if result and result == interruption.witness(x.folder, result["open_row"], p):
            return result
    raise PermissionError("unresolved ledger row or missing final receipt")


def context(rows, w, recover=False):
    x = c.initial(rows)
    h = x.history
    if window(x, w["revision"]) != w or recover != (rows[-1]["finish_utc"] is None):
        raise PermissionError("wrong authority or abandoned row")
    clock(rows, time())
    for row in rows:
        i = row["id"]
        if i <= c.TAIL:
            continue
        p = ticket(i)
        job = p["job"]
        before = interruption.before(rows, row, p["recovery"])
        if (
            row["phase"] != p["phase"]
            or decision(
                x,
                w,
                job,
                p["seconds"],
                p["boundary"],
                budget(before),
                p["storage"],
                p["recovery"],
                p["repair"],
            )
            != p
        ):
            raise ValueError("changed authorization")
        clock(
            before, datetime.fromisoformat(row["start_utc"]).timestamp(), p["seconds"], p["reserve"]
        )
        if job in book.TRAIN:
            h.attempts[i] = p
        if row["outcome"] != "completed":
            obj = interrupted(row, rows, p, x, recover)
        else:
            obj = evidence(i, p)
            data = obj["data"]
            if job == "prepare":
                c.check_pin(x.incoming, x.historical.folder / "checkpoints")
                x.prepared = data["prepared"]
                material.verify(x.prepared, x.historical)
            elif job == "migrate":
                x.parent = c.migrated(x, p, i, data)
            if job not in ("train", "repair") and (job != "qualify" or data["applied"] == COVER):
                if job == "qualify" and data["qualification"]["passed"] is not True:
                    raise PermissionError("qualification did not pass")
                h.done[job] = i
        h.chain[str(i)] = obj["identity"]
    if "migrate" in h.done:
        from .history import verify

        verify(x)
    elif h.attempts or x.intent:
        raise ValueError("training without migration")
    return x


def propose(job, seconds=None, recover=False):
    j = JOBS[job]
    n = j.cap if seconds is None else seconds
    with exclusive(artifact_home() / "compute.lock"):
        w = read_window()
        rows = entries()
        clock(rows, time(), n, j.reserve)
        x = context(rows, w, recover)
        if job in book.TRAIN and (x.folder / "pins" / "endpoint").exists():
            raise PermissionError("immutable primary endpoint")
        space = runtime.allocation(x.folder, bool(x.intent))
    available = admit_time(j.phase.removeprefix("iii-"), n, recover=recover)
    if available != budget(rows) or read_window() != w:
        raise ValueError("ledger or executable changed")
    clock(rows, time(), n, j.reserve)
    return decision(
        x, w, job, n, x.trail.describe(), available, space, x.history.recovery, x.intent
    ), x


def preflight(action, approval):
    rows = entries()
    if not rows or any(not r["finish_utc"] for r in rows):
        raise PermissionError("open ledger")
    revision = clean_revision()
    if action == "inspect":
        w = read_window()
        x = context(rows, w)
        b = x.trail.describe()
        result = dict(
            window=w["identity"],
            revision=revision,
            boundary=b,
            run=x.parent.run["identity"],
            origin=x.origin,
            clock=clock(rows, time()),
            storage=runtime.allocation(x.folder, bool(x.intent)),
            ledger=budget(rows),
            done=x.history.done,
            next_job=next_job(x.history.done, b, x.intent),
            material=x.prepared and fingerprint(x.prepared),
            publication=x.intent,
        )
    else:
        if c.folder().exists() or rows[-1]["id"] != c.TAIL:
            raise PermissionError("one successor window after the transition")
        x = c.initial(rows)
        result = window(x, revision)
        runtime.allocation(x.folder)
        clock(rows, time(), JOBS["prepare"].cap, JOBS["prepare"].reserve)
    if clean_revision() != revision or entries() != rows:
        raise ValueError("source or ledger changed")
    if action == "register":
        if approval != result["identity"]:
            raise PermissionError("exact release decision required")
        write_json(c.folder() / "window.json", result)
        read_window()
    return result
