"""One prospective release tied to the closed 465 prefix and the immutable migrated origin."""

from datetime import datetime
from time import time

from cahokia.campaign import artifact_home
from cahokia.iii.accounting import entries, exclusive, admit_time, budget, require_completed
from cahokia.iii.admission import item
from cahokia.iii.artifacts import check, read_json, sha, sign, write_json
from cahokia.iii.config import fingerprint
from cahokia.iii.provenance import clean_revision
from scripts.binding import custody as binding, storage as disk
from scripts.confluence_analysis import interruption
from scripts.confluence_next import recovery
from scripts.deliberation import custody as closed, runtime, spec, panel
from scripts.retention import book
from scripts.retention.custody import wire
from . import custody as c, policy as rules, fresh, material, reconstitution as rebuild, portable

RECEIPT = "2c813bff610bd7b4dd3d77154ed06615c6895d9af2b2bcb3bb032ede161fbc5e"


def source():
    files = [
        *c.ROOT.joinpath("scripts", "compositional").glob("*.py"),
        c.ROOT / "docs/iii/COMPOSITIONAL_PROTOCOL.md",
    ]
    return dict(
        inherited=fingerprint(closed.source_hashes()),
        files={p.relative_to(c.ROOT).as_posix(): sha(p) for p in files},
    )


def window(x, revision):
    if len(revision) != 40 or int(revision, 16) <= 0:
        raise ValueError("exact source required")
    review = x.matched.seal["data"]
    return sign(
        wire(
            dict(
                version=rules.VERSION,
                receipt=check(rules.receipt(), RECEIPT),
                revision=revision,
                source=source(),
                start=rules.RECEIVED,
                deadline=rules.DEADLINE,
                active=rules.ACTIVE,
                tail=rules.TAIL,
                origin=x.origin,
                architecture=spec.architecture(),
                targets=spec.TARGETS,
                control=binding.CONTROL,
                parent=binding.PARENT,
                stage=1,
                cadence=10,
                qualification=rules.COVER,
                slices=rules.SLICES,
                final=vars(spec.FINAL),
                research=panel.SPACE,
                fresh=fresh.SPACE,
                evaluation=review["evaluation"],
                development=fingerprint(review["development"]),
                comparison=rules.COMPARATOR,
                retained=fingerprint(x.frozen.prepared["research"]),
                historical_work=x.frozen.prepared["summary"]["natural"],
                maximum=disk.MAXIMUM,
                jobs={k: vars(v) for k, v in rules.JOBS.items()},
            )
        )
    )


# A single pre-material amendment. No application, data seal or lineage existed
# on this exact failed row. The original decision must still replay byte-for-byte.
INITIAL = "4f6df9b09e958087d349c737d6574c3aaa78eb210b7fba7d018e83c72704b574"
FAILURE = "9431be8dc38ed74c0cb29e79a7f9c38efc2af9b7cf812a34a2faeeaf4432b59a"
FAILED_PREFIX = "98950f70f489be0c921cf3a3c432328aa59b75abc8a291d37b6f235b5b37e5c3"
AMENDMENT = "replenishment.json"


def original():
    return check(read_json(c.folder() / "window.json"), INITIAL)


def correction(candidate, rows):
    previous = original()
    failed = check(read_json(c.folder() / "failed" / "466.json"), FAILURE)
    p = ticket(466)
    prefix = [r for r in rows if r["id"] <= 466]
    old, new = previous["source"], candidate["source"]
    changed = sorted(k for k in new["files"] if old["files"].get(k) != new["files"][k])

    def stable(data):
        return {k: v for k, v in data.items() if k not in ("identity", "source", "revision")}

    if (
        budget(prefix)["digest"] != FAILED_PREFIX
        or prefix[-1]["outcome"] != "failed"
        or p["window"] != INITIAL
        or p["identity"] != failed["decision"]
        or p["job"] != "prepare"
        or p["material"] is not None
        or p["start"] != p["end"]
        or p["end"] != spec.BASE
        or previous["revision"] == candidate["revision"]
        or stable(previous) != stable(check(candidate))
        or old["inherited"] != new["inherited"]
        or old["files"].keys() != new["files"].keys()
        or changed
        != [
            f"scripts/compositional/{name}.py"
            for name in ("__main__", "practice", "release", "worlds")
        ]
    ):
        raise PermissionError("only the failed preparation can be amended")
    amendment = dict(
        initial=INITIAL,
        ledger=466,
        prefix=FAILED_PREFIX,
        failure=FAILURE,
        approved_by=rules.DELEGATE,
        changes=changed,
        purpose="Expand the signed operand range on exhausted whole-world retries",
    )
    return sign(
        dict(stable(candidate), revision=candidate["revision"], source=new, amendment=amendment)
    )


def preparation():
    return check(read_json(c.folder() / AMENDMENT), rebuild.PRIOR)


def read_window(*, pinned=True):
    original()
    w = preparation()
    path = c.folder() / rebuild.REGISTRATION
    if path.exists():
        w = rebuild.previous_registration()
        if w["reconstitution"]["previous"] != rebuild.PRIOR:
            raise ValueError("different predecessor")
        path = c.folder() / rebuild.POWER_REGISTRATION
        if path.exists():
            newer = check(read_json(path))
            if newer["power_recovery"]["previous"] != w["identity"]:
                raise ValueError("different AC predecessor")
            w = newer
            path = c.folder() / portable.REGISTRATION
            if path.exists():
                newer = check(read_json(path))
                if newer["portable"]["previous"] != w["identity"] or w != portable.previous():
                    raise ValueError("different portable predecessor")
                w = newer
                path = c.folder() / portable.DEVICE
                if path.exists():
                    newer = check(read_json(path))
                    if newer["restart"]["previous"] != w["identity"] or w != portable.registered():
                        raise ValueError("different device restart predecessor")
                    w = newer
    if (
        (pinned and clean_revision() != w["revision"])
        or w["source"] != source()
        or check(w["receipt"], RECEIPT) != rules.receipt()
    ):
        raise ValueError("different executable, treatment, receipt or deadline")
    return w


def ticket(i):
    d = c.folder()
    header = check(read_json(d / "tickets" / f"{i}.json"))
    key = header["decision"]
    p = check(read_json(item(d / "plans", key)), key)
    if (
        header["ledger"] != i
        or i <= rules.TAIL
        or p["budget"]["tail"] != i - 1
        or header["approved_by"] != rules.DELEGATE
        or header["window"] != p["window"]
        or p["authority"] != RECEIPT
        or p["phase"] != rules.JOBS[p["job"]].phase
    ):
        raise ValueError("wrong ledger, approval or phase")
    return p


def measured(i, p):
    d = c.folder()
    row = require_completed(i, p["phase"])
    ref = check(read_json(d / "measured" / f"{i}.json"))
    key = ref["result"]
    obj = check(read_json(item(d / "evidence", key)), key)
    data = obj["data"]
    proof = check(read_json(d / "restored" / f"{i}.json"), data["restore"])
    b = p["boundary"]
    if (
        any(v["ledger"] != i or v["decision"] != p["identity"] for v in (ref, obj, proof))
        or not 0 < row["seconds"] <= p["seconds"]
        or obj["job"] != p["job"]
        or proof["run"] != p["run"]
        or proof["checkpoint"] != b["checkpoint"]
        or proof["proof"] != b["next"]
        or proof["tensors"] != b["tensors"]
        or not p["start"] <= data["applied"] <= p["end"]
        or p["job"] in book.TRAIN
        and data["applied"] != data["durable"]
        or p["job"] not in book.TRAIN
        and any(
            data[k] != b[j]
            for k, j in (
                ("durable", "durable"),
                ("checkpoint", "checkpoint"),
                ("chain", "continuity"),
            )
        )
        or not 0 < data["memory"]["peak"] <= 11 * 2**30
        or not portable.supply_ok(p, obj)
    ):
        raise ValueError("unbound result, restoration, resource or expense")
    return obj, sign(
        dict(
            ledger=i,
            decision=p["identity"],
            result=key,
            seconds=row["seconds"],
            finished=row["finish_utc"],
        )
    )


def evidence(i, p=None):
    obj, expected = measured(i, p or ticket(i))
    if check(read_json(c.folder() / "receipts" / f"{i}.json")) != expected:
        raise ValueError("incorrect settlement")
    return obj


def finish(i):
    p = ticket(i)
    obj, receipt = measured(i, p)
    if p["job"] == "fork":
        run = check(obj["data"]["lineage"])
        if (
            run["experiment"]["decision"] != p["identity"]
            or run["experiment"]["parent"] != rules.ORIGIN
        ):
            raise ValueError("unattributed fork")
        book.ensure(c.folder() / "lineage.json", run)
    return book.ensure(c.folder() / "receipts" / f"{i}.json", receipt)


def decision(x, w, job, seconds, b, prefix, space, recover, pending):
    j = rules.JOBS[job]
    start, end = rules.scope(job, seconds, prefix, x.history.done, b, pending)
    if (
        job in rules.PRE[:-1]
        and b != x.trail.describe()
        or job == "repair"
        and (pending["ledger"] not in x.history.partial or pending["state"] != b["checkpoint"])
        or space["reserved_ceiling"] > w["maximum"]
    ):
        raise PermissionError("wrong checkpoint, interrupted intent or allocation")
    data = x.prepared
    operation = {}
    if "portable" in w:
        operation["supply"] = w["portable"]["supply"]
    if job == "train" and "portable" in w:
        if b["durable"] < rebuild.POWER.applied:
            raise PermissionError("historical recovery already spent")
        interval = portable.replacement(x, b, prefix["tail"], device="restart" in w)
        if interval is not None:
            if seconds != rebuild.SECONDS or recover or pending:
                raise PermissionError("separate numerical recovery decision required")
            operation["interval"] = portable.packet(interval)
            operation["reconstitution"] = rebuild.scope(b, data["work"], interval)
            end = start
    elif job == "train":
        for kind, interval in (
            ("reconstitution", rebuild.PRESSURE),
            ("power_recovery", rebuild.POWER),
        ):
            if kind not in w or b["durable"] != interval.saved:
                continue
            if seconds != rebuild.SECONDS or prefix["tail"] < interval.replay:
                raise PermissionError(
                    "propose the dedicated reconstruction duration at the right cut"
                )
            if interval == rebuild.PRESSURE and "power_recovery" in w:
                raise PermissionError("first reconstruction has been spent")
            operation["reconstitution"] = rebuild.scope(b, data["work"], interval)
            end = start
    return sign(
        wire(
            dict(
                **operation,
                window=w["identity"],
                authority=RECEIPT,
                revision=w["revision"],
                deadline=w["deadline"],
                source=fingerprint(w["source"]),
                job=job,
                phase=j.phase,
                seconds=seconds,
                reserve=j.reserve,
                prior=x.history.chain,
                run=x.parent.run["identity"],
                origin=x.parent.state["identity"],
                incoming=rules.ORIGIN,
                control=w["control"],
                parent=w["parent"],
                comparison=w["comparison"],
                boundary=b,
                recovery=recover,
                repair=pending,
                budget=prefix,
                storage=space,
                start=start,
                end=end,
                material=fingerprint(data) if data else None,
                research=data["summary"]["research"] if data else None,
                fresh=data["summary"]["fresh"] if data else None,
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
        rec = check(read_json(x.folder / "failed" / f"{i}.json"))
        if rec["ledger"] != i or rec["decision"] != p["identity"]:
            raise ValueError("different failure")
        return rec
    if not row["finish_utc"] and recover and row == rows[-1]:
        h.recovery = interruption.witness(x.folder, row, p)
        return h.recovery
    if row["outcome"] == "interrupted" and i < rows[-1]["id"]:
        prior = ticket(i + 1)["recovery"]
        if prior and prior == interruption.witness(x.folder, prior["open_row"], p):
            return prior
    raise PermissionError("review interrupted heartbeat or settle measured work")


def accept(x, p, i, data):
    job = p["job"]
    if job == "prepare":
        x.prepared = data["prepared"]
        material.verify(x, x.prepared)
    elif job == "fork":
        origin = c.linked(x, p, i)
        if (
            check(read_json(x.folder / "lineage.json")) != origin.run
            or data["lineage"] != origin.run
            or data["linked"] != origin.state["identity"]
            or data["next"] != origin.state["next"]
            or data["tensors"] != origin.state["tensors"]
        ):
            raise ValueError("different origin or roster")
        x.parent = origin
        x.trail = recovery.Trail(origin.state, x.trail.progress, (), (), spec.BASE)
    elif job == "qualify":
        if data["applied"] < rules.COVER:
            return
        if not data["qualification"]["passed"] or not all(data["qualification"]["checks"].values()):
            raise PermissionError("native qualification did not pass")
    if job not in ("train", "repair"):
        x.history.done[job] = i


def context(rows, w, recover=False):
    """Replay all historical decisions and the current applied and durable histories."""
    x = c.initial(rows)
    validate = rebuild.maintenance if "reconstitution" in w else correction
    if "power_recovery" in w:
        validate = rebuild.power_maintenance
    actual = window(x, w["revision"])
    if "restart" in w:
        expected = portable.device_amendment(actual, rows, w["restart"]["ledger"])
    elif "portable" in w:
        expected = portable.amendment(actual, rows, w["portable"]["ledger"])
    else:
        expected = validate(actual, rows)
    if expected != w:
        raise PermissionError("different release")
    return replay(rows, w, x, recover)


def registration_at(w, i):
    """Reconstruct each historical decision using only its own registered executable."""
    if i == 466:
        return original()
    if i <= rebuild.LAST:
        return preparation()
    if i <= rebuild.POWER.replay:
        return rebuild.previous_registration()
    if "portable" in w and i <= w["portable"]["ledger"]:
        return portable.previous()
    if "restart" in w and i <= w["restart"]["ledger"]:
        return portable.registered()
    return w


def replay(rows, w, x, recover):
    if recover != (rows[-1]["finish_utc"] is None):
        raise PermissionError("abandoned row")
    rules.clock(rows, time())
    h = x.history
    for row in rows:
        i = row["id"]
        if i <= rules.TAIL:
            continue
        p = ticket(i)
        job = p["job"]
        before = interruption.before(rows, row, p["recovery"])
        if (
            row["phase"] != p["phase"]
            or decision(
                x,
                registration_at(w, i),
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
            raise ValueError("changed decision")
        rules.clock(
            before, datetime.fromisoformat(row["start_utc"]).timestamp(), p["seconds"], p["reserve"]
        )
        if job in book.TRAIN:
            h.attempts[i] = p
        if row["outcome"] == "completed":
            obj = evidence(i, p)
            accept(x, p, i, obj["data"])
        else:
            obj = interrupted(row, rows, p, x, recover)
        h.chain[str(i)] = obj["identity"]
    if "fork" in h.done:
        from .history import verify

        verify(x)
        if "reconstitution" in w:
            rebuild.audit(x)
        if "power_recovery" in w:
            rebuild.audit(x, rebuild.POWER)
        for interval in portable.additional(x):
            rebuild.audit(x, interval)
    elif h.attempts or x.intent or (x.folder / "lineage.json").exists():
        raise ValueError("unbound training lineage")
    return x


def propose(job, seconds=None, recover=False):
    j = rules.JOBS[job]
    seconds = j.cap if seconds is None else seconds
    with exclusive(artifact_home() / "compute.lock"):
        w = read_window()
        rows = entries()
        rules.clock(rows, time(), seconds, j.reserve)
        x = context(rows, w, recover)
        if job in book.TRAIN and (x.folder / "pins" / "endpoint").exists():
            raise PermissionError("immutable candidate")
        space = runtime.allocation(x.folder, bool(x.intent))
    available = admit_time(j.phase.removeprefix("iii-"), seconds, recover=recover)
    if available != budget(rows) or read_window() != w:
        raise ValueError("changed source or ledger")
    rules.clock(rows, time(), seconds, j.reserve)
    p = decision(
        x, w, job, seconds, x.trail.describe(), available, space, x.history.recovery, x.intent
    )
    return p, x


def preflight(action, approval):
    rows = entries()
    if not rows or any(not r["finish_utc"] for r in rows):
        raise PermissionError("open campaign ledger")
    revision = clean_revision()
    if action in ("correction", "amend"):
        path = c.folder() / AMENDMENT
        if (
            path.exists()
            or rows[-1]["id"] != 466
            or any(
                (c.folder() / k).exists()
                for k in ("origin", "lineage.json", "checkpoints", "steps", "measured", "receipts")
            )
        ):
            raise PermissionError("correction requires the untrained, unsealed preparation failure")
        x = c.initial(rows)
        result = correction(window(x, revision), rows)
        p = ticket(466)
        if (
            decision(
                x,
                original(),
                "prepare",
                p["seconds"],
                x.trail.describe(),
                budget(rules.history(rows)),
                p["storage"],
                None,
                None,
            )
            != p
        ):
            raise PermissionError("unverified original scope")
        runtime.allocation(x.folder)
        j = rules.JOBS["prepare"]
        rules.clock(rows, time(), j.cap, j.reserve)
    elif action in ("portable-scope", "authorize-portable", "device-scope", "authorize-device"):
        device = action in ("device-scope", "authorize-device")
        path = c.folder() / (portable.DEVICE if device else portable.REGISTRATION)
        if path.exists():
            raise PermissionError("portable amendment already registered")
        x = c.initial(rows)
        amend = portable.device_amendment if device else portable.amendment
        result = amend(window(x, revision), rows, rows[-1]["id"])
        replay(rows, result, x, False)
        if (
            x.intent
            or x.history.done.get("qualify") != 470
            or x.trail.partial
            or not rebuild.POWER.applied <= x.trail.state["update"] < spec.END
            or rebuild.audit(x, rebuild.POWER) is None
        ):
            raise PermissionError("unverified portable boundary")
        j = rules.JOBS["train"]
        rules.clock(rows, time(), rebuild.SECONDS, j.reserve)
        decision(
            x,
            result,
            "train",
            rebuild.SECONDS,
            x.trail.describe(),
            budget(rows),
            runtime.allocation(x.folder),
            None,
            None,
        )
    elif action in ("power-scope", "authorize-power"):
        path = c.folder() / rebuild.POWER_REGISTRATION
        if path.exists() or rows[-1]["id"] != rebuild.POWER.replay:
            raise PermissionError("only the closed row 477 prefix can be amended")
        x = c.initial(rows)
        result = rebuild.power_maintenance(window(x, revision), rows)
        replay(rows, result, x, False)
        if (
            x.intent
            or x.history.done.get("qualify") != 470
            or x.trail.describe() != ticket(rebuild.POWER.replay)["boundary"]
        ):
            raise PermissionError("different qualification, checkpoint or intent")
        j = rules.JOBS["train"]
        rules.clock(rows, time(), rebuild.SECONDS, j.reserve)
        decision(
            x,
            result,
            "train",
            rebuild.SECONDS,
            x.trail.describe(),
            budget(rows),
            runtime.allocation(x.folder),
            None,
            None,
        )
    elif action == "inspect":
        w = read_window()
        x = context(rows, w)
        b = x.trail.describe()
        result = dict(
            window=w["identity"],
            revision=revision,
            boundary=b,
            run=x.parent.run["identity"],
            origin=x.origin,
            clock=rules.clock(rows, time()),
            storage=runtime.allocation(x.folder, bool(x.intent)),
            ledger=budget(rows),
            done=x.history.done,
            next_job=rules.next_job(x.history.done, b, x.intent),
            material=x.prepared and fingerprint(x.prepared),
            publication=x.intent,
        )
    else:
        raise ValueError("the original registration has been spent")
    if clean_revision() != revision or entries() != rows:
        raise ValueError("source or ledger changed")
    if action in ("authorize-portable", "authorize-device"):
        if approval != result["identity"]:
            raise PermissionError("exact portable amendment required")
        write_json(path, result)
        read_window()
    if action == "authorize-power":
        if approval != result["identity"]:
            raise PermissionError("exact power recovery registration required")
        write_json(c.folder() / rebuild.POWER_REGISTRATION, result)
        read_window()
    if action == "amend":
        if approval != result["identity"]:
            raise PermissionError("exact preparation correction required")
        write_json(c.folder() / AMENDMENT, result)
        read_window()
    return result
