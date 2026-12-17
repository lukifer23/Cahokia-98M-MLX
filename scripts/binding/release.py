"""A bounded successor with a single matched trajectory after closed row 449."""

from datetime import datetime
import math
from time import time

from cahokia.iii.accounting import budget, entries, exclusive, admit_time, require_completed
from cahokia.iii.admission import item
from cahokia.iii.artifacts import check, read_json, sign, write_json
from cahokia.iii.config import fingerprint
from cahokia.iii.provenance import clean_revision
from cahokia.iii.state import verify_boundary
from cahokia.campaign import artifact_home
from scripts.confluence_analysis import interruption
from scripts.confluence_next import elementary, recovery
from scripts.retention import extension as ext, book
from . import custody as c, storage, material
from .material import START, END

RECEIVED = 1797539888
ACTIVE = 64800
DEADLINE = RECEIVED + 86400
COVER = START + 64
JOBS = {
    "seal": book.Job("iii-audit", 1800, 48000),
    "qualify": book.Job("iii-qualify", 720, 47000),
    "train": book.Job("iii-train", 18000, 8400),
    "repair": book.Job("iii-confluence-verify", 720, 7200),
    "review": book.Job("iii-confluence-review", 3600, 4800),
    "probe-control": book.Job("iii-confluence-analysis", 2400, 3000),
    "probe-candidate": book.Job("iii-confluence-analysis", 2400, 1200),
    "verify": book.Job("iii-confluence-verify", 1800, 60),
}
POST = ("review", "probe-control", "probe-candidate", "verify")


def authority(start, revision):
    if type(start) is not int or start != RECEIVED or len(revision) != 40 or int(revision, 16) <= 0:
        raise ValueError("wrong assignment or source")
    return sign(
        c.prior.wire(
            dict(
                version=c.VERSION,
                start=start,
                deadline=DEADLINE,
                active=ACTIVE,
                tail=c.TAIL,
                ledger=c.PREFIX,
                revision=revision,
                source=c.sources(),
                protocol=c.protocol(),
                parent=c.PARENT,
                lineage=c.LINEAGE,
                control=c.CONTROL,
                result=c.RESULT,
                natural=c.NATURAL,
                order=c.ORDER,
                stage=1,
                updates=END - START,
                endpoint=END,
                parameters=79968063,
                maximum=storage.MAXIMUM,
                composition=False,
                jobs={k: vars(v) for k, v in JOBS.items()},
            )
        )
    )


def read_window(*, pinned=True):
    w = check(read_json(c.folder() / "window.json"))
    if authority(w["start"], clean_revision() if pinned else w["revision"]) != w:
        raise ValueError("unrecognized binding source or authorization")
    return w


def account(rows, now, seconds=0, reserve=0):
    if (
        not math.isfinite(now)
        or now < RECEIVED
        or any(type(t) is not int or t < 0 for t in (seconds, reserve))
    ):
        raise ValueError("invalid binding interval")
    spent = 0.0
    padding = 0
    last = RECEIVED
    for k, r in enumerate((r for r in rows if r["id"] > c.TAIL), c.TAIL + 1):
        at = datetime.fromisoformat(r["start_utc"]).timestamp()
        t = r["seconds"]
        if (
            r["id"] != k
            or not last <= at < DEADLINE
            or padding
            or (t is not None and (not math.isfinite(t) or t < 0))
        ):
            raise ValueError("invalid ledger sequence or charge")
        if r["finish_utc"] is None:
            padding = 15
        else:
            last = datetime.fromisoformat(r["finish_utc"]).timestamp()
            if t is None or not at <= last <= DEADLINE:
                raise ValueError("invalid elapsed interval")
        spent += t or 0
    if seconds and (
        spent + padding + seconds + reserve > ACTIVE or now + seconds + reserve + 90 >= DEADLINE
    ):
        raise TimeoutError("insufficient authority including assessment reserve")
    return dict(
        spent=spent,
        interrupted_reserve=padding,
        left=ACTIVE - spent - padding,
        elapsed_left=DEADLINE - now,
    )


def ticket(i):
    d = c.folder()
    ref = check(read_json(d / "tickets" / f"{i}.json"))
    k = ref["decision"]
    p = check(read_json(item(d / "plans", k)), k)
    if i <= c.TAIL or ref["ledger"] != i or p["budget"]["tail"] + 1 != i:
        raise ValueError("unbound binding ticket")
    return p


def evidence(i, p=None):
    p = p or ticket(i)
    d = c.folder()
    rec = check(read_json(d / "receipts" / f"{i}.json"))
    k = rec["result"]
    obj = check(read_json(item(d / "evidence", k)), k)
    row = require_completed(i, p["phase"])
    data = obj["data"]
    proof = check(read_json(d / "restored" / f"{i}.json"), data["restore"])
    b = p["boundary"]
    if (
        any(a["ledger"] != i or a["decision"] != p["identity"] for a in (rec, obj, proof))
        or obj["job"] != p["job"]
        or rec["seconds"] != row["seconds"]
        or rec["seconds"] > p["seconds"]
        or rec["finished"] != row["finish_utc"]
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
        raise ValueError("unbound restores, measurements or charges")
    return obj


def next_job(done, b, pending=None):
    if "verify" in done:
        return None
    if pending:
        return "repair"
    if "seal" not in done:
        return "seal"
    if b["durable"] < COVER:
        return "qualify"
    if b["durable"] < END:
        return "train"
    return next(k for k in POST if k not in done)


def decision(x, w, job, seconds, b, recover, balance, space, intent=None):
    spec = JOBS[job]
    if (
        job != next_job(x.history.done, b, intent)
        or type(seconds) is not int
        or not 120 <= seconds <= spec.cap
    ):
        raise PermissionError("incorrect stage or ticket cap")
    start = b["applied"]
    if not START <= b["durable"] <= start <= END or len(b["tail"]) != start - b["durable"]:
        raise ValueError("incorrect resume coverage")
    if job == "seal" and b != x.trail.describe():
        raise ValueError("different parent")
    if job in POST and (b["durable"] != END or start != END):
        raise PermissionError("endpoint required")
    if job == "qualify" and start > COVER:
        raise ValueError("invalid qualification cursor")
    end = (
        COVER
        if job == "qualify"
        else ext.horizon("train", b, x.prepared["summary"]["slices"])
        if job == "train"
        else start
    )
    summary = x.prepared["summary"]
    return sign(
        c.prior.wire(
            dict(
                window=w["identity"],
                deadline=w["deadline"],
                revision=w["revision"],
                protocol=w["protocol"],
                job=job,
                phase=spec.phase,
                seconds=seconds,
                reserve=spec.reserve,
                prior=x.history.chain,
                recovery=recover,
                repair=intent,
                run=x.parent.run["identity"],
                origin=x.parent.state["identity"],
                control=c.CONTROL,
                boundary=b,
                budget=balance,
                storage=space,
                material=fingerprint(summary),
                start=start,
                end=end,
                schedule=fingerprint(x.prepared["work"][start - START : end - START]),
                natural=c.NATURAL,
                evaluation=x.matched.seal["data"]["evaluation"],
                control_rate=rate(x),
            )
        )
    )


def unclosed(d, row, rows, p, h, recover):
    i = row["id"]
    h.partial.add(i)
    if row["outcome"] == "failed":
        obj = check(read_json(d / "failed" / f"{i}.json"))
        if obj["decision"] != p["identity"] or obj["ledger"] != i:
            raise ValueError("incorrect failure receipt")
    elif not row["finish_utc"] and recover and row == rows[-1]:
        obj = interruption.witness(d, row, p)
        h.recovery = obj
    elif row["outcome"] == "interrupted" and i < rows[-1]["id"]:
        obj = ticket(i + 1)["recovery"]
        if not obj or obj != interruption.witness(d, obj["open_row"], p):
            raise ValueError("different interrupted attempt")
    else:
        raise PermissionError("unresolved binding ticket")
    return obj


def install(x, p, i, data):
    prepared = data["prepared"]
    material.verify_schedule(prepared, x.trail.progress, x.control)
    src = c.origin(x.control.parent, p, i, fingerprint(prepared))
    if (
        data["fork"] != src.state["identity"]
        or data["lineage"] != src.run["identity"]
        or src.state["next"] != x.control.parent.state["next"]
    ):
        raise ValueError("different lineage or supervision")
    x.parent = src
    x.prepared = prepared


def jobs(x, rows, w, recover):
    h = x.history
    if recover != (rows[-1]["finish_utc"] is None):
        raise PermissionError("recovery binds exactly one abandoned attempt")
    account(rows, time())
    for row in rows:
        i = row["id"]
        if i <= c.TAIL:
            continue
        p = ticket(i)
        prefix = interruption.before(rows, row, p["recovery"])
        expected = decision(
            x,
            w,
            p["job"],
            p["seconds"],
            p["boundary"],
            p["recovery"],
            budget(prefix),
            p["storage"],
            p["repair"],
        )
        if p != expected or row["phase"] != p["phase"]:
            raise ValueError("changed admission")
        account(
            prefix, datetime.fromisoformat(row["start_utc"]).timestamp(), p["seconds"], p["reserve"]
        )
        j = p["job"]
        if j in book.TRAIN:
            h.attempts[i] = p
        if row["outcome"] == "completed":
            obj = evidence(i, p)
            if j == "seal":
                install(x, p, i, obj["data"])
            if j not in ("train", "repair") and (j != "qualify" or obj["data"]["applied"] == COVER):
                h.done[j] = i
        else:
            obj = unclosed(x.folder, row, rows, p, h, recover)
        h.chain[str(i)] = obj["identity"]


def training_history(x):
    h = x.history
    src = x.parent
    if x.intent:
        if x.intent["ledger"] not in h.partial:
            raise ValueError("publication not tied to abandoned training")
        x.trail = storage.validate_intent(
            x.folder, x.intent, src, h.attempts, x.prepared["work"], h.partial
        )
    else:
        x.trail = recovery.replay_window(
            x.folder,
            src.config,
            src.run,
            src,
            x.prepared["work"],
            h.attempts,
            verify_boundary(src.config, src.run, src.state),
            START,
            END,
            allow_partial=h.partial,
        )
    ext.validate_rows(x, h.attempts)
    rows = x.trail.rows
    for a, r in zip(rows, x.control.trail.rows):
        if any(a[k] != r[k] for k in ("stream", "update", "depth", "lr_fraction")) or (
            r["stream"] == "text" and a["work"] != r["work"]
        ):
            raise ValueError("control mismatch")
    if len(rows) >= 64:
        x.validate_activity(rows[:64])
        x.validate_activity(rows)
    blocks = elementary.blocks([*x.matched.trail.rows, *rows], rate(x))
    if any(elementary.too_slow(blocks[j : j + 2]) for j in range(len(blocks) - 1)):
        raise PermissionError("consecutive throughput stop")
    saved = {}
    for path in sorted((x.folder / "publications").glob("*.json")):
        pub = check(read_json(path))
        if check(read_json(x.folder / "intents" / path.name)) != pub or (
            pub != x.intent and check(read_json(x.folder / "published" / path.name)) != pub
        ):
            raise ValueError("incorrect publication receipt")
        saved[pub["ledger"]] = pub["state"]
    last = {r["ledger"]: r for r in rows}
    for i, p in h.attempts.items():
        if i in h.partial:
            continue
        data = evidence(i, p)["data"]
        r = last.get(i)
        b = p["boundary"]
        n = (len(x.matched.trail.rows) + data["applied"] - START) // elementary.BLOCK
        if (
            data["chain"] != (r["identity"] if r else b["continuity"])
            or data["applied"] != (r["update"] if r else p["start"])
            or data["checkpoint"] != saved.get(i, b["checkpoint"])
            or data["blocks"] != blocks[:n]
            or data["replayed"] != len(b["tail"])
            or data["reason"] == "throughput-stop"
        ):
            raise ValueError("inconsistent ticket closure")
    for k in h.chain:
        i = int(k)
        if i not in h.attempts:
            p = ticket(i)
            if p["job"] in POST and p["boundary"] != x.trail.describe():
                raise ValueError("endpoint moved")
    if "review" in h.done:
        from . import analysis

        analysis.records(x)


def rate(x):
    # Preserve both the registered historical stop and the equal-exposure comparison.
    actual = 131182592 / sum(r["synchronized_seconds"] for r in x.control.trail.rows)
    return max(x.matched.seal["data"]["control_rate"], actual)


def context(rows, w, recover=False):
    control = c.historical(rows)
    source = control.parent
    initial = verify_boundary(source.config, source.run, source.state)
    trail = recovery.Trail(source.state, initial, (), (), START)
    x = ext.Context(
        c.folder(),
        control.matched,
        source,
        control.prepared,
        book.History({}, {}, {}, set()),
        trail,
    )
    x.control = control
    x.intent = storage.unfinished(x.folder)
    if w:
        jobs(x, rows, w, recover)
    elif rows[-1]["id"] != c.TAIL or recover:
        raise PermissionError("unregistered work")
    if "seal" in x.history.done:
        training_history(x)
    elif x.intent or x.history.attempts or (x.folder / "lineage.json").exists():
        raise PermissionError("no eligible seal")
    return x


def preflight(action, start=None, approve=None):
    rows = entries()
    if not rows or any(not r["finish_utc"] for r in rows):
        raise PermissionError("settle all open work")
    if action != "inspect" and c.folder().exists():
        raise PermissionError("one registration only")
    revision = clean_revision()
    w = read_window() if (c.folder() / "window.json").exists() else None
    x = context(rows, w)
    space = storage.allocation(x.folder, bool(x.intent))
    if clean_revision() != revision or rows != entries():
        raise RuntimeError("source or ledger changed")
    if action == "inspect":
        b = x.trail.describe()
        return dict(
            window=w and w["identity"],
            revision=revision,
            clock=account(rows, time()),
            run=x.parent.run["identity"],
            origin=x.parent.state["identity"],
            parent=c.PARENT,
            control=c.CONTROL,
            ledger=budget(rows),
            storage=space,
            boundary=b,
            done=x.history.done,
            next_job=next_job(x.history.done, b, x.intent),
            material=fingerprint(x.prepared["summary"]),
            natural=c.NATURAL,
            work=x.prepared["summary"]["work"],
        )
    if start != RECEIVED or start < datetime.fromisoformat(rows[-1]["finish_utc"]).timestamp():
        raise PermissionError("use original time after 449")
    draft = authority(start, revision)
    account(rows, time(), JOBS["seal"].cap, JOBS["seal"].reserve)
    if action == "register":
        if approve != draft["identity"]:
            raise PermissionError("missing exact release approval")
        write_json(x.folder / "window.json", draft)
        read_window()
    elif action != "draft":
        raise ValueError("invalid command")
    return draft


def proposal(job, seconds=None, recover=False):
    spec = JOBS[job]
    seconds = spec.cap if seconds is None else seconds
    with exclusive(artifact_home() / "compute.lock"):
        w = read_window()
        rows = entries()
        account(rows, time(), seconds, spec.reserve)
        x = context(rows, w, recover)
        if job in book.TRAIN and (x.folder / "pins" / "endpoint").exists():
            raise PermissionError("immutable endpoint")
        space = storage.allocation(x.folder, bool(x.intent))
    balance = admit_time(spec.phase.removeprefix("iii-"), seconds, recover=recover)
    if balance != budget(rows) or read_window() != w:
        raise RuntimeError("different campaign or source")
    account(rows, time(), seconds, spec.reserve)
    p = decision(
        x, w, job, seconds, x.trail.describe(), x.history.recovery, balance, space, x.intent
    )
    return p, x
