"""Build the fork only from the signed correction. Bind actual work and journal ancestry."""

from dataclasses import dataclass
from time import time

from cahokia.iii.accounting import entries, budget, admit_time
from cahokia.iii.artifacts import check, read_json
from cahokia.iii.config import fingerprint
from cahokia.iii.protocol import Review, validate, verify_scope, TIERS
from cahokia.iii.provenance import binding, clean_revision
from cahokia.iii.snapshots import inspect
from cahokia.iii.state import verify_boundary
from scripts.confluence_analysis import endpoint, managed
from scripts.confluence_next import admit, elementary, recipe, recovery
from . import book, custody as c
from .material import BASE, END, CHECKS

QUALIFIED = BASE + 64


@dataclass(frozen=True)
class Inputs:
    source: endpoint.Source
    control: endpoint.Source
    selector: dict
    first: dict

    def describe(self):
        s = self.source
        return c.wire(
            dict(
                corrected=s.describe(),
                elementary=self.control.describe(),
                selector=self.selector["identity"],
                first=self.first,
                config=s.config.identity,
                data=s.run["data"],
                tokenizer=s.run["tokenizer"],
                targets=s.run["targets"],
                inventory=s.config.model.summary(),
            )
        )


def inputs():
    cfg = recipe.config()
    run = check(read_json(admit.folder() / "lineage.json"), c.ANCESTOR)

    def read(path, pin, key, review):
        state = check(read_json(path / "pins" / pin / "state.json"), key)
        record = check(read_json(path / "reviews" / (review + ".json")), review)
        if state["lineage"] != run["identity"] or record["binding"]["checkpoint"] != key:
            raise ValueError("changed historical anchor")
        return endpoint.Source(run, state, record, path, cfg)

    source = read(admit.folder(), "endpoint", c.CORRECTION, c.REVIEW)
    control = read(elementary.folder(), "overnight", c.CONTROL, c.ASSESSMENT)
    c.anchors(source.describe(), control.describe())
    if source.state["tensors"] != c.TENSORS or control.state["parent"] != c.PREVIOUS:
        raise ValueError("unverified foundation or control")
    return Inputs(
        source,
        control,
        dict(identity=managed.ticket(427)["selector"]),
        managed.evidence(427)["data"]["advanced"],
    )


def check_restore(i, p, data):
    proof = check(read_json(c.home() / "restored" / f"{i}.json"), data["restore"])
    b = p["boundary"]
    if (
        proof["ledger"] != i
        or proof["decision"] != p["identity"]
        or proof["run"] != p["run"]
        or proof["checkpoint"] != b["checkpoint"]
        or proof["tensors"] != b["tensors"]
        or proof["proof"] != b["next"]
    ):
        raise ValueError("restoration outside the approved boundary")
    return proof


def stage_source(refs, run, seal, i):
    ticket = book.ticket(i)
    record = book.evidence(i)["data"]
    proof = check_restore(i, ticket, record)
    state = c.initial_state(refs, run, ticket, i)
    path = c.folder() / "origins" / str(i)
    cfg = refs.source.config
    if (
        proof["loaded"] != state["identity"]
        or record["state"] != state["identity"]
        or inspect(path, cfg, run, expected=state["identity"]) != state
        or ticket["manifest"] != seal["identity"]
        or proof["advanced"] != refs.first
        or record["first"] != refs.first
        or record["review"] == c.REVIEW
    ):
        raise ValueError("changed incoming fork proof")
    review = check(
        read_json(c.folder() / "reviews" / (record["review"] + ".json")), record["review"]
    )
    verify_scope(review, seal["data"]["development"])
    if review["binding"] != dict(binding(run, state), ledger=i, decision=ticket["identity"]):
        raise ValueError("unbound pre-training assessment")
    c.same_review(refs.source.review, review)
    origin = endpoint.Source(run, state, review, c.folder(), cfg)
    initial = verify_boundary(cfg, run, state).advance(cfg, run["targets"], review["identity"])
    if record["cursor"] != vars(initial.cursor):
        raise ValueError("changed stage transition")
    return origin, initial


def validate_journal(trail, schedule, h, origin):
    steps = {}
    for offset, row in enumerate(trail.rows):
        i = row["ledger"]
        steps[i] = row
        if offset == 0:
            from .reproducibility import validate_opening

            validate_opening(row, h.attempts[i])
        if row["stream"] == "event":
            if fingerprint(row["exposure"]) != schedule["events"][offset // 10]:
                raise ValueError("changed labels")
        elif row["exposure"] != dict(natural=4096):
            raise ValueError("changed natural supervision")
        if offset < 9 and row["stream"] != "text":
            raise ValueError("unmatched first steps")
        if row["health"]:
            u = row["update"] - 1
            health = check(read_json(c.folder() / "periodic" / f"{i}-{u}.json"), row["health"])
            review = health["review"]
            validate(review)
            if review["protocol"] != Review(roots=TIERS["health"]).identity or review[
                "binding"
            ] != dict(
                run=origin.run["identity"],
                ledger=i,
                decision=h.attempts[i]["identity"],
                chain=row["previous"],
                update=u,
            ):
                raise ValueError("unbound health panel")
        if bool(row.get("intermediate")) != (row["update"] - BASE - 1 in CHECKS):
            raise ValueError("missing or unexpected fixed retention check")
        if row.get("intermediate"):
            from .monitor import validate_check

            validate_check(row, origin.run["identity"], h.attempts[i]["evaluation"])
    for i, p in h.attempts.items():
        if p["schedule"] != fingerprint(schedule["work"][p["start"] - BASE : p["end"] - BASE]) or p[
            "end"
        ] != (QUALIFIED if p["job"] == "qualify" else END):
            raise ValueError("wrong training horizon")
        if i in h.partial:
            continue
        d = book.evidence(i)["data"]
        proof = check_restore(i, p, d)
        last = steps.get(i)
        if (
            proof["loaded"] != p["boundary"]["checkpoint"]
            or d["applied"] != (last["update"] if last else p["start"])
            or d["chain"] != (last["identity"] if last else p["boundary"]["continuity"])
            or d["replayed"] != len(p["boundary"]["tail"])
            or d["blocks"]
            != elementary.blocks(trail.rows[: d["applied"] - BASE], p["control_rate"])
            or proof["advanced"]
            != (p["inputs"]["first"] if p["boundary"]["durable"] == BASE else None)
        ):
            raise ValueError("wrong training evidence")
        if d["reason"] == "throughput-stop":
            raise PermissionError("throughput stop requires investigation")
    n = trail.state["update"] - BASE
    if n and trail.state["next"]["work"] != (
        schedule["work"][n] if n < len(schedule["work"]) else schedule["next"]
    ):
        raise ValueError("different durable successor")


@dataclass
class Context:
    history: book.History
    refs: Inputs
    seal: dict | None = None
    run: dict | None = None
    origin: endpoint.Source | None = None
    initial: object = None
    trail: object = None

    @property
    def schedule(self):
        return self.seal["data"]["schedule"]


def context(h, refs):
    x = Context(h, refs)
    if "seal" not in h.done:
        return x
    i = h.done["seal"]
    x.seal = book.evidence(i)
    plan = book.ticket(i)
    if plan["protocol"] != c.protocol() or plan["inputs"] != refs.describe():
        raise ValueError("changed protocol or inputs")
    x.run = c.lineage(refs, x.seal, plan)
    if "fork" not in h.done:
        return x
    x.origin, x.initial = stage_source(refs, x.run, x.seal, h.done["fork"])
    x.trail = recovery.replay_window(
        c.folder(),
        x.origin.config,
        x.run,
        x.origin,
        x.schedule["work"],
        h.attempts,
        x.initial,
        BASE,
        END,
        allow_partial=h.partial,
    )
    validate_journal(x.trail, x.schedule, h, x.origin)
    return x


def proposal(job, seconds=None, recover=False):
    rows = entries()
    h = book.history(rows, recover)
    spec = book.require(job, h.done)
    seconds = book.duration(job, seconds)
    if h.recovery and h.recovery["job"] != job:
        raise PermissionError("reconcile the prior operation first")
    actual = admit_time(spec.phase.removeprefix("iii-"), seconds, recover=recover)
    if actual != budget(rows):
        raise RuntimeError("campaign changed")
    revision = clean_revision()
    refs = inputs()
    x = context(h, refs)
    scripts = c.sources()
    extras = {}
    if x.seal:
        material = x.seal["data"]
        schedule = x.schedule
        extras = dict(
            manifest=x.seal["identity"],
            accepted=fingerprint(schedule["stats"]),
            natural=schedule["natural"],
            order=schedule["order"],
            run=x.run["identity"],
            evaluation=material["evaluation"],
            control_rate=material["control_rate"],
        )
        from .amendment import verify_transition

        extras["transition"] = verify_transition(x.run["experiment"], scripts, h.chain)
        if (
            schedule["work"][0] != refs.first["work"]
            or schedule["next"] != refs.control.state["next"]["work"]
        ):
            raise ValueError("changed matched endpoints")
        if job == "fork":
            source = refs.source
            b = recovery.Trail(
                source.state, verify_boundary(source.config, source.run, source.state), (), (), BASE
            )
            extras.update(boundary=b.describe(), start=BASE, end=BASE)
        else:
            t = x.trail
            start = t.progress.update
            if job == "diagnose-cover":
                from .reproducibility import prior

                extras["diagnostic"] = prior(h, t)
                end = start
            elif job in book.TRAIN:
                from .reproducibility import opening

                if t.state["update"] == BASE:
                    extras["opening"] = opening(h)
                end = QUALIFIED if job == "qualify" else END
                if start > end or (c.folder() / "pins" / "endpoint").exists():
                    raise PermissionError("closed or exceeded candidate")
            else:
                if (
                    t.pending
                    or start != END
                    or t.state["next"]
                    != refs.control.state["next"] | {"loss": t.state["next"]["loss"]}
                ):
                    raise PermissionError("assessment requires the exact durable matched endpoint")
                end = start
            extras.update(
                start=start,
                end=end,
                boundary=t.describe(),
                schedule=fingerprint(schedule["work"][start - BASE : end - BASE]),
            )
            if job.endswith("-control"):
                extras["evaluate"] = refs.control.describe()
            elif job not in book.TRAIN:
                extras["evaluate"] = dict(
                    checkpoint=t.state["identity"], tensors=t.state["tensors"]
                )
    book.measure(rows, time(), seconds, spec.reserve)
    return (
        c.wire(
            c.sign(
                dict(
                    window=c.WINDOW["identity"],
                    deadline=c.DEADLINE,
                    protocol=c.protocol(),
                    job=job,
                    phase=spec.phase,
                    seconds=seconds,
                    reserve=spec.reserve,
                    prior=h.chain,
                    recovery=h.recovery,
                    budget=actual,
                    storage=book.allocation(job in book.TRAIN),
                    inputs=refs.describe(),
                    revision=revision,
                    scripts=scripts,
                    **extras,
                )
            )
        ),
        x,
    )
