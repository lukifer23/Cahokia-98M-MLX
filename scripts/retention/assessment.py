"""Matched Standard review, direct paired comparisons and independent endpoint replay."""

from collections import Counter
from cahokia.iii.artifacts import check, read_json, sign, write_json
from cahokia.iii.config import fingerprint
from cahokia.iii.protocol import Review, gates, verify_scope
from cahokia.iii.provenance import binding
from cahokia.iii.snapshots import inspect
from scripts.confluence_analysis import (
    audit,
    endpoint,
    managed,
    patterns,
    standard,
    supplement,
    training,
    elementary_progress,
)
from scripts.confluence_next import stage_storage, recovery
from scripts.iii_refine import study
from . import book, custody as c, admission, judgment, material


def confirm(x, b, practice, guard):
    """Independently reproduce sealed natural offsets, applied labels, progress and next work."""
    t = x.trail
    p = t.progress
    d = material.build(
        practice.cfg,
        b.corpus,
        practice.engine,
        x.initial,
        b.rows,
        practice.material,
        guard,
        applied=t.rows,
    )
    counts = Counter(x.initial.exposure)
    counts.update(d["stats"]["exposure"])
    counts.update(natural=46215168)
    if (
        fingerprint(d) != fingerprint(x.schedule)
        or t.pending
        or t.state["update"] != material.END
        or t.state["chain"] != t.rows[-1]["identity"]
        or t.state["next"]["work"] != d["next"]
        or p.cursor.in_band(practice.cfg, practice.total)
        or vars(p.cursor) != d["cursor"]
        or counts != p.exposure
        or d["stats"]["remaining"] != p.period_exposure
        or p.exposure["natural"] != 152215552
    ):
        raise ArithmeticError("different training exposure")
    for j in range(9):
        recovery.verify_rebuilt(b.rows[j], t.rows[j])
    if (
        t.rows[0]["matched_cover"]
        != check(read_json(sorted((b.control.directory / "publications").glob("*.json"))[0]))[
            "state"
        ]
        or t.rows[9]["work"] == b.rows[9]["work"]
    ):
        raise ArithmeticError("incorrect matched prefix")
    return dict(
        schedule=fingerprint(d),
        natural=d["natural"],
        accepted=fingerprint(d["stats"]),
        work=fingerprint(d["work"]),
        events=fingerprint(d["events"]),
        chain=t.state["chain"],
        applied=len(t.rows),
        cursor=d["cursor"],
        cover=t.rows[0]["matched_cover"],
    )


def review_result(b, x, record, focus, guard):
    from scripts.confluence.review import decision

    verify_scope(record, x.seal["data"]["development"])
    audit.validate_focus(focus, study.prior())
    refs = dict(b.refs, corrected=b.source, elementary=b.control)
    a, d = b.refs["parent"].review, b.refs["control"].review
    verdict = decision(record, focus, a, d)
    measured = audit.verify_decision(record, focus, verdict, a, d)
    longitudinal = gates(record, 1, x.origin.review)
    sensitivity = patterns.summarize(record)
    patterns.verify(sensitivity, measured)
    paired = {}
    transitions = {}
    for name, source in refs.items():
        guard()
        paired[name] = standard.paired(source.review, record)
        transitions[name] = elementary_progress.transitions(source.review, record)
    deltas = {
        name: supplement.focus_pairs(managed.evidence(i)["data"]["focus"], focus)
        for name, i in (("corrected", 419), ("elementary", 429))
    }
    return dict(
        review=record["identity"],
        standard=measured,
        companion=verdict,
        longitudinal=longitudinal,
        focus=focus,
        focus_delta=deltas,
        patterns=sensitivity,
        paired=paired,
        transitions=transitions,
        records={k: judgment.records(refs[k].review, record) for k in ("corrected", "elementary")},
        gradients=training.gradients(x.trail.rows),
    )


def incoming(x):
    i = x.history.done["review"]
    p = book.ticket(i)
    data = book.evidence(i)["data"]
    admission.check_restore(i, p, data)
    record = check(read_json(c.folder() / "reviews" / (data["review"] + ".json")), data["review"])
    if (
        record["binding"] != dict(binding(x.run, x.trail.state), ledger=i, decision=p["identity"])
        or data["verified"] != x.trail.state["identity"]
        or p["manifest"] != x.seal["identity"]
    ):
        raise ValueError("wrong reviewed candidate")
    verify_scope(record, x.seal["data"]["development"])
    focus = check(read_json(c.folder() / "focused" / f"{i}.json"), data["focused_receipt"])
    if (
        focus["review"] != data["review"]
        or focus["ledger"] != i
        or focus["decision"] != p["identity"]
        or focus["focus"] != data["focus"]
    ):
        raise ValueError("wrong focused receipt")
    return endpoint.Source(x.run, x.trail.state, record, c.folder(), x.origin.config), data


def pin(x, plan):
    from scripts.iii_pair.worker import verify_rolls
    from cahokia.training.milestones import pin_checkpoint

    state = x.trail.state
    cfg = x.origin.config
    path = c.folder()
    verify_rolls(path, cfg, x.run, state)
    stage_storage.check_room(plan["storage"])
    pins = path / "pins"
    key = pins / "endpoint"
    if key.resolve() != key or state["update"] != material.END:
        raise ValueError("invalid pin target")
    if not key.exists():
        if plan["job"] != "review":
            raise ValueError("missing reviewed pin")
        pin_checkpoint(path / "checkpoints", pins, "endpoint")
    if inspect(key, cfg, x.run, expected=state["identity"]) != state:
        raise ValueError("different retained endpoint")
    stage_storage.check_room(plan["storage"])


def review(plan, i, b, x, practice, net, guard, progress):
    from cahokia.iii.evaluation import evaluate
    from scripts.confluence.review import focused

    ctx = dict(ledger=i, decision=plan["identity"])
    progress("pinned")
    exposure = confirm(x, b, practice, guard)
    progress("material")
    record = evaluate(
        net,
        b.corpus,
        Review(),
        dict(binding(x.run, x.trail.state), **ctx),
        guard=guard,
        progress=lambda n, total: progress("standard", roots=n) if n % 64 == 0 else None,
    )
    verify_scope(record, x.seal["data"]["development"])
    dest = c.folder() / "reviews" / (record["identity"] + ".json")
    write_json(dest, record)
    record = check(read_json(dest), record["identity"])
    progress("focused")
    focus = focused(net, b.corpus.tokenizer, practice.engine, guard)
    receipt = sign(dict(**ctx, focus=focus, review=record["identity"]))
    dest = c.folder() / "focused" / f"{i}.json"
    write_json(dest, receipt)
    focus = check(read_json(dest), receipt["identity"])["focus"]
    progress("paired")
    return dict(
        verified=x.trail.state["identity"],
        exposure=exposure,
        focused_receipt=receipt["identity"],
        **review_result(b, x, record, focus, guard),
    )


def verify(plan, b, x, practice, guard, progress):
    from . import diagnostics
    from scripts.confluence_analysis import completion

    exposure = confirm(x, b, practice, guard)
    reserved = material.exclusions(
        b.source.config, b.corpus.tokenizer, practice.engine, b.old, guard
    )
    if fingerprint(reserved) != fingerprint(practice.material):
        raise ValueError("exclusions changed")
    progress("matched")
    candidate, dev = incoming(x)
    replay = review_result(b, x, candidate.review, dev["focus"], guard)
    if exposure != dev["exposure"] or any(
        fingerprint(v) != fingerprint(dev[k]) for k, v in replay.items()
    ):
        raise ValueError("independent review disagrees")
    progress("verified-standard")
    observed = {}
    for name, source in (("candidate", candidate), ("control", b.control)):
        for job in ("probe", "transfer"):
            kind = job + "-" + name
            if kind not in x.history.done and name == "control":
                continue
            i = x.history.done[kind]
            ticket = book.ticket(i)
            data = book.evidence(i)["data"]
            if data["source"] != source.describe() or ticket["manifest"] != x.seal["identity"]:
                raise ValueError("unmatched assessment arm")
            if name == "candidate":
                admission.check_restore(i, ticket, data)
            else:
                proof = check(read_json(c.home() / "restored" / f"{i}.json"), data["restore"])
                if (
                    proof["ledger"] != i
                    or proof["decision"] != ticket["identity"]
                    or proof["run"] != source.run["identity"]
                    or proof["checkpoint"] != c.CONTROL
                    or proof["tensors"] != source.state["tensors"]
                    or proof["proof"] != source.state["next"]
                    or proof["loaded"] != c.CONTROL
                ):
                    raise ValueError("unmatched control proof")
            if job == "probe":
                diagnostics.replay_probe(data)
            else:
                diagnostics.transfer_record(ticket, i, source, data)
            observed[kind] = data
            progress(kind)
            guard()
    probe = observed["probe-candidate"]
    held = observed["transfer-candidate"]
    comparisons = {}
    if "probe-control" in observed:
        comparisons["probe"] = judgment.comparison(observed["probe-control"], probe)
    if "transfer-control" in observed:
        original = observed["transfer-control"]

        def get(r):
            k = r["transfer"]
            return check(read_json(c.folder() / "transfer" / (k + ".json")), k)

        comparisons["transfer"] = standard.paired_transfer(get(original), get(held))
        comparisons["completion"] = completion.paired(
            original["completion"]["rows"], held["completion"]["rows"]
        )
    return dict(
        verified=candidate.state["identity"],
        exposure=exposure,
        review=dev["review"],
        verdict=judgment.targets(dev, probe, held),
        comparisons=comparisons,
        control=b.control.describe(),
        manifest=x.seal["identity"],
    )


def assess(plan, i, b, x, practice, stepper, guard, progress):
    pin(x, plan)
    job = plan["job"]
    if job == "review":
        return review(plan, i, b, x, practice, stepper.model, guard, progress)
    if job == "verify":
        return verify(plan, b, x, practice, guard, progress)
    from . import diagnostics

    source, dev = incoming(x)
    if job.endswith("-control"):
        source = b.control
        dev = managed.evidence(429)["data"]
    if job.startswith("probe-"):
        return diagnostics.probe(
            plan, i, b, x, practice, stepper, source, dev["focus"], guard, progress
        )
    if job.startswith("transfer-"):
        return diagnostics.held(plan, i, b, practice, stepper.model, source, guard, progress)
    raise ValueError("unregistered review")
