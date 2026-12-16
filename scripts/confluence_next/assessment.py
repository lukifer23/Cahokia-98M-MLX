"""Use the original native review, then independently join all three references."""

from collections import Counter
from time import monotonic

from cahokia.iii.artifacts import check, read_json, sign, write_json
from cahokia.iii.config import fingerprint
from cahokia.iii.evaluation import evaluate
from cahokia.iii.manager import verify_chain
from cahokia.iii.protocol import Review, validate, verify_scope
from cahokia.iii.provenance import binding
from scripts.confluence import release, spec
from scripts.confluence.review import focused, decision
from scripts.confluence_analysis import audit, managed, standard, supplement, training
from scripts.iii_pair import window
from scripts.iii_refine import study
from . import admit, material


def verified_record(done, run, state):
    row = done["review-repair"]
    p = managed.ticket(row)
    result = managed.evidence(row)["data"]
    key = result["review"]
    record = check(read_json(admit.folder() / "reviews" / (key + ".json")), key)
    if (
        p["run"] != run["identity"]
        or p["boundary"]["checkpoint"] != state["identity"]
        or record["binding"]
        != dict(binding(run, state), ledger=row, decision=p["identity"])
    ):
        raise ValueError("wrong review binding")
    validate(record)
    verify_scope(record, p["review"])
    return record, result


def reconcile(practice, trail, guard):
    """Reconstruct the accepted material in applied order, including all replenishments."""
    p = trail.progress
    if trail.pending or (
        p.update,
        p.cursor.text_steps,
        p.cursor.event_steps,
        p.cursor.stage,
        p.exposure["natural"],
    ) != (spec.END, 25879, 2352, 0, 106000384):
        raise ValueError("missing corrected work")
    seal = practice.material
    natural = []
    events = material.EventAudit()
    exposure = Counter()
    for j, (r, expected) in enumerate(
        zip(trail.rows, window.trial()["order"], strict=True)
    ):
        if not j % 32:
            guard()
        if r["work"] != seal["work"][j] or any(
            r[k] != expected[k] for k in ("update", "stream", "depth", "lr_fraction")
        ):
            raise ValueError("schedule changed")
        exposure.update(r["exposure"])
        idx = expected["index"]
        if r["stream"] == "text":
            work = fingerprint(
                [r["depth"], *practice.corpus.batch(idx * 4096, 4096, 1024)]
            )
            if r["work"] != work or work != expected["work"][0]:
                raise ValueError("different packed natural material")
            natural.append(work)
        else:
            batch = practice.batch(idx)
            if batch.identity != r["work"] or dict(batch.exposure()) != r["exposure"]:
                raise ValueError("changed procedural work")
            events.add(
                batch,
                practice.corpus.tokenizer,
                practice.engine,
                practice.blocked,
                practice.forbidden,
                expected=r,
            )
    summary = events.finish()
    if (
        len(natural) != 2816
        or fingerprint(natural) != seal["natural"]
        or any(fingerprint(v) != fingerprint(seal[k]) for k, v in summary.items())
        or exposure["natural"] != 11534336
        or exposure["rows"] != 4096
    ):
        raise ValueError("incomplete matched exposure")
    return dict(
        applied=len(trail.rows),
        exposure=dict(exposure),
        natural=seal["natural"],
        work=fingerprint(seal["work"]),
        accepted=fingerprint(summary),
        chain=trail.state["chain"],
    )


def assess(plan, i, run, stepper, refs, practice, trail, guard, done):
    start = monotonic()
    state = trail.state
    corpus = practice.corpus
    engine = practice.engine
    parent, control = refs["parent"].review, refs["control"].review
    net = stepper.model
    costs = {}

    def status(key):
        costs[key] = monotonic() - start
        write_json(
            managed.home() / "progress" / f"{i}.json",
            sign(
                dict(
                    ledger=i,
                    decision=plan["identity"],
                    completed=costs,
                    elapsed=costs[key],
                    checkpoint=state["identity"],
                )
            ),
            replace=True,
        )
        guard()

    status("restore")
    if plan["job"] == "review-repair":
        ctx = dict(binding(run, state), decision=plan["identity"], ledger=i)
        record = evaluate(net, corpus, Review(), ctx, guard=guard)
        verify_scope(record, plan["review"])
        write_json(admit.folder() / "reviews" / (record["identity"] + ".json"), record)
        status("standard")
        companion = focused(net, corpus.tokenizer, engine, guard)
        status("focused")
        audit.validate_focus(companion, study.prior())
        verdict = decision(record, companion, parent, control)
        status("decision")
        return dict(
            review=record["identity"],
            focus=companion,
            decision_result=verdict,
            costs=costs,
        )
    if plan["job"] != "verify-repair":
        raise ValueError("unregistered assessment")
    record, prior = verified_record(done, run, state)
    verify_scope(record, plan["review"])
    companion = prior["focus"]
    audit.validate_focus(companion, study.prior())
    result = audit.verify_decision(
        record, companion, prior["decision_result"], parent, control
    )
    status("decision")
    match = {name: standard.paired(x.review, record) for name, x in refs.items()}
    earlier = {
        "confluence": release.evidence("review")["focus"],
        "control": managed.evidence(done["inspect-control"])["data"]["focus"],
    }
    comparison = {
        name: supplement.focus_pairs(value, companion)
        for name, value in earlier.items()
    }
    status("paired")
    verify_chain(refs["parent"].directory, refs["parent"].state, refs["parent"].run)
    exposure = reconcile(practice, trail, guard)
    gradients = training.gradients(trail.rows)
    status("material")
    return dict(
        verified=state["identity"],
        standard=result,
        paired=match,
        focus_delta=comparison,
        exposure=exposure,
        gradients=gradients,
        costs=costs,
    )
