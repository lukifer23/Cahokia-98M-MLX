"""Compare real, distinct lineages on matched documents, prompts and request identities."""

from cahokia.iii.artifacts import check, read_json
from cahokia.iii.protocol import gates, minimums, validate, verify_scope, DRAWS
from cahokia.iii.provenance import binding
from scripts import iii_extension_analysis as effects
from scripts.binding import analysis as original
from scripts.confluence_analysis import (
    audit,
    standard,
    managed,
    patterns,
    training,
    elementary_progress,
    supplement,
    completion,
    crossed,
)
from scripts.iii_refine import study
from scripts.retention import judgment, contrast
from . import custody as c, release


def elementary(record, previous):
    """Same 14 inequalities. Compare the real lineages without rewriting either binding."""
    if previous["binding"]["update"] >= record["binding"]["update"]:
        raise ValueError("missing preceding checkpoint")
    paired = standard.paired(previous, record)
    summary = validate(record)
    minimum = minimums(1)
    flags = dict(gates(record, 0)["criteria"])
    flags.update({k: summary["primary"][k]["hits"] >= n for k, n in minimum.items()})
    flags["substitution_lengths"] = summary["competency"]["substitution"]["lengths_solved"] >= 3
    for d in ("pooled", "python"):
        flags[d + "_retention"] = paired["language"][d]["pooled_relative"] <= 0.02
    if len(flags) != 14:
        raise ValueError("changed elementary conditions")
    passed = all(flags.values())
    return dict(minimum=minimum, criteria=flags, passed=passed, eligible=passed)


def review_result(b, x, record, focus, guard, *, transition):
    from scripts.confluence.review import decision

    verify_scope(record, x.matched.seal["data"]["development"])
    audit.validate_focus(focus, study.prior())
    refs = dict(b.refs, corrected=b.source, elementary=b.control)
    a, d = b.refs["parent"].review, b.refs["control"].review
    verdict = decision(record, focus, a, d)
    measured = audit.verify_decision(record, focus, verdict, a, d)
    previous = x.matched.origin.review
    # Check the cross-lineage implementation against the original, same-run control.
    control = c.binding.control_source(x.control).review
    if (
        elementary(control, previous) != gates(control, 1, previous)
        or elementary(control, previous) != x.control.review_data["development"]["longitudinal"]
    ):
        raise ValueError("historical gate replay mismatch")
    sensitivity = patterns.summarize(record)
    patterns.verify(sensitivity, measured)
    paired, transitions = {}, {}
    for name, source in refs.items():
        guard()
        paired[name] = standard.paired(source.review, record)
        transitions[name] = elementary_progress.transitions(source.review, record)
    rows = x.historical.trail.rows if transition else x.trail.rows
    return dict(
        review=record["identity"],
        standard=measured,
        companion=verdict,
        longitudinal=elementary(record, previous),
        focus=focus,
        focus_delta={
            name: supplement.focus_pairs(managed.evidence(i)["data"]["focus"], focus)
            for name, i in (("corrected", 419), ("elementary", 429))
        },
        patterns=sensitivity,
        paired=paired,
        transitions=transitions,
        records={k: judgment.records(refs[k].review, record) for k in ("corrected", "elementary")},
        gradients=training.gradients(rows),
    )


def records(x, job="review"):
    i = x.history.done[job]
    p = release.ticket(i)
    d = release.evidence(i, p)["data"]
    source = x.incoming if job == "baseline" else x.parent
    state = source.state if job == "baseline" else x.trail.state
    ctx = dict(binding(source.run, state), decision=p["identity"], ledger=i)
    dev = original.load(x.folder, "reviews", d["development"]["review"])
    held = original.load(x.folder, "transfer", d["transfer_review"])
    verify_scope(dev, x.matched.seal["data"]["development"])
    verify_scope(held, p["evaluation"]["transfer"])
    focus = check(read_json(x.folder / "focused" / f"{i}.json"))
    if (
        d["checkpoint"] != ctx["checkpoint"]
        or d["chain"] != state["chain"]
        or any(r["binding"] != ctx for r in (dev, held, focus))
        or focus["measurement"] != d["development"]
        or standard.transfer(held) != d["transfer"]
        or standard.summarize(dev) != d["development"]["standard"]
        or elementary(dev, x.matched.origin.review) != d["development"]["longitudinal"]
        or crossed.summarize(d["observations"]) != d["arithmetic"]
        or contrast.summarize(d["contrasts"]["records"]) != d["contrasts"]["summary"]
        or d["contrasts"]["swapped"] != x.control.review_data["contrasts"]["swapped"]
        or {r["scenario"] for r in dev["roots"]} & {r["scenario"] for r in held["roots"]}
    ):
        raise ValueError("unmatched native assessment")
    return d, dev, held


def compare(x, d, dev, held):
    old = x.control.review_data
    before = c.binding.control_source(x.control).review
    test = original.load(x.control.folder, "transfer", old["transfer_review"])
    a, b = [
        release.evidence(x.history.done["probe-" + key])["data"] for key in ("control", "candidate")
    ]
    original.check_probe(a, old)
    original.check_probe(b, d)
    if [(v["key"], v["depth"]) for v in a["cases"]["rows"]] != [
        (v["key"], v["depth"]) for v in b["cases"]["rows"]
    ] or [(v["work"], v["text"]) for v in a["objective"]] != [
        (v["work"], v["text"]) for v in b["objective"]
    ]:
        raise ValueError("unmatched diagnostic cases")
    paired = original.pairs(before, dev)
    transfer_pairs = original.pairs(test, held)
    pairs = standard.paired(before, dev)
    record = judgment.records(before, dev)
    if record["computations"] != paired["current"]["roots"]:
        raise ValueError("disagreement on paired changes")
    outcome = original.adjudicate(old, d, b, paired, transfer_pairs, pairs["language"])
    start, first, remote = records(x, "baseline")
    return dict(
        outcome=outcome,
        paired=paired,
        transfer_pairs=transfer_pairs,
        draws=DRAWS,
        standard=pairs,
        transfer=standard.paired_transfer(test, held),
        parent=standard.paired(x.control.parent.review, dev),
        parent_endpoints=original.pairs(x.control.parent.review, dev),
        transition=dict(
            standard=standard.paired(first, dev),
            transfer=standard.paired_transfer(remote, held),
            paired=original.pairs(first, dev),
            display=effects.display_pairs(start["contrasts"], d["contrasts"]),
        ),
        records=record,
        states=judgment.paired_states(old["state"], d["state"]),
        display=effects.display_pairs(old["contrasts"], d["contrasts"]),
        arithmetic=effects.crossed_pairs(old["observations"], d["observations"]),
        continuations=completion.paired(a["continuations"]["rows"], b["continuations"]["rows"]),
    )
