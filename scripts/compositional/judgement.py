"""Recover exact native reviews. Keep the historical gates and the matched comparison distinct."""

from cahokia.iii.artifacts import check, read_json
from cahokia.iii.config import fingerprint
from cahokia.iii.protocol import verify_scope, DRAWS
from cahokia.iii.provenance import binding
from scripts import iii_extension_analysis as display
from scripts.binding import analysis, custody
from scripts.confluence_analysis import completion, crossed, standard
from scripts.deliberation import judgement as inherited, release as closed, score
from scripts.retention import contrast, judgment
from . import effects, policy, release


def read(x, job):
    return release.evidence(x.history.done[job])["data"]


def previous(x, job):
    return closed.evidence(x.frozen.history.done[job])["data"]


def records(x, job="review"):
    idx = x.history.done[job]
    p = release.ticket(idx)
    d = release.evidence(idx, p)["data"]
    src = x.incoming if job == "baseline" else x.parent
    state = src.state if job == "baseline" else x.trail.state
    ctx = dict(binding(src.run, state), decision=p["identity"], ledger=idx)
    dev = analysis.load(x.folder, "reviews", d["development"]["review"])
    held = analysis.load(x.folder, "transfer", d["transfer_review"])
    verify_scope(dev, x.matched.seal["data"]["development"])
    verify_scope(held, p["evaluation"]["transfer"])
    focus = check(read_json(x.folder / "focused" / f"{idx}.json"))
    if (
        d["observed"] != state["identity"]
        or d["chain"] != state["chain"]
        or d["checkpoint"]
        != (x.parent.state["identity"] if job == "baseline" else state["identity"])
        or d["composition"] is not False
        or d["transition"] != (job == "baseline")
        or any(r["binding"] != ctx for r in (dev, held, focus))
        or focus["measurement"] != d["development"]
        or standard.transfer(held) != d["transfer"]
        or standard.summarize(dev) != d["development"]["standard"]
        or inherited.elementary(dev, x.matched.origin.review) != d["development"]["longitudinal"]
        or crossed.summarize(d["observations"]) != d["arithmetic"]
        or contrast.summarize(d["contrasts"]["records"]) != d["contrasts"]["summary"]
        or d["contrasts"]["swapped"] != x.control.review_data["contrasts"]["swapped"]
        or {r["scenario"] for r in dev["roots"]} & {r["scenario"] for r in held["roots"]}
    ):
        raise ValueError("native or transfer review mismatch")
    return d, dev, held


def native(x):
    d, dev, held = records(x)
    origin, start, start_transfer = records(x, "baseline")
    matched, prev, prev_transfer = inherited.records(x.frozen)
    old = x.control.review_data
    equal = custody.control_source(x.control).review
    equal_transfer = analysis.load(x.control.folder, "transfer", old["transfer_review"])
    probe = read(x, "probe")
    control = previous(x, "probe-control")
    former = previous(x, "probe-candidate")

    def cases(record):
        return [(v["key"], v["depth"]) for v in record["cases"]["rows"]]

    def work(records):
        return [(v["work"], v["text"], v["depth"], v["update"]) for v in records]

    for observed, ref in ((probe, d), (control, old), (former, matched)):
        analysis.check_probe(observed, ref)
        if cases(observed) != cases(probe):
            raise ValueError("different intervention scope")
    for name, ref in (("extension", custody.CONTROL), ("previous", policy.COMPARATOR)):
        current = probe["matched_objective"][name]
        if current["checkpoint"] != ref or work(current["rows"]) != work(probe["objective"]):
            raise ValueError("diagnostic data mismatch")
    if work(probe["previous_objective"]) != work(former["objective"]):
        raise ValueError("different historical gradient work")

    def compare(a, left, right):
        pairs = analysis.pairs(left, dev)
        state = judgment.records(left, dev)
        if state["computations"] != pairs["current"]["roots"]:
            raise ValueError("different paired state counts")
        return dict(
            standard=standard.paired(left, dev),
            transfer=standard.paired_transfer(right, held),
            paired=pairs,
            transfer_pairs=analysis.pairs(right, held),
            records=state,
            states=judgment.paired_states(a["state"], d["state"]),
            display=display.display_pairs(a["contrasts"], d["contrasts"]),
            arithmetic=display.crossed_pairs(a["observations"], d["observations"]),
        )

    reference = compare(old, equal, equal_transfer)
    previous_pairs = compare(matched, prev, prev_transfer)
    for evidence, review in ((reference, control), (previous_pairs, former)):
        evidence["continuations"] = completion.paired(
            review["continuations"]["rows"], probe["continuations"]["rows"]
        )
    outcome = analysis.adjudicate(
        old,
        d,
        probe,
        reference["paired"],
        reference["transfer_pairs"],
        reference["standard"]["language"],
    )
    language = {
        k: previous_pairs["standard"]["language"][k]["pooled_relative"] <= 0.01
        for k in ("pooled", "python")
    }
    return dict(
        outcome=outcome,
        language=language,
        draws=DRAWS,
        control=reference,
        previous=previous_pairs,
        origin=compare(origin, start, start_transfer),
        parent=standard.paired(x.control.parent.review, dev),
        parent_endpoints=analysis.pairs(x.control.parent.review, dev),
    )


def independent(groups, control, previous, new):
    registered = score.compare(groups, control, new)
    paired = score.compare(groups, previous, new)
    arms = [effects.index(a["primary"]) for a in (previous, new)]
    extra = effects.comparison(groups, *arms, historical=True)
    diagnostics = {
        k: effects.mechanisms(groups, a["primary"])
        for k, a in (("previous", previous), ("candidate", new))
    }
    if (
        paired["paired"]["autonomous"]["before"] != 33
        or registered["paired"]["autonomous"]["before"] != 52
        or diagnostics["previous"]["cells"]["state/marker"]["helpful"] != 239
        or diagnostics["previous"]["cells"]["state/marker"]["harmful"] != 57
        or extra["all/required"]["before"] != 466
        or extra["all/required"]["after"]
        != paired["summary"]["candidate"]["cells"]["all/required"]["strict"]
        or paired["summary"]["control"]["cells"]["all/direct"]["called"] != 404
        or paired["summary"]["control"]["cells"]["all/required"]["historical"] != 555
    ):
        raise ValueError("incorrect independent baseline or strict count")
    return dict(registered=registered, matched=paired, paired=extra, mechanisms=diagnostics)


def decision(native, independent, new):
    mandatory = dict(
        inherited=native["outcome"]["passed"],
        independent=independent["registered"]["passed"],
        pooled=native["language"]["pooled"],
        python=native["language"]["python"],
    )
    scientific = all(mandatory.values())
    claim = new["claim"]
    return dict(
        criteria=mandatory,
        scientific=scientific,
        ordered_claim=claim,
        eligible=scientific and claim,
        continuation=False,
        decision=native,
        independent=independent,
        fresh=new,
        identity_checks=fingerprint([native, independent, new]),
    )
