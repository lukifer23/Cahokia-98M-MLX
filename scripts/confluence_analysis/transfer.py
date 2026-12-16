"""Read-only followup on verified endpoints, never part of an eligibility decision."""

from pathlib import Path
from time import monotonic

from cahokia.iii.artifacts import check, read_json, sha, sign, write_json
from cahokia.iii.protocol import Review, scope, verify_scope
from cahokia.iii.provenance import binding
from cahokia.iii.snapshots import digests
from scripts.confluence_next import admit, recipe
from scripts.iii_pair import window
from . import (
    overlap,
    completion,
    endpoint,
    managed,
    probe,
    retention,
    standard,
    gradients,
)

VERSION = "confluence-transfer-v1"
TRANSFER = Review(split="transfer")
ARMS = ("parent", "control", "confluence", "corrected")
DIAG = "diagnose-corrected"


def policy():
    return sha(Path(__file__).resolve().parents[2] / "docs/iii/TRANSFER.md")


def target(job):
    if job == DIAG:
        return "corrected"
    if job not in {"transfer-" + arm for arm in ARMS}:
        raise ValueError("unknown non-gating operation")
    return job.removeprefix("transfer-")


def corrected(refs, archive, done):
    from scripts.confluence_next.assessment import verified_record

    cfg = recipe.config()
    run, trail, mat = admit.load_boundary(cfg, refs["parent"], archive, done)
    admit.check_endpoint(trail, run, cfg, refs["parent"], done)
    review, result = verified_record(done, run, trail.state)
    source = endpoint.Source(run, trail.state, review, admit.folder(), cfg)
    verified = managed.evidence(done["verify-repair"])["data"]
    if (
        verified["verified"] != source.state["identity"]
        or verified["standard"]["identity"] != review["identity"]
        or verified["standard"]["checkpoint"] != source.state["identity"]
        or verified["exposure"]["chain"] != source.state["chain"]
        or verified["exposure"]["natural"] != mat["natural"]
        or verified["exposure"]["applied"] != 3072
    ):
        raise ValueError("incomplete verified comparison")
    return source, mat, result["focus"]


def check_scope(s, dev_panel):
    if (
        s["protocol"] != TRANSFER.identity
        or s["tier"] != "science"
        or s["gate_protocol"] is not False
        or s["rehearsal"] is not None
        or s["familiar_prefix"] is not None
        or s["roots"] != 768
        or s["presentations"] != 5696
        or s["labels"] != 209164
        or s["panel"] == dev_panel
        or len(s["groups"]) != 7
        or set(s["groups"].values()) != {24}
    ):
        raise ValueError("ineligible transfer scope")


def prepare(job, refs, corpus, engine, archive, done):
    arm = target(job)
    last, mat, _ = corrected(refs, archive, done)
    sources = dict(refs, corrected=last)
    spec = dict(
        version=VERSION,
        policy=policy(),
        arm=arm,
        corrected=last.describe(),
        material=last.run["experiment"]["seal"],
        protocol=admit.policy(),
    )
    if job == DIAG:
        panel, _ = retention.inputs(sources, corpus, engine)
        audit = managed.evidence(done["audit"])["data"]
        if panel != managed.evidence(done["inspect-retention"])["data"][
            "material"
        ] or not set(map(tuple, audit["crossed"]["edges"])).issubset(
            set(map(tuple, mat["blocked"]))
        ):
            raise ValueError("changed diagnostic inputs or exclusions")
        spec.update(
            routing=panel,
            crossed=audit["crossed"]["material"],
            corrected_derivatives=gradients.panel(window.trial()["order"], mat["work"]),
        )
    else:
        s = scope(sources[arm].config, corpus, TRANSFER)
        check_scope(s, last.review["panel"])
        if any(s["documents_id"] != x.review["documents_id"] for x in sources.values()):
            raise ValueError("different development documents")
        spec.update(
            transfer=s,
            completion=completion.material(corpus),
            overlap=overlap.scope(corpus),
        )
        for previous in ARMS[: ARMS.index(arm)]:
            prior = managed.ticket(done["transfer-" + previous])
            if (
                prior["study"] != dict(spec, arm=previous)
                or prior["references"] != {k: x.describe() for k, x in refs.items()}
                or prior["scripts"] != managed.sources()
            ):
                raise ValueError("changed transfer experiment")
    return dict(study=spec), admit.allocation(last.config)


def depth_effects(depth, roles):
    """Keep both displays and all six directed queries together in each paired group."""
    out = {}
    for form in ("ordinary", "deducted", "away"):
        middle = depth[form + "/2"]["hits"]
        if middle != roles[form]["hits"][:8]:
            raise ValueError("depth-two outcomes differ from the role panel")
        for d in (1, 2, 3):
            key = f"{form}/{d}"
            v = depth[key]
            if (
                v["groups"] != 8
                or v["n"] != 96
                or len(v["hits"]) != 8
                or sum(v["hits"]) != v["joint"]
                or any(type(z) is not int or not 0 <= z <= 12 for z in v["hits"])
            ):
                raise ValueError("incorrect paired depth support")
            if d != 2:
                out[key] = standard.changes(
                    [(a - b) / 12 for a, b in zip(v["hits"], middle, strict=True)],
                    "matched-depth/" + key,
                )
    return out


def preserve(path, plan, observations):
    """Pair persisted JSON on both sides and retain measurements if aggregation fails."""
    row = plan["budget"]["tail"] + 1
    record = sign(dict(ledger=row, decision=plan["identity"], data=observations))
    target = path / "measured" / f"{row}.json"
    write_json(target, record)
    loaded = check(read_json(target), record["identity"])
    return dict(loaded["data"], measured=loaded["identity"])


def diagnose(
    plan,
    source,
    stepper,
    selector,
    refs,
    corpus,
    engine,
    done,
    focus,
    practice,
    guard,
    progress,
    costs,
):
    from . import crossed, reading

    spec = plan["study"]
    audit = managed.evidence(done["audit"])["data"]
    panel, plans = retention.inputs(dict(refs, corrected=source), corpus, engine)
    if spec["routing"] != panel or spec["crossed"] != audit["crossed"]["material"]:
        raise ValueError("wrong diagnostic panel")
    out = probe.observe(
        "corrected",
        source,
        stepper,
        selector,
        refs["parent"],
        corpus,
        engine,
        audit,
        guard,
        progress,
        costs,
        focus=focus,
    )
    roots = crossed.generate(set(map(tuple, audit["excluded"])))
    net = stepper.model
    net.eval()
    tok = corpus.tokenizer
    out["numerical"] = reading.collect(
        net, tok, engine, roots, out["observations"], guard
    )
    progress("numerical")
    out["routing"] = retention.routes(
        net,
        plans,
        source.review,
        tok,
        engine,
        guard,
        lambda n: progress(retention_roots=n),
    )
    progress("routing", retention_roots=256)
    alternate = gradients.decompose(
        stepper, corpus, practice.material, practice.batch, guard
    )
    if any(
        (new["depth"], new["event"]) != (old["depth"], old["event"])
        or new["matched"] == old["matched"]
        or {k: new[k] for k in ("depth", "event", "matched")} != bound
        or new["text_norm"] != old["text_norm"]
        for new, old, bound in zip(
            alternate, out["derivatives"], spec["corrected_derivatives"], strict=True
        )
    ):
        raise ArithmeticError("unmatched corrected event derivatives")
    out["corrected_derivatives"] = alternate
    progress("corrected-derivatives")
    from . import supplement

    out = preserve(managed.home(), plan, out)
    out["paired"] = {}
    out["depth_effects"] = {
        "corrected": depth_effects(out["depth"], out["roles"]["summary"])
    }
    for arm, ref in refs.items():
        prior = managed.evidence(done["inspect-" + arm])["data"]
        if prior["source"] != ref.describe():
            raise ValueError("wrong diagnostic reference")
        out["paired"][arm] = supplement.paired(prior, out)
        out["depth_effects"][arm] = depth_effects(
            prior["depth"], prior["roles"]["summary"]
        )
        guard()
    progress("paired")
    return out


def evaluate_transfer(plan, i, source, net, corpus, guard, progress):
    from cahokia.iii.evaluation import evaluate, language

    spec = plan["study"]
    check_scope(spec["transfer"], source.review["panel"])
    ctx = dict(binding(source.run, source.state), decision=plan["identity"], ledger=i)
    record = evaluate(
        net,
        corpus,
        TRANSFER,
        ctx,
        guard=guard,
        progress=lambda n, total: progress(transfer_roots=n) if n % 64 == 0 else None,
    )
    verify_scope(record, spec["transfer"])
    standard.transfer(record)
    if {r["scenario"] for r in record["roots"]} & {
        r["scenario"] for r in source.review["roots"]
    }:
        raise ValueError("development scenario in transfer")
    write_json(managed.home() / "transfer" / (record["identity"] + ".json"), record)
    progress("transfer")
    by_depth = {}
    for depth in (2, 1, 3):
        docs = (
            record["documents"]
            if depth == 2
            else language(net, corpus, depth, guard=guard)
        )
        measures = retention.document_changes(
            source.review["documents"], docs, identical=depth == 2
        )
        by_depth[str(depth)] = dict(documents=docs, **measures)
        progress("language-" + str(depth))
    outputs = completion.measure(
        net, corpus, spec["completion"], guard, lambda n: progress(documents=n)
    )
    progress("completion")
    result = dict(transfer=record["identity"], depths=by_depth, completion=outputs)
    if spec["arm"] == "parent":
        hits = overlap.measure(corpus, spec["overlap"], guard)
        if len(hits) != spec["completion"]["total"]:
            raise ValueError("incomplete cut overlap")
        overlap.stratified(hits, outputs["rows"])
        result["overlap"] = hits
        progress("overlap")
    return result


def transfer_record(i, plan, source, data):
    key = data["transfer"]
    record = check(read_json(managed.home() / "transfer" / (key + ".json")), key)
    verify_scope(record, plan["study"]["transfer"])
    standard.transfer(record)
    if (
        record["binding"]
        != dict(binding(source.run, source.state), decision=plan["identity"], ledger=i)
        or data["source"] != source.describe()
        or data["depths"]["2"]["documents"] != record["documents"]
    ):
        raise ValueError("unmatched native transfer record")
    c = data["completion"]
    if completion.summarize(c["rows"], plan["study"]["completion"]) != c["summary"]:
        raise ValueError("inconsistent natural generation")
    return record


def contrasts(plan, i, source, refs, out, done, guard):
    """Charge the paired resampling to the final transfer job."""
    spec = plan["study"]
    after = transfer_record(i, plan, source, dict(out, source=source.describe()))
    samples = out["completion"]["rows"]
    effects = {}
    completion_effects = {}
    overlap_counts = {}
    for arm in ARMS[:-1]:
        guard()
        row = done["transfer-" + arm]
        prior = managed.ticket(row)
        d = managed.evidence(row)["data"]
        if prior["study"] != dict(spec, arm=arm) or prior["scripts"] != plan["scripts"]:
            raise ValueError("unpaired transfer condition")
        if arm == "parent":
            patterns = d["overlap"]
        before = transfer_record(row, prior, refs[arm], d)
        old = d["completion"]["rows"]
        overlap_counts[arm] = overlap.stratified(patterns, old)
        effects[arm] = standard.paired_transfer(before, after)
        guard()
        completion_effects[arm] = completion.paired(old, samples)
    overlap_counts["corrected"] = overlap.stratified(patterns, samples)
    return dict(
        paired=effects,
        completion_effects=completion_effects,
        overlap_counts=overlap_counts,
    )


def run(plan, refs, corpus, engine, archive, done, i, guard):
    from scripts.confluence_next import worker
    from scripts.iii_select.learn import load

    arm = target(plan["job"])
    last, mat, focus = corrected(refs, archive, done)
    settings = plan["study"]
    if (
        settings["version"] != VERSION
        or settings["policy"] != policy()
        or settings["arm"] != arm
        or settings["protocol"] != admit.policy()
        or settings["corrected"] != last.describe()
        or settings["material"] != last.run["experiment"]["seal"]
        or plan["references"] != {k: s.describe() for k, s in refs.items()}
    ):
        raise ValueError("unmatched study admission")
    source = last if arm == "corrected" else refs[arm]
    start = prior = monotonic()
    costs = {}

    def progress(key=None, **extra):
        nonlocal prior
        guard()
        now = monotonic()
        if key:
            costs[key] = now - prior
            prior = now
        write_json(
            managed.home() / "progress" / f"{i}.json",
            sign(
                dict(
                    ledger=i,
                    decision=plan["identity"],
                    arm=arm,
                    completed=dict(costs),
                    elapsed=now - start,
                    **extra,
                )
            ),
            replace=True,
        )

    if arm == "corrected":
        practice = worker.Practice(
            last.config, corpus, engine, mat, last.run["targets"]
        )
        stepper, _, meta = worker.restored(
            plan, i, last.run, last.state, refs["parent"], archive, practice, guard
        )
        selector = load(archive)[0]["pool"]
        proof = check(
            read_json(managed.home() / "restored" / f"{i}.json"), meta["restoration"]
        )
    else:
        stepper, selector, next_work = probe.restore_endpoint(
            source, corpus, engine, archive, guard
        )
        proof = sign(
            dict(
                ledger=i,
                decision=plan["identity"],
                checkpoint=source.state["identity"],
                tensors=digests(stepper.model, stepper.opt),
                proof=next_work,
                run=source.run["identity"],
                migration={},
            )
        )
        write_json(managed.home() / "restored" / f"{i}.json", proof)
    if (
        proof["tensors"] != source.state["tensors"]
        or proof["proof"] != source.state["next"]
        or proof["migration"]
    ):
        raise ArithmeticError("unmatched evaluation restoration")
    stepper.model.eval()
    progress("restore")
    if plan["job"] == DIAG:
        out = diagnose(
            plan,
            source,
            stepper,
            selector,
            refs,
            corpus,
            engine,
            done,
            focus,
            practice,
            guard,
            progress,
            costs,
        )
    else:
        out = evaluate_transfer(plan, i, source, stepper.model, corpus, guard, progress)
        out = preserve(managed.home(), plan, out)
        if arm == "corrected":
            out.update(contrasts(plan, i, source, refs, out, done, guard))
            progress("paired")
    if digests(stepper.model, stepper.opt) != source.state["tensors"]:
        raise ArithmeticError("evaluation changed a restored tensor")
    if policy() != settings["policy"] or admit.policy() != settings["protocol"]:
        raise ValueError("changed protocol")
    progress("complete")
    return dict(
        out, restoration=proof["identity"], costs=costs, source=source.describe()
    )
