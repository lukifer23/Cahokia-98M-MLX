"""One metered replay of development, material, performance and historical controls."""

from collections import Counter, defaultdict

from cahokia.iii.batch import event_batch
from cahokia.iii.config import Config, fingerprint
from cahokia.iii.corpus import index_entries
from cahokia.iii.manager import receipts, verify_chain
from scripts import iii_confluence_report
from scripts.confluence import practice, release
from scripts.iii_pair import window
from scripts.iii_refine import audit as earlier
from scripts.iii_refine import study

from . import crossed, standard, training
from .material import Distribution


def journal(source, start):
    steps = sorted(
        (source.directory / "steps").glob("*.jsonl"), key=lambda p: int(p.stem)
    )
    rows = [r for path in steps for r in receipts(path) if r["update"] > start]
    if (
        len(rows) != 3072
        or any(r["update"] != i for i, r in enumerate(rows, start + 1))
        or rows[-1]["identity"] != source.state["chain"]
        or any(a["identity"] != b["previous"] for a, b in zip(rows, rows[1:]))
    ):
        raise ValueError("unpaired training interval")
    return rows


def natural(corpus, start, endpoint, guard):
    """Count shifted targets and longest gaps, including gaps to either interval edge."""
    total = corpus.targets
    horizon = endpoint - start
    windows = {
        "before": (start - horizon, start),
        "matched": (start, endpoint),
        "next": (endpoint, endpoint + horizon),
        "remaining": (endpoint, total),
    }
    if not 0 <= start - horizon < start < endpoint < endpoint + horizon <= total:
        raise ValueError("bad exposure windows")
    dev = list(corpus.documents())
    forbidden = {bytes.fromhex(d) for _, _, d, _, _ in dev}
    held = {bytes.fromhex(g) for _, g, _, _, _ in dev}
    seen = set()
    counts = Counter()
    keys = list(corpus.meta["target_counts"])
    groups = defaultdict(Counter)
    documents = Counter()
    previous = {}
    gaps = Counter()
    largest = Counter()
    stop = 0
    for j, (offset, n, size, shard, _, _, group, digest) in enumerate(
        index_entries(corpus.path / "train.idx")
    ):
        if j % 10000 == 0:
            guard()
        if offset != stop or digest in forbidden or digest in seen or group in held:
            raise ValueError("overlap or discontinuous packed index")
        seen.add(digest)
        stop = offset + n
        domain = corpus.spec["shards"][shard]["domain"]
        counts[domain] += n - int(offset == 0)
        for name, (a, b) in windows.items():
            # Offset 0 is the leading DOC and never a target.
            lo, hi = max(offset - 1, a), min(stop - 1, b)
            if hi <= lo:
                continue
            k = name, domain
            groups[k][group] += hi - lo
            documents[k] += 1
            largest[k] = max(largest[k], hi - lo)
            gaps[k] = max(gaps[k], lo - previous.get(k, a))
            previous[k] = hi
    if counts != Counter(corpus.meta["target_counts"]) or sum(counts.values()) != total:
        raise ValueError("unaccounted corpus targets")
    out = {}
    for name, (a, b) in windows.items():
        stats = out[name] = {}
        for d in keys:
            k = name, d
            c = groups[k]
            mass = sum(c.values())
            stats[d] = dict(
                targets=mass,
                groups=len(c),
                documents=documents[k],
                max_document=largest[k],
                max_group=max(c.values(), default=0),
                top5=sum(v for _, v in c.most_common(5)),
                effective_groups=mass**2 / sum(x**2 for x in c.values()) if mass else 0,
                longest_gap=max(gaps[k], b - previous.get(k, a)),
                end_gap=b - previous.get(k, a),
            )
        if sum(x["targets"] for x in stats.values()) != b - a:
            raise ValueError("unaccounted natural exposure")
    return dict(
        targets=total,
        remaining=total - endpoint,
        documents=len(seen),
        dev=len(dev),
        domains=dict(counts),
        windows=out,
    )


def validate_focus(focus, old):
    from scripts.confluence.review import delta

    native = old["fit-integrated"]["arms"]["native"]["tasks"]
    release_counts = {}
    for name, n in dict(
        base3=2304, names3=2304, same3=192, short2=256, deducted=384, away=384
    ).items():
        out = focus[name]
        c = out["counts"]
        if (
            c["n"] != n
            or c["pairs"] != c.get("forward", 0) + c["reverse"]
            or not 0 <= c["pairs"] <= min(c["clean"], c["joint"])
            or not c["joint"] <= c["supported"] <= c["valid"] <= c["required_call"] <= n
            or sum(out["hits"]) != c["pairs"]
            or len(out["hits"]) != out["groups"]
            or sum(v["n"] for v in out["by_width"].values()) != n
            or any(not 0 <= v <= n // out["groups"] for v in out["hits"])
        ):
            raise ValueError("unreconciled focused outcomes")
        if name in native:
            base = native[name]
            size = base["size"]
            if (
                base["order"] != out["order"]
                or size * out["groups"] != n
                or sum(base["per_root"]) != base["pairs"]
                or out["paired"]
                != delta(
                    [v / size for v in out["hits"]],
                    [v / size for v in base["per_root"]],
                    name,
                )
            ):
                raise ValueError("unmatched native focused reference")
            directions = (
                ("reverse_pair",)
                if name == "same3"
                else ("forward_pair", "reverse_pair")
            )
            release_counts[name] = {
                k: base[k] for k in ("pairs", "auto", "size", *directions)
            }
    if release_counts["base3"]["pairs"] != 335:
        raise ValueError("unexpected native comparison")
    return release_counts


def verify_decision(review, focus, verdict, parent, control):
    from scripts.confluence.review import decision

    if decision(review, focus, parent, control) != verdict:
        raise ValueError("changed registered verdict")
    # Recompute the companion from disjoint, denominator-checked outcome counts.
    analysis = standard.summarize(review)
    counts = analysis["counts"]
    c = counts["total"]
    family = counts["family"]
    f = focus["base3"]
    widths = [v for k, v in f["by_width"].items() if k.startswith("3")]
    verified = sum(v.get("verified", 0) for v in widths)
    if sum(v["n"] for v in widths) != 264 or verified != verdict["verified_long"]:
        raise ValueError("wrong three-digit subset")
    tests = dict(
        official=analysis["official"]["eligible"],
        language=all(
            analysis["language"][d]["bpb"] / parent["summary"]["language"][d]["bpb"] - 1
            <= 0.02
            for d in ("pooled", "python")
        ),
        retrieval=c["clean"] >= 626,
        false_calls=c["false"] == family["time"]["false"] == 0,
        edits=family["edit"]["joint"] >= 39,
        records=family["records"]["joint"] >= 28,
        computation=c["joint"] >= 208 and c["supported"] >= 241,
        directional=min(f["counts"][k] for k in ("forward", "reverse")) >= 200,
        repeats=focus["same3"]["counts"]["joint"] >= 15,
        short=focus["short2"]["counts"]["joint"] >= 116,
        visible=verified >= 66,
    )
    for key, name, target in (("ordinary", "base3", 0.1), ("renamed", "names3", 0.05)):
        paired = focus[name]["paired"]
        tests[key] = paired["delta"] >= target and paired["interval"][0] > 0
    if (
        tests != verdict["checks"]
        or all(tests.values()) != verdict["passed"]
        or counts != verdict["counts"]
        or family["time"]["direct"] != 256
    ):
        raise ValueError("independent retention checks disagree")
    return analysis


def audit(sources, corpus, engine, guard):
    base, control, arm = (sources[k] for k in ("parent", "control", "confluence"))
    evidence = release.evidence("review")
    seal = release.evidence("seal")
    prior = study.prior()
    guard()
    native = validate_focus(evidence["focus"], prior)
    candidate = verify_decision(
        arm.review,
        evidence["focus"],
        evidence["decision_result"],
        base.review,
        control.review,
    )
    comparisons = {}
    for k in ("parent", "control"):
        guard()
        comparisons[k] = standard.paired(sources[k].review, arm.review)
    verify_chain(base.directory, base.state, base.run)
    config = Config.load()
    guard()
    earlier_counts, used = earlier.exposure(config, corpus.tokenizer, engine, guard)
    blocked = set(map(tuple, seal["blocked"]))
    used.update(blocked)
    order = window.trial()["order"]
    all_stats, distributions = {}, {}
    for name, source in sources.items():
        guard()
        rows = journal(source, source.state["update"] - 3072)
        all_stats[name] = training.gradients(rows)
        if name == "parent":
            continue
        profile = Distribution()
        natural_work = []
        for i, (r, work) in enumerate(zip(rows, order, strict=True)):
            if i % 96 == 0:
                guard()
            if any(
                r[k] != work[k] for k in ("stream", "depth", "update", "lr_fraction")
            ):
                raise ValueError("changed matched schedule")
            if r["stream"] == "text":
                if r["work"] != work["work"][0]:
                    raise ValueError("natural work mismatch")
                natural_work.append(r["work"])
                continue
            idx = work["index"]
            data = (
                event_batch(config, corpus.tokenizer, engine, 0, idx)
                if name == "control"
                else practice.examples(
                    arm.config, corpus.tokenizer, engine, idx, blocked
                )
            )
            profile.add(corpus.tokenizer, engine, data, expected=r)
        if len(natural_work) != 2816 or fingerprint(natural_work) != seal["natural"]:
            raise ValueError("unmatched material")
        distributions[name] = profile.report()
        used.update(profile.edges)
    guard()
    challenge = crossed.seal(arm.config, corpus.tokenizer, engine, used, guard)
    train = iii_confluence_report.report(through_review=True)
    iii_confluence_report.verify(train)
    if not train["complete"] or train["checkpoint"] != arm.state["identity"]:
        raise ValueError("incomplete candidate")
    blocks = {}
    for ledger in (407, 408):
        rows = list(receipts(arm.directory / "steps" / f"{ledger}.jsonl"))
        measured = [
            training.block(rows[i : i + 384], seal["control_rate"])
            for i in range(0, len(rows) - 383, 384)
        ]
        if (
            ledger == 408
            and [x["rate"] for x in measured] != release.evidence("resume")["rates"]
        ):
            raise ValueError("different synchronized rate")
        blocks[str(ledger)] = measured
    guard()
    return dict(
        training=train,
        blocks=blocks,
        distributions=distributions,
        prior=earlier_counts,
        gradients=all_stats,
        crossed=challenge,
        excluded=sorted(used),
        natural=natural(
            corpus,
            base.state["progress"]["exposure"]["natural"],
            arm.state["progress"]["exposure"]["natural"],
            guard,
        ),
        standard=dict(
            parent=standard.summarize(base.review),
            control=standard.summarize(control.review),
            confluence=candidate,
        ),
        paired=comparisons,
        native_focus=native,
        focus=evidence["focus"],
        decision=evidence["decision_result"],
    )
