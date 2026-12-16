"""Development authority plus fixed post-foundation companion checks."""

from collections import Counter, defaultdict
from time import monotonic
from cahokia.iii.artifacts import check, sign, write_json
from cahokia.iii.config import fingerprint
from cahokia.iii.evaluation import evaluate
from cahokia.iii.protocol import Review, gates, validate, intervals, verify_scope
from cahokia.iii.provenance import binding
from scripts.iii_refine.audit import baselines, population
from scripts.iii_refine import panels, study
from scripts.iii_refine.replay import ask
from scripts.iii_select.material import batches, variants
from .release import branch
from .spec import VERSION


def delta(a, b, key):
    if len(a) != len(b) or not a:
        raise ValueError("missing matched facts")
    d = [x - y for x, y in zip(a, b, strict=True)]
    return dict(
        intervals(d, [VERSION, key]),
        better=sum(x > 0 for x in d),
        worse=sum(x < 0 for x in d),
        ties=d.count(0),
    )


def focused(model, tok, engine, guard):
    old = study.prior()
    specs = old["fit-seal"]["material"]["specs"]
    material = dict(batches(specs))
    fresh = study.result("fit-grammar")["groups"]
    by = {s["root"]: s for s in [*specs, *fresh]}
    tasks = {k: material[k] for k in ("base3", "names3", "short2", "same3")}
    # Two opposing displays for the new difficulties, all directed queries.
    for form in ("deducted", "away"):
        tasks[form] = [r for r in panels.cases(fresh, 3, form) if r.order in ((0, 1, 2), (2, 1, 0))]
    results = {}
    reads = {}
    for name, events in tasks.items():
        paired = Counter()
        counts = Counter()
        widths = defaultdict(Counter)
        for row in events:
            e = row.event
            renamed = name == "names3"
            key = e.root, renamed, row.order, row.roles[0]
            if key not in reads:
                s = by[e.root]
                d = next(
                    r.event
                    for r in variants(dict(s, names=s["alternate"]) if renamed else s, "direct")
                    if r.order == row.order and r.roles[0] == row.roles[0]
                )
                reads[key] = ask(model, tok, engine, d, guard)[0]
            direct = reads[key]
            auto, raw = ask(model, tok, engine, e, guard)
            marked = auto if auto["called"] else ask(model, tok, engine, e, guard, "marker")[0]
            ok = auto["joint"] and auto["robust"]
            pair = direct["clean"] and ok
            paired[e.root] += int(pair)
            counts.update(
                n=1,
                required_call=int(auto["called"]),
                clean=int(direct["clean"]),
                false=int(direct["called"]),
                valid=int(auto["valid"]),
                accidental=int(auto["equivalent"] == "accidental"),
                supported=int(auto["robust"]),
                joint=int(ok),
                pairs=int(pair),
                marker_supported=int(marked["robust"]),
                marker_exact=int(marked["robust"] and marked["exact"]),
                terminated=int(auto["stopped"]),
            )
            counts["forward" if row.labels[0] < row.labels[1] else "reverse"] += int(pair)
            if raw["program"]:
                _, a, b = raw["program"][0]
                counts.update(
                    left=int(a == row.labels[0]),
                    right=int(b == row.labels[1]),
                    duplicate=int(a == b),
                )
            w = len(e.answer.lstrip("-"))
            c = widths[str(w) + ("neg" if e.answer.startswith("-") else "pos")]
            c.update(
                n=1, supported=int(auto["robust"]), joint=int(ok), stopped=int(auto["stopped"])
            )
            if name == "base3" and w == 3:
                v, detail = ask(model, tok, engine, e, guard, "verified", places=True)
                c.update(verified=int(v["exact"]), short=int(len(detail["text"].lstrip("-")) < 3))
        width = len(events) // len(paired)
        rec = dict(
            counts=counts,
            by_width=dict(widths),
            groups=len(paired),
            hits=list(paired.values()),
            order=fingerprint(list(paired)),
            complete=sum(x == width for x in paired.values()),
        )
        if name in old["fit-integrated"]["arms"]["native"]["tasks"]:
            base = old["fit-integrated"]["arms"]["native"]["tasks"][name]
            if base["order"] != rec["order"] or base["size"] != width:
                raise ValueError("unmatched original")
            rec["paired"] = delta(
                [x / width for x in rec["hits"]], [x / width for x in base["per_root"]], name
            )
        results[name] = rec
    return results


def decision(record, companion, baseline, control):
    validate(record)
    for other in (baseline, control):
        validate(other)
        if any(
            record[k] != other[k] for k in ("panel", "protocol", "documents_id", "settings")
        ) or any(record["binding"][k] != other["binding"][k] for k in ("data", "tokenizer")):
            raise ValueError("unmatched evidence")
    official = gates(record, 0)
    counts = population(record["roots"])
    parent = population(baseline["roots"])
    total = counts["total"]
    language = {
        k: record["summary"]["language"][k]["bpb"] / v["bpb"] - 1
        for k, v in baseline["summary"]["language"].items()
    }
    a, b = companion["base3"], companion["names3"]
    long = sum(v.get("verified", 0) for k, v in a["by_width"].items() if k.startswith("3"))
    if sum(v["n"] for k, v in a["by_width"].items() if k.startswith("3")) != 264:
        raise ValueError("changed width panel")
    criteria = dict(
        official=official["eligible"],
        language=max(language[k] for k in ("pooled", "python")) <= 0.02,
        retrieval=total["clean"] >= 626,
        false_calls=total["false"] == counts["family"]["time"]["false"] == 0,
        edits=counts["family"]["edit"]["joint"] >= 39,
        records=counts["family"]["records"]["joint"] >= 28,
        computation=total["joint"] >= 208 and total["supported"] >= 241,
        ordinary=a["paired"]["delta"] >= 0.10 and a["paired"]["interval"][0] > 0,
        renamed=b["paired"]["delta"] >= 0.05 and b["paired"]["interval"][0] > 0,
        directional=min(a["counts"][k] for k in ("forward", "reverse")) >= 200,
        repeats=companion["same3"]["counts"]["joint"] >= 15,
        short=companion["short2"]["counts"]["joint"] >= 116,
        visible=long >= 66,
    )

    def per_root(x):
        return [
            sum(
                int(r["joint"] and r["robust"]) for r in g["rows"] if r["condition"] == "autonomous"
            )
            for g in x["roots"]
        ]

    return dict(
        official=official,
        checks=criteria,
        passed=all(criteria.values()),
        counts=counts,
        language=language,
        verified_long=long,
        joint_per_scenario={
            k: delta(per_root(record), per_root(v), k)
            for k, v in (("parent", baseline), ("control", control))
        },
    )


def assess(net, corpus, engine, run, state, plan, i, guard):
    begin = monotonic()
    identity = dict(binding(run, state), decision=plan["identity"], ledger=i)
    record = evaluate(net, corpus, Review(), identity, guard=guard)
    verify_scope(record, plan["review"])
    write_json(branch() / "reviews" / (record["identity"] + ".json"), record)
    standard = monotonic() - begin
    focus = focused(net, corpus.tokenizer, engine, guard)
    decision0 = decision(record, focus, *baselines())
    return dict(
        review=record["identity"],
        focus=focus,
        decision_result=decision0,
        standard_seconds=standard,
        seconds=monotonic() - begin,
    )
