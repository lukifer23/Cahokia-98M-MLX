"""Identify changes in direct-answer behavior and language retention on frozen models."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
import re

from cahokia.iii.batch import operands
from cahokia.iii.config import fingerprint
from cahokia.iii.events import NAMES
from cahokia.iii.protocol import Review, TOKENS, intervals, panel
from cahokia.iii.schedule import rng
from cahokia.iii.scoring import INTEGER, grade, language_summary

VERSION = "confluence-retention-v1"
FAMILIES = ("binding", "action", "records", "conditional")
MODES = ("original", "directive", "names", "both", "utc", "elapsed")
ARMS = ("parent", "control", "confluence")


def variants(e):
    """Change exogenous presentation only. No clock-dependent requests are eligible."""
    if e.family not in FAMILIES or e.supplied or not INTEGER.fullmatch(e.answer):
        raise ValueError("ineligible sensitivity case")
    g = rng(VERSION, e.root)
    lex = dict(
        zip(
            NAMES["development"],
            g.sample(NAMES["train"], len(NAMES["train"])),
            strict=True,
        )
    )
    directive = {"State": "Give", "Return": "Find"}
    verbs = re.compile(r"\b(?:State|Return)\b")
    words = re.compile(r"\b(?:" + "|".join(lex) + r")\b")
    if len(verbs.findall(e.text)) != 1 or len(set(words.findall(e.text))) < 2:
        raise ValueError("unexpected display")

    def change(text):
        return verbs.sub(lambda m: directive[m[0]], text)

    text = words.sub(lambda m: lex[m[0]], e.text)
    c = e.clock
    utc = g.randrange(1700000000, 1900000000) if c.utc is None else None
    elapsed = g.randint(1, 85000) if c.elapsed is None else None
    items = dict(
        original=e,
        directive=replace(e, text=change(e.text)),
        names=replace(e, text=text),
        both=replace(e, text=change(text)),
        utc=replace(e, clock=replace(c, utc=utc)),
        elapsed=replace(e, clock=replace(c, elapsed=elapsed)),
    )
    if len({(v.text, v.clock) for v in items.values()}) != 6 or any(
        operands(v) != operands(e) for v in items.values()
    ):
        raise ValueError("intervention changed inputs or collapsed")
    return items


def material(plans):
    keys = []
    texts = set()
    for plan in plans:
        if plan.family not in FAMILIES:
            continue
        for e in plan.events:
            cases = variants(e)
            keys.append([e.root, e.member, [[m, asdict(v)] for m, v in cases.items()]])
            texts.update(fingerprint(v.text) for v in cases.values())
    if (
        len(keys) != 1024
        or len(set(x[0] for x in keys)) != 256
        or len({(r, m) for r, m, _ in keys}) != 1024
        or sum(bool(x[2][0][1]["program"]) for x in keys) != 256
    ):
        raise ValueError("incomplete retention scope")
    return (
        dict(
            version=VERSION,
            groups=256,
            n=len(keys),
            modes=list(MODES),
            digest=fingerprint(keys),
        ),
        texts,
    )


def result(e, reply, engine, expected=None):
    r = grade(e, reply, engine)
    if expected is not None and any(
        r[k] != expected[k]
        for k in (
            "member",
            "output",
            "called",
            "margin",
            "tape",
            "robust",
            "clean",
            "exact",
            "stopped",
        )
    ):
        raise ValueError("original request differs from authenticated review")
    out = dict(
        call=r["called"],
        clean=r["clean"],
        joint=r["joint"] and r["robust"],
        margin=r["margin"],
        terminated=r["stopped"],
    )
    if not e.required:
        values = operands(e)
        emitted = int(reply.text) if INTEGER.fullmatch(reply.text) else None
        out.update(
            malformed=emitted is None,
            other_visible=emitted is not None
            and emitted in values
            and reply.text != e.answer,
            absent=emitted is not None and emitted not in values,
        )
        if e.family == "conditional":
            out["flag_copy"] = emitted == values[-1] and reply.text != e.answer
            out["other_branch"] = emitted in values[:2] and reply.text != e.answer
    return out


def summary(observations):
    """Retain all four members of a root in a single paired change."""
    from .standard import clustered

    counts = defaultdict(Counter)
    changes = defaultdict(lambda: defaultdict(list))
    for root in observations:
        family = root["family"]
        members = root["members"]
        deltas = defaultdict(list)
        for row in members:
            ref = row["out"]["original"]
            cell = "required" if row["required"] else "direct"
            for mode, r in row["out"].items():
                for name in ("all", family):
                    t = counts["/".join([name, cell, mode])]
                    t.update(
                        n=1, **{k: int(v) for k, v in r.items() if isinstance(v, bool)}
                    )
                    t["sum_margin"] += r["margin"]
                if mode == "original":
                    continue
                # Clock effects compare presence with absence, whichever was original.
                flip = mode in ("utc", "elapsed") and row["has_" + mode]
                a, b = (r, ref) if flip else (ref, r)
                for key in ("call", "joint" if row["required"] else "clean"):
                    label = "/".join([cell, mode, key])
                    deltas[label].append(int(b[key]) - int(a[key]))
        for label, values in deltas.items():
            changes[label][family].append((sum(values), len(values)))
    for row in counts.values():
        row["mean_margin"] = row.pop("sum_margin") / row["n"]
    if any(
        counts[f"all/direct/{m}"]["n"] != 768 or counts[f"all/required/{m}"]["n"] != 256
        for m in MODES
    ):
        raise ValueError("unbalanced route denominator")
    return dict(
        counts=dict(counts),
        paired={k: clustered(v, VERSION + "/" + k) for k, v in changes.items()},
    )


def routes(net, plans, record, tok, engine, guard, update):
    from cahokia.iii.inference import intervention

    groups = []
    for plan, stored in zip(plans, record["roots"], strict=True):
        if plan.identity != stored["scenario"]:
            raise ValueError("unaligned retention requests")
        if plan.family not in FAMILIES:
            continue
        known = {
            v["member"]: v for v in stored["rows"] if v["condition"] == "autonomous"
        }
        members = []
        for e in plan.events:
            out = {}
            for m, v in variants(e).items():
                reply = intervention(
                    net,
                    tok,
                    engine,
                    v,
                    "autonomous",
                    depth=2,
                    limit=TOKENS,
                    guard=guard,
                )
                out[m] = result(
                    v, reply, engine, known[e.member] if m == "original" else None
                )
            members.append(
                dict(
                    member=e.member,
                    required=e.required,
                    has_utc=e.clock.utc is not None,
                    has_elapsed=e.clock.elapsed is not None,
                    out=out,
                )
            )
        groups.append(dict(family=plan.family, scenario=plan.identity, members=members))
        if len(groups) % 32 == 0:
            update(len(groups))
    return dict(observations=groups, **summary(groups))


def inputs(refs, corpus, engine):
    plans = panel(refs["parent"].config, corpus.tokenizer, engine, Review())
    meta, _ = material(plans)
    for source in refs.values():
        if any(
            p.identity != r["scenario"]
            for p, r in zip(plans, source.review["roots"], strict=True)
        ):
            raise ValueError("review panel changed")
    return meta, plans


def document_changes(native, other, *, identical=False):
    from math import log

    scores = defaultdict(list)
    keys = ("domain", "group", "document", "bytes", "labels")
    seen = set()
    for a, b in zip(native, other, strict=True):
        key = (a["domain"], a["group"])
        if (
            key in seen
            or any(a[k] != b[k] for k in keys)
            or (identical and a["nll"] != b["nll"])
        ):
            raise ValueError("unpaired or different native language result")
        seen.add(key)
        d = (b["nll"] - a["nll"]) / a["bytes"] / log(2)
        scores["pooled"].append(d)
        if a["domain"] == "python":
            scores["python"].append(d)
    if len(scores["pooled"]) != 168 or len(scores["python"]) != 24:
        raise ValueError("incomplete language comparison")
    totals = language_summary(other)
    return dict(
        language=totals,
        paired={
            k: dict(
                group_mean=intervals(v, k),
                worse=sum(d > 0 for d in v),
                better=sum(d < 0 for d in v),
            )
            for k, v in scores.items()
        },
    )


def language_swaps(stepper, name, refs, corpus, guard):
    """One read-only change at a time. Replace both uses of the tied matrix."""
    import mlx.core as mx
    from cahokia.iii.evaluation import language
    from cahokia.iii.snapshots import digests, inspect

    net = stepper.model
    source = refs[name]
    original = net.embedding
    rows = {}
    try:
        for key in (name, *(k for k in ARMS if k != name)):
            guard()
            if key != name:
                other = refs[key]
                if (
                    inspect(
                        other.pin,
                        other.config,
                        other.run,
                        expected=other.state["identity"],
                    )
                    != other.state
                ):
                    raise ValueError("wrong embedding source")
                alternate = mx.load(str(other.pin / "model.safetensors"))["embedding"]
                if (
                    alternate.shape != original.shape
                    or alternate.dtype != original.dtype
                ):
                    raise ValueError("incompatible tied matrix")
                mx.eval(alternate)
                net.embedding = alternate
            documents = language(net, corpus, 2, guard=guard)
            rows[key] = dict(
                documents=documents,
                **document_changes(
                    source.review["documents"], documents, identical=key == name
                ),
            )
            net.embedding = original
            guard()
    finally:
        net.embedding = original
        if digests(net, stepper.opt) != source.state["tensors"]:
            raise ArithmeticError("language intervention changed an endpoint")
    return rows


def measure(plan, refs, corpus, engine, archive, path, i, guard, audit, observed):
    from time import monotonic
    import gc
    import mlx.core as mx
    from cahokia.iii.artifacts import sign, write_json
    from cahokia.iii.snapshots import digests
    from .probe import restore_endpoint

    meta, plans = inputs(refs, corpus, engine)
    if meta != plan["retention"] or plan["references"] != {
        k: v.describe() for k, v in refs.items()
    }:
        raise ValueError("retention inputs changed")
    from . import crossed, reading

    if plan["challenge"] != audit["crossed"]["material"]:
        raise ValueError("different arithmetic panel")
    roots = crossed.generate(set(map(tuple, audit["excluded"])))
    if (
        fingerprint([[asdict(e) for e in group] for group in roots])
        != plan["challenge"]
    ):
        raise ValueError("arithmetic inputs changed")
    start = last = monotonic()
    costs = {}
    result = {}
    restored = {}
    for name in ARMS:
        source = refs[name]

        def progress(key=None, roots=0):
            nonlocal last
            guard()
            now = monotonic()
            if key:
                costs[name + "/" + key] = now - last
                last = now
            write_json(
                path / "progress" / f"{i}.json",
                sign(
                    dict(
                        decision=plan["identity"],
                        ledger=i,
                        elapsed=now - start,
                        arm=name,
                        completed=dict(costs),
                        retention_roots=roots,
                    )
                ),
                replace=True,
            )

        stepper, selector, proof = restore_endpoint(
            source, corpus, engine, archive, guard
        )
        tensors = digests(stepper.model, stepper.opt)
        if tensors != source.state["tensors"]:
            raise ValueError("retention restoration mismatch")
        restored[name] = dict(
            state=source.state["identity"], proof=proof, tensors=tensors
        )
        write_json(
            path / "restored" / f"{i}.json",
            sign(dict(ledger=i, decision=plan["identity"], restored=restored)),
            replace=len(restored) > 1,
        )
        progress("restore")
        language = language_swaps(stepper, name, refs, corpus, guard)
        progress("language")
        numerical = reading.collect(
            stepper.model, corpus.tokenizer, engine, roots, observed(name), guard
        )
        progress("numerical")
        routing = routes(
            stepper.model,
            plans,
            source.review,
            corpus.tokenizer,
            engine,
            guard,
            lambda n: progress(roots=n),
        )
        if digests(stepper.model, stepper.opt) != tensors:
            raise ArithmeticError("diagnostic changed tensors")
        progress("routing", len(routing["observations"]))
        result[name] = dict(routing=routing, language=language, numerical=numerical)
        del stepper, selector
        gc.collect()
        mx.clear_cache()
    return dict(arms=result, restored=restored, material=meta, costs=costs)
