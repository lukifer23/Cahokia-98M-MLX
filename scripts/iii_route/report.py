"""Unrestricted Standard on the untouched choice half and the original frozen reviews."""

from collections import Counter

from cahokia.iii.admission import run_path, stored_review
from cahokia.iii.artifacts import check, read_json, sign
from cahokia.iii.config import fingerprint
from cahokia.iii.manager import receipts
from cahokia.iii.protocol import gates, intervals, TOKENS, validate, verify_scope
from cahokia.iii.provenance import binding
from cahokia.iii.scoring import grade
from scripts.iii_analysis.__main__ import direct_routing, joint_overlap
from scripts.iii_analysis.paired import binding_summary, numeric, science_pair
from scripts.iii_analysis.routing import FIVE
from scripts.iii_analysis.scales import metrics
from scripts.iii_pair import window
from scripts.iii_pair.reviews import check_scope, verify_margins
from .practice import held_out, VERSION
from .study import parent_and_control, routing


def measure(plan, model, tok, engine, context, guard):
    from cahokia.iii.inference import intervention

    held, _, digest = held_out(model.config, tok, engine, guard)
    if plan["scope"] != dict(panel=digest, depth=2, roots=120, presentations=960):
        raise ValueError("unregistered panel")
    records = []
    for rows in held:
        scores = []
        for ex in rows:
            event = ex.event
            for mode in (
                ("autonomous", "marker", "verified") if event.required else ("autonomous",)
            ):
                guard()
                reply = intervention(
                    model, tok, engine, event, mode, depth=2, limit=TOKENS, guard=guard
                )
                scores.append(grade(event, reply, engine))
        records.append(
            dict(
                root=rows[0].event.root,
                cue=bool(FIVE.search(rows[0].event.text)),
                opcode=rows[1].event.program[0][0],
                scores=scores,
            )
        )
    return sign(dict(binding=context, scope=plan["scope"], records=records))


def score(root):
    stats = Counter()
    if len(root["scores"]) != 8:
        raise ValueError("missing choice presentation")
    for i in (0, 4):
        get, use, marker, verified = root["scores"][i : i + 4]
        if [(s["condition"], s["required"]) for s in (get, use, marker, verified)] != [
            ("autonomous", False),
            ("autonomous", True),
            ("marker", True),
            ("verified", True),
        ] or [s["member"] for s in (get, use, marker, verified)] != [
            str(i // 2),
            *[str(i // 2 + 1)] * 3,
        ]:
            raise ValueError("wrong choice members or conditions")
        stats.update(
            pairs=1,
            separated=int(not get["called"] and use["called"]),
            both_call=int(get["called"] and use["called"]),
            neither=int(not get["called"] and not use["called"]),
            inverted=int(get["called"] and not use["called"]),
            clean=int(get["clean"]),
            false=int(get["called"]),
            calls=int(use["called"]),
            valid=int(use["valid"]),
            supported=int(use["robust"]),
            joint=int(use["robust"] and use["joint"]),
            marker_supported=int(marker["robust"]),
            verified=int(verified["exact"]),
        )
    return stats


def paired_choices(a, b):
    if a["scope"] != b["scope"] or len({r["root"] for r in a["records"]}) != 120:
        raise ValueError("different choice panels")
    groups = {}
    for x, y in zip(a["records"], b["records"], strict=True):
        if any(x[k] != y[k] for k in ("root", "cue", "opcode")):
            raise ValueError("root order or determinant changed")
        scores = score(x), score(y)
        for k in ("all", "cue" if x["cue"] else "paraphrase", f'op{x["opcode"]}'):
            groups.setdefault(k, []).append(scores)
    result = {}
    for k, pairs in groups.items():
        n = 120 if k == "all" else 60 if k in ("cue", "paraphrase") else 24
        if len(pairs) != n:
            raise ValueError("unexpected choice denominator")
        stats = {}
        for side, name in enumerate(("control", "routing")):
            c = Counter()
            for p in pairs:
                c.update(p[side])
            stats[name] = c
        for term in ("separated", "joint", "clean", "false", "calls"):
            diff = [(v[term] - u[term]) / 2 for u, v in pairs]
            stats[term] = dict(
                intervals(diff, VERSION + "/" + k + "/" + term),
                improved=sum(x > 0 for x in diff),
                lost=sum(x < 0 for x in diff),
                tied=diff.count(0),
            )
        result[k] = stats
    return result


def verified(job, run, state, study=routing):
    o = study.outcome(job)
    p = study.decision(o["ledger"])
    r = study.evidence(job)
    witness = check(read_json(study.home() / "restored" / f'{o["ledger"]}.json'))
    if (
        r["binding"] != dict(binding(run, state), ledger=o["ledger"], decision=p["identity"])
        or witness["tensors"] != state["tensors"]
        or witness["probe"] != state["next"]
        or witness["state"] != state["identity"]
        or witness["decision"] != p["identity"]
        or fingerprint(witness["probe"]) != o["restore"]
    ):
        raise ValueError("missing restore proof")
    if job.startswith("science"):
        validate(r)
        verify_scope(r, p["scope"])
    elif job.startswith("binding"):
        if r["binding"] != r["report"]["binding"]:
            raise ValueError("wrong binding evidence")
        check_scope(r["report"])
        verify_margins(r["report"], r["margins"])
    elif r["scope"] != p["scope"]:
        raise ValueError("wrong choice evidence")
    return r


def retention(bound, reviews, language, arm):
    f, g = bound["familiar"]["control"], bound["familiar"][arm]
    left, right = [r["summary"]["by_condition"]["all/autonomous"] for r in reviews]
    direct = [direct_routing(r) for r in reviews]
    tests = dict(
        familiar_required=g["autonomous"]["calls"] >= f["autonomous"]["calls"],
        familiar_false=g["direct"]["calls"] <= f["direct"]["calls"],
        familiar_clean=g["direct"]["clean"] >= f["direct"]["clean"],
        science_required=right["call_recall"]["hits"] >= left["call_recall"]["hits"],
        science_false=right["false_calls"]["hits"] <= left["false_calls"]["hits"],
        science_clean=right["correct_direct"]["hits"] >= left["correct_direct"]["hits"],
        temporal=direct[1]["time"]["false"] <= direct[0]["time"]["false"],
        foundation=all(gates(r, 0)["passed"] for r in reviews),
    )
    for k in ("all_four_supported", "forward_supported", "reverse_supported"):
        tests[k] = g["marker"][k] >= f["marker"][k]
    for source, stats in language.items():
        for k in ("pooled", "python"):
            tests[source + "_" + k] = stats["language"][k]["relative"] <= 0.02
    if arm == "triple":
        tests["familiar_joint"] = (
            g["autonomous"]["supported_exact"] >= f["autonomous"]["supported_exact"]
        )
    return tests


def predicates(choices, bound, reviews, language):
    group = choices["all"]
    a, b = group["control"], group["routing"]
    return dict(
        separation=b["separated"] - a["separated"] >= 24,
        uncertainty=group["separated"]["interval"][0] > 0,
        cue=choices["cue"]["separated"]["delta"] > 0,
        paraphrase=choices["paraphrase"]["separated"]["delta"] > 0,
        clean=b["clean"] >= a["clean"],
        false=b["false"] <= a["false"],
        calls=b["calls"] >= a["calls"],
        joint=b["joint"] - a["joint"] >= 4,
        joint_roots=group["joint"]["improved"] >= 3,
        **retention(bound, reviews, language, "routing"),
    )


def training(parent, study=routing):
    done = study.outcome(study.arm)
    folder = study.home() / study.arm
    proof = check(read_json(study.home() / "restored" / f'{done["ledger"]}.json'))
    if (
        proof["state"] != parent["identity"]
        or proof["tensors"] != parent["tensors"]
        or proof["probe"] != parent["next"]
        or fingerprint(proof["probe"]) != done["restore"]
    ):
        raise ValueError("different starting optimizer or probe")
    rows = list(receipts(folder / "steps" / f'{done["ledger"]}.jsonl'))
    control = window.outcome("control")
    ref = receipts(window.directory() / "control" / "steps" / f'{control["ledger"]}.jsonl')
    changed = []
    for x, y in zip(ref, rows, strict=True):
        if any(x[k] != y[k] for k in ("update", "lr_fraction", "stream", "depth")):
            raise ValueError("unmatched schedule")
        if x["work"] != y["work"]:
            if x["stream"] == "text":
                raise ValueError("natural divergence")
            changed.append(x["update"])
        elif not changed and x["losses"] != y["losses"]:
            raise ValueError("different losses before treatment")
    by_stream = {s: metrics([r for r in rows if r["stream"] == s]) for s in ("text", "event")}
    natural = sum(r["exposure"].get("natural", 0) for r in rows)
    if natural != 11534336 or len(rows) != 3072 or not changed:
        raise ValueError("wrong terminal exposure")
    return dict(
        streams=by_stream,
        first_change=changed[0],
        changed_events=len(changed),
        seconds=done["seconds"],
        charged=natural / done["seconds"],
        synchronized=natural / sum(r["synchronized_seconds"] for r in rows),
        memory=done["memory"],
    )


def compare(study, cfg, prod, parent, run, state, tok, engine, plan, row, guard):
    _, _, (control_plan, other, baseline, old_binding) = parent_and_control(cfg)
    ref_run = check(read_json(window.directory() / "control" / "lineage.json"), control_plan["run"])
    arm = study.arm
    current = verified("science-" + arm, run, state, study)
    diagnostic = verified("binding-" + arm, run, state, study)
    a = verified(study.test + "-control", ref_run, other, study)
    b = verified(study.test + "-" + arm, run, state, study)
    bound = binding_summary(
        [old_binding["report"], diagnostic["report"]],
        cfg,
        tok,
        engine,
        guard,
        arms=("control", arm),
    )
    language = dict(
        control=science_pair(baseline, current),
        parent=science_pair(stored_review(prod, window.SCIENCE), current),
    )
    if arm == "triple":
        from . import display

        choices = display.compare(a, b, cfg, tok, engine, guard)
        checks = dict(
            display.gates(choices), **retention(bound, (baseline, current), language, arm)
        )
    else:
        choices = paired_choices(a, b)
        checks = predicates(choices, bound, (baseline, current), language)
    return sign(
        dict(
            decision=plan["identity"],
            ledger=row,
            baseline=other["identity"],
            checkpoint=state["identity"],
            choices=choices,
            binding=bound,
            changes=language,
            gates=checks,
            passed=all(checks.values()),
            training=training(parent, study),
            joint_overlap=joint_overlap(baseline, current),
            direct=direct_routing(current),
            primary=current["summary"]["primary"],
            foundation=gates(current, 0),
            language=current["summary"]["language"],
            numerical=numeric(current["roots"]),
        )
    )
