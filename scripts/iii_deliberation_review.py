"""Paired development observations at the untrained transition and the evaluated milestone."""

from collections import Counter, defaultdict
from math import isfinite

from cahokia.iii.artifacts import check, sign
from cahokia.iii.config import fingerprint
from scripts import (
    iii_native_cases as cases,
    iii_native_pairs as paired,
    iii_native_semantics as semantic,
)
from scripts.binding import analysis
from scripts.confluence_analysis import standard
from scripts.deliberation import judgement, spec, custody as c
from scripts.retention import diagnostics, book, judgment


def historical(x):
    """Read the original transfer ticket and verified program observations for the parent."""
    ctrl = x.control
    i = x.matched.history.done["transfer-candidate"]
    incoming = diagnostics.transfer_record(book.ticket(i), i, ctrl.parent, book.evidence(i)["data"])
    observed = book.evidence(x.matched.history.done["probe-candidate"])["data"]
    if observed["source"]["checkpoint"] != c.binding.PARENT:
        raise ValueError("wrong historical program reference")
    before = ctrl.parent.review
    saved = semantic.recorded(before, observed["standard"])
    after = c.binding.control_source(ctrl).review
    held = analysis.load(ctrl.folder, "transfer", ctrl.review_data["transfer_review"])
    return dict(parent=(before, incoming), control=(after, held)), saved


def preferences(record, split, programs):
    """First instruction on the original display. Reversal receipts keep only selected flags."""
    address = defaultdict(Counter)
    for root, events, rows in cases.joined(record, split):
        if root["family"] != "records":
            continue
        for e in events:
            if not e.required:
                continue
            for mode in ("autonomous", "marker"):
                r = rows[e.member, mode]
                totals = address[e.member + "/" + mode]
                totals["n"] += 1
                if r["called"] != (mode == "autonomous" and r["tape"] is not None):
                    raise ValueError("incorrect dispatch distinction")
                if r["tape"] is None:
                    totals["declined"] += 1
                    continue
                tape = programs.get(r["tape"])
                if tape is None:
                    tape = semantic.traced_fields(r, e)
                if tape is None:
                    totals["unknown"] += 1
                    continue
                if fingerprint(tape) != r["tape"]:
                    raise ValueError("unmatched program")
                totals["found"] += 1
                if not tape:
                    totals["empty"] += 1
                    continue
                op, a, b = tape[0]
                target, lhs, rhs = e.program[0]
                totals["opcode"] += int(op == target)
                totals["left"] += int(a == lhs)
                totals["right"] += int(b == rhs and op != 1)
                totals["old"] += int(bool(({a} if op == 1 else {a, b}) & ({0, 1, 2} - {lhs, rhs})))
                totals["reversed"] += int(op != 1 and a == rhs and b == lhs)
                if a > 2 or b > 2:
                    totals["other"] += 1
                else:
                    totals[f"slots/{a}/{b}"] += 1
    return dict(address)


def native(record, split, summary, programs, archived=None, tag=None):
    """Collect aggregate fields only. No raw outputs, per-case ids, tapes or clock readings."""
    data = cases.collect(record, split)
    usage = cases.routing_breakdown(data, split, tag)
    direct = archived is not None or (tag == "parent" and split == "development")
    proof = semantic.panel(record, split, programs, direct_trace=direct)
    if archived is not None:
        for k, v in proof.items():
            if k.count("/") > 1:
                continue
            counted = archived["counts"][k]
            if (
                counted["n"] != v["n"]
                or counted["historical"] != v["joint"]
                or any(
                    counted.get("probed/" + label, 0) != v.get("result/" + label, 0)
                    for label in semantic.CATEGORIES
                )
            ):
                raise ValueError("retrospective and native semantics differ")
    out = dict(
        checkpoint=summary["checkpoint"],
        update=summary["update"],
        identity=summary["identity"],
        n=summary["presentations"],
        roots=summary["roots"],
        usage=usage,
        numeric=summary["numeric"]["direct"]["all"],
        verified=summary["conditions"]["verified"],
        language=summary["language"],
        counts=summary["counts"]["total"],
        families=summary["counts"]["family"],
        primary=summary["primary"],
        details=data,
        proof=proof,
        address=preferences(record, split, programs),
    )
    if archived is not None:
        out["all_programs"] = archived["counts"]
    validate_panel(out, split, tag)
    return out


def validate_panel(out, split, tag=None):
    d = out["details"]
    cases.verify(d)
    semantic.verify(out["proof"])
    p = d["preferences"]
    total = out["counts"]
    v = out["proof"]["autonomous/all"]
    action = d["computation"]["all"]
    if (
        out["n"] != {"development": 5689, "transfer": 5696}[split]
        or out["roots"] != 768
        or out["numeric"]["n"] != 896
        or out["usage"] != cases.routing_breakdown(d, split, tag)
        or p["direct/all"]["calls"] != total["false"]
        or p["required/all"]["calls"] != total["called"]
        or total["joint"] != action["supported_exact"]
        or total["joint"] != v["joint"]
        or v["registered"] != total["supported"]
        or total["clean"] != d["direct"]["all"]["clean"]
        or out["verified"]["n"] != 1472
        or out["families"]["records"]["required"] != 128
        or out["language"]["pooled"]["groups"] != 168
    ):
        raise ValueError("different native denominators")
    names = {f"{q}/{mode}" for q in ("sum", "difference") for mode in ("autonomous", "marker")}
    if set(out["address"]) != names:
        raise ValueError("missing binding task")
    for k, row in out["address"].items():
        found = row.get("found", 0)
        if (
            row["n"] != 64
            or row.get("declined", 0) + row.get("unknown", 0) + found != 64
            or sum(v for name, v in row.items() if name.startswith("slots/"))
            + row.get("empty", 0)
            + row.get("other", 0)
            != found
            or k.endswith("marker")
            and row.get("declined", 0)
            or tag is None
            and row.get("unknown", 0)
        ):
            raise ValueError("lost address evidence")
    if tag is None:
        for mode in ("autonomous", "marker"):
            summary = out["all_programs"][mode + "/all"]
            if (
                summary["n"] != 1408
                or summary["historical"] != out["proof"][mode + "/all"]["joint"]
                or sum(v for k, v in summary.items() if k.startswith("audit/")) != 1408
            ):
                raise ValueError("partial semantic audit")


def compare(a, b):
    first = analysis.pairs(a, b)
    return dict(pairs=first, distribution=paired.recount(a, b, first))


def gather(rows, w, x, job="baseline"):
    from scripts import iii_deliberation_report as core

    k = x.history.done[job]
    data, dev, held = judgement.records(x, job)
    subjects, saved = historical(x)
    subjects["transition"] = (dev, held)
    if job == "review":
        _, pre, preheld = judgement.records(x, "baseline")
        subjects.update(transition=(pre, preheld), candidate=(dev, held))
    anchors = ["parent", "control"]
    if job == "review":
        anchors.append("transition")
    target = "transition" if job == "baseline" else "candidate"
    panels = {}
    comparisons = {}
    for i, (name, split, folder) in enumerate(
        (("standard", "development", "reviews"), ("transfer", "transfer", "transfer"))
    ):
        new = subjects[target][i]
        arms = {}
        for arm, population in subjects.items():
            if target == "candidate" and arm != "candidate":
                continue
            record = population[i]
            s = standard.summarize(record) if i == 0 else standard.transfer(record)
            observed = data["semantic"][folder] if arm == target else None
            # JSON stores instruction tuples as arrays. Restore the executor's exact instruction
            # representation, then bind each entry to its original invocation fingerprint.
            programs = (
                saved
                if observed is None
                else {key: tuple(map(tuple, tape)) for key, tape in observed["programs"].items()}
            )
            if any(fingerprint(tape) != key for key, tape in programs.items()):
                raise ValueError("changed executed program")
            arms[arm] = native(record, split, s, programs, observed, None if arm == target else arm)
        panels[name] = arms
        comparisons[name] = {arm: compare(subjects[arm][i], new) for arm in anchors}
    return sign(
        dict(
            version="deliberation-native-v1",
            job=job,
            window=w["identity"],
            material=core.MATERIAL,
            attempt=core.closed(rows, k),
            panels=panels,
            comparisons=comparisons,
            arithmetic=data["arithmetic"],
            display_and_clock=data["contrasts"]["summary"],
            state={split: judgment.state_counts(v) for split, v in data["state"].items()},
            elementary=data["development"]["longitudinal"],
            focus={
                key: core.fields(v, "by_width complete counts groups")
                for key, v in data["development"]["focus"].items()
            },
            transition=data["transition"],
            composition=data["composition"],
        )
    )


def baseline(rows, w, x):
    return gather(rows, w, x)


def verify_native(record, job="baseline"):
    from scripts import iii_deliberation_report as core

    z = check(record)
    a = z["attempt"]
    early = job == "baseline"
    target = "transition" if early else "candidate"
    if (
        z["version"] != "deliberation-native-v1"
        or z["window"] != core.WINDOW
        or z["job"] != job
        or z["material"] != core.MATERIAL
        or z["transition"] != early
        or z["composition"]
    ):
        raise ValueError("different assessment")
    core.verify_attempt(a, job, 455 if early else a["ledger"])
    if early:
        if a["before"] != core.public("preparation")["attempt"]["after"]:
            raise ValueError("baseline cost does not follow the seal")
        original = z["panels"]
    else:
        original = core.public("baseline")["panels"]
    expected = {
        "parent": (c.binding.PARENT, 40783),
        "control": (c.binding.CONTROL, 76369),
        "transition": (spec.TRANSITION, spec.BASE),
        "candidate": (a["checkpoint"], spec.END),
    }
    if set(z["panels"]) != set(z["comparisons"]) or set(z["panels"]) != {"standard", "transfer"}:
        raise ValueError("missing assessment")
    for name, split in (("standard", "development"), ("transfer", "transfer")):
        group = z["panels"][name]
        if set(group) != ({"parent", "control", "transition"} if early else {"candidate"}):
            raise ValueError("incomplete arms")
        for arm, r in group.items():
            if (r["checkpoint"], r["update"]) != expected[arm] or any(
                not isfinite(v["bpb"]) or v["bpb"] <= 0 for v in r["language"].values()
            ):
                raise ValueError("wrong checkpoint, update or language result")
            validate_panel(r, split, arm if arm in ("parent", "control") else None)
        comparisons = z["comparisons"][name]
        if set(comparisons) != (
            {"parent", "control"} if early else {"parent", "control", "transition"}
        ):
            raise ValueError("incomplete paired analysis")
        for arm, results in comparisons.items():
            pairs = results["pairs"]
            paired.verify(results["distribution"], pairs)
            for when, which in (("before", original[name][arm]), ("after", group[target])):
                if (
                    pairs["numeric"]["rows"][when] != which["numeric"]["exact"]
                    or pairs["current"]["rows"][when] != which["families"]["records"]["joint"]
                ):
                    raise ValueError("paired observations disagree with marginals")
    if z["arithmetic"]["groups"] != 64 or z["arithmetic"]["counts"]["autonomous/all"]["n"] != 896:
        raise ValueError("incorrect arithmetic scope")
    contrasts = z["display_and_clock"]
    groups = z["panels"]["standard"][target]
    for family, v in contrasts["display"].items():
        if v["n"] != 64 or (
            v["original"] != v["both"] + v["original_only"]
            or v["swapped"] != v["both"] + v["swapped_only"]
            or v["original_only"] + v["swapped"] > 64
        ):
            raise ValueError("invalid reversal contrasts")
    if (
        sum(contrasts["display"][q]["original"] for q in ("sum", "difference"))
        != groups["families"]["records"]["joint"]
        or any(v["n"] != 256 for v in z["state"].values())
        or groups["checkpoint"] != a["checkpoint"]
    ):
        raise ValueError("wrong current state denominator")
    return (
        check(z, "0aebf4f35ef814842b4f47a81e57386b44e81394d048ed51dfe10f44130dc1f2") if early else z
    )
