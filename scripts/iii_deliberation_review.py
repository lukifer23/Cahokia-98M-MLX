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
from scripts.retention import development, diagnostics, book, judgment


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


def clean_numeric(panel):
    """Count paired direct retrieval. Correct answers after a false call are exact only."""
    direct = panel["details"]["direct"]
    rows = [v for k, v in direct.items() if k not in ("all", "time", "integrated")]
    n = sum(v["n"] for v in rows)
    clean = sum(v["clean"] for v in rows)
    called_exact = sum(v["called_exact"] for v in rows)
    if (
        n != 896
        or n != panel["numeric"]["n"]
        or clean + called_exact != panel["numeric"]["exact"]
        or clean + direct["time"]["clean"] + direct["integrated"]["clean"]
        != panel["counts"]["clean"]
        or called_exact + direct["time"]["called_exact"] + direct["integrated"]["called_exact"]
        != direct["all"]["called_exact"]
    ):
        raise ValueError("numeric answers do not reconcile with actual calls")
    return clean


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
    additional = {}
    if job == "review":
        r = data["development"]
        additional = dict(
            foundation=r["standard"]["official"],
            companion=core.fields(
                r["companion"], "checks passed language verified_long joint_per_scenario"
            ),
            patterns=r["patterns"],
            previous=r["paired"],
            transitions=r["transitions"],
            corrected_records=r["records"]["corrected"],
            strata={
                split: core.fields(
                    a, "action_pairs competency conditions numeric temporal_and_state"
                )
                for split, a in (("standard", r["standard"]), ("transfer", data["transfer"]))
            },
            records=r["records"]["elementary"],
            focus_change={key: r["focus"][key]["paired"] for key in ("base3", "names3")},
        )
    return sign(
        dict(
            **additional,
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


def inherited(z):
    """Rebuild the historical verifier inputs without duplicating published panels."""
    reports = {}
    for name in ("standard", "transfer"):
        v = z["panels"][name]["candidate"]
        extra = z["strata"][name]
        if (
            set(extra)
            != set("action_pairs competency conditions numeric temporal_and_state".split())
            or extra["numeric"]["direct"]["all"] != v["numeric"]
            or extra["conditions"]["verified"] != v["verified"]
        ):
            raise ValueError("inconsistent native strata")
        reports[name] = dict(
            extra,
            identity=v["identity"],
            primary=v["primary"],
            language=v["language"],
            counts=dict(total=v["counts"], family=v["families"]),
            roots=v["roots"],
            presentations=v["n"],
        )
    trial = reports["standard"]
    trial["official"] = z["foundation"]
    development.old.verify_denominators(reports["transfer"], 5696)
    focus = {
        k: dict(v, **({"paired": z["focus_change"][k]} if k in z["focus_change"] else {}))
        for k, v in z["focus"].items()
    }
    if set(z["focus_change"]) != {"base3", "names3"} or any(
        r["pooled_relative"] != z["companion"]["language"][domain]
        for domain, r in z["previous"]["parent"]["language"].items()
    ):
        raise ValueError("changed companion comparison")
    before = development.references()
    development.check_history(
        dict(
            standard=trial,
            focus=focus,
            patterns=z["patterns"],
            decision=dict(z["companion"], official=z["foundation"]),
            paired=z["previous"],
            transitions=z["transitions"],
            longitudinal=z["elementary"],
        ),
        before,
    )
    development.check_records(z["records"], before["elementary"], trial)
    development.check_records(z["corrected_records"], before["corrected"], trial)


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
        train = core.public("training")
        prev = train["attempts"][-1]
        if (
            a["before"] != prev["after"]
            or a["ledger"] != prev["ledger"] + 1
            or a["checkpoint"] != train["proof"]["checkpoint"]
        ):
            raise ValueError("incorrect native assessment boundary")
        inherited(z)
        for stage, key, n in (
            ("foundation", "criteria", 10),
            ("elementary", "criteria", 14),
            ("companion", "checks", 13),
        ):
            g = z[stage]
            if len(g[key]) != n or g["passed"] != all(g[key].values()):
                raise ValueError("historical criteria changed")
        if (
            z["records"]["computations"]["presentations"] != 128
            or z["records"]["computations"]["n"] != 64
        ):
            raise ValueError("incorrect prior evidence")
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
                    pairs["numeric"]["rows"][when] != clean_numeric(which)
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
        check(z, "0aebf4f35ef814842b4f47a81e57386b44e81394d048ed51dfe10f44130dc1f2")
        if early
        else check(z, "3fc942413c513f57d412740495f96a318672badd1586a0ffc162aaf94f305300")
    )
